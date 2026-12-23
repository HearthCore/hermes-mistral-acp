"""Hermes-side client for structured inference through the local Vibe ACP extension."""
import json
import logging
import os
import stat
from pathlib import Path
from time import monotonic
from types import SimpleNamespace as NS

METHOD = "_hermes/v1/complete"
STALL_SECONDS = 40.0
PROFILE_BINDINGS_ENV = "MISTRAL_ACP_PROFILE_VIBE_HOMES"
ROUTED_REFUSAL = "Mistral Vibe ACP is available only in the local launch profile"
log = logging.getLogger("mistral_acp.native")


def load_profile_bindings(raw):
    """Parse the operator's launch-side map ``{profile home: dedicated Vibe home}``.

    Read once from the launch environment, never from a profile's own ``.env`` or a request.
    Malformed input fails closed to an empty map (no routed profile is bound).
    """
    if not raw or not raw.strip():
        return {}
    from hermes_constants import hermes_home_key
    try:
        data = json.loads(raw)
    except ValueError:
        log.error("%s is not valid JSON; no routed profile is bound", PROFILE_BINDINGS_ENV)
        return {}
    if not isinstance(data, dict):
        log.error("%s must be a JSON object; no routed profile is bound", PROFILE_BINDINGS_ENV)
        return {}
    bindings = {}
    for profile_home, vibe_home in data.items():
        if not (isinstance(profile_home, str) and isinstance(vibe_home, str)
                and Path(profile_home).is_absolute() and Path(vibe_home).is_absolute()):
            log.error("%s: skipping an entry that is not two absolute paths", PROFILE_BINDINGS_ENV)
            continue
        bindings[hermes_home_key(profile_home)] = str(Path(vibe_home))
    return bindings


_BINDINGS = load_profile_bindings(os.environ.get(PROFILE_BINDINGS_ENV))


def _owned_private_dir(path):
    """A real directory (not a symlink), owned by this user, with no group/other permission bits."""
    target = Path(path)
    try:
        info = target.lstat()
    except OSError:
        return False
    return (stat.S_ISDIR(info.st_mode) and not stat.S_ISLNK(info.st_mode)
            and info.st_uid == os.getuid() and not info.st_mode & 0o077)


def _is_launch_account(vibe_home):
    """True when *vibe_home* is the launch user's own Vibe account (implicit inheritance)."""
    launch = [Path.home() / ".vibe"]
    if env_home := os.environ.get("VIBE_HOME"):
        launch.append(Path(env_home))
    return any(Path(vibe_home).resolve() == candidate.resolve() for candidate in launch)


def pool_key(home, vibe_home, command, args, cwd, model):
    """Warm-worker identity: a lease never crosses profile, account, command, args, workspace or model."""
    return (home, vibe_home, stable_command_key(command), tuple(args), cwd, model)


def repair_launcher(command, default):
    """Only replace a missing Hermes snapshot launcher, not a custom override."""
    if not command:
        return command
    path = Path(command)
    parts = path.parts
    if (len(parts) >= 6 and parts[-6:-4] == ("runtime", "provider-plugins")
            and parts[-4].startswith(("owned-", "unswept-"))
            and parts[-3].startswith("_hermes_user_provider_")
            and parts[-2:] == ("mistral-acp", "vibe-acp-local")
            and not path.exists()):
        return default
    return command


def stable_command_key(command):
    """Pool-key form of a launcher path, stable across Hermes processes.

    Hermes materializes each plugin into a per-process staging directory
    (``runtime/provider-plugins/owned-<random>/...``), so the absolute launcher
    path differs on every start. Keying the warm pool on it would spawn a fresh
    Vibe worker for every process and never reuse one. Collapse the staging
    prefix to a constant; a custom launcher outside that tree keeps its path.
    """
    if not command:
        return command
    parts = Path(command).parts
    if (len(parts) >= 6 and parts[-6:-4] == ("runtime", "provider-plugins")
            and parts[-4].startswith(("owned-", "unswept-"))
            and parts[-3].startswith("_hermes_user_provider_")
            and parts[-2:] == ("mistral-acp", "vibe-acp-local")):
        return "<plugin>/vibe-acp-local"
    return str(command)


def response_from_wire(result, *, stream):
    if not isinstance(result, dict) or not isinstance(result.get("message"), dict):
        raise RuntimeError("Vibe returned an invalid structured completion")
    message = result["message"]
    calls = []
    for raw in message.get("tool_calls") or []:
        function = raw["function"]
        call_id, name, args = raw.get("id"), function.get("name"), function.get("arguments")
        if not call_id or not name or not isinstance(args, str):
            raise RuntimeError("Vibe returned an incomplete native tool call")
        calls.append(NS(id=call_id, call_id=call_id, type="function",
                        function=NS(name=name, arguments=args)))
    finish = result.get("finishReason")
    finish = "tool_calls" if calls else "length" if finish in {"length", "max_tokens"} else "stop"
    raw_usage = result["usage"]
    usage = NS(prompt_tokens=raw_usage["prompt_tokens"], completion_tokens=raw_usage["completion_tokens"],
               total_tokens=raw_usage["prompt_tokens"] + raw_usage["completion_tokens"],
               prompt_tokens_details=NS(cached_tokens=raw_usage.get("cached_tokens", 0)))
    model = result["model"]
    answer = NS(content=message.get("content"), reasoning_content=message.get("reasoning_content"),
                reasoning=message.get("reasoning_content"), reasoning_details=None, tool_calls=calls or None)
    if not stream:
        return NS(model=model, usage=usage, choices=[NS(message=answer, finish_reason=finish)])
    answer.tool_calls = [NS(index=i, **vars(call)) for i, call in enumerate(calls)] or None
    return [NS(model=model, usage=None, choices=[NS(index=0, delta=answer, finish_reason=finish)]),
            NS(model=model, usage=usage, choices=[])]


def _pool_home():
    from agent.secret_scope import is_multiplex_active
    from hermes_constants import get_hermes_home, get_routing_process_hermes_home, hermes_home_key
    from hermes_scope import current_state

    state = current_state()
    scope, secrets = state.scope, state.secrets
    home = hermes_home_key(get_hermes_home())
    launch = hermes_home_key(get_routing_process_hermes_home())
    if home != launch or (scope is not None and not scope.is_local):
        return None
    if scope is not None and hermes_home_key(scope.home()) != home:
        return None
    if secrets is not None and secrets.profile_home and hermes_home_key(secrets.profile_home) != home:
        return None
    # The launch profile's secrets are deliberately unstamped. A complete,
    # local runtime scope proves identity without allowing unbound reuse.
    if is_multiplex_active() and (scope is None or secrets is None):
        return None
    return home


def _routed_profile_home():
    """Home of a routed (non-launch) turn that proves its own identity, else None.

    Requires a local scope and a secret scope stamped with the same home; anything less stays refused.
    """
    from hermes_constants import get_hermes_home, get_routing_process_hermes_home, hermes_home_key
    from hermes_scope import current_state

    state = current_state()
    scope, secrets = state.scope, state.secrets
    if scope is None or not scope.is_local or secrets is None or not secrets.profile_home:
        return None
    home = hermes_home_key(get_hermes_home())
    if home == hermes_home_key(get_routing_process_hermes_home()):
        return None
    if hermes_home_key(scope.home()) != home or hermes_home_key(secrets.profile_home) != home:
        return None
    return home


def _pool_binding():
    """``(pool home, dedicated Vibe home or None)`` for a warm lease, or None to refuse.

    The launch profile keeps its own account (None). A routed profile is served only when the
    operator bound it in the launch environment to a dedicated, owner-only Vibe home that is not the
    launch user's account. Nothing here inherits the launch account implicitly.
    """
    home = _pool_home()
    if home is not None:
        return home, None
    home = _routed_profile_home()
    if home is None:
        return None
    vibe_home = _BINDINGS.get(home)
    if vibe_home is None or _is_launch_account(vibe_home) or not _owned_private_dir(vibe_home):
        return None
    return home, vibe_home


def client_class(base, stream_context, live, warm=None):
    class NativeVibeClient(base):
        marker_base_url = "process://mistral-vibe-native"
        default_args = ("--hermes-native",)
        placeholder_model = "mistral-acp-native"

        def _create_chat_completion(self, *, model=None, messages=None, tools=None,
                                    tool_choice=None, timeout=None, stream=False, **options):
            requested = str(model or "").strip()
            if not requested or requested in {self.placeholder_model, "mistral-acp"}:
                requested = None
            candidates = [timeout] if isinstance(timeout, (int, float)) else [
                getattr(timeout, name, None) for name in ("read", "connect", "write", "pool")
            ]
            seconds = max((t for t in candidates if isinstance(t, (int, float)) and t > 0), default=120.0)
            deadline = monotonic() + seconds

            def invoke(session, request, sink):
                self._select_requested_model(session, request, requested)
                payload = dict(sessionId=session["sessionId"], model=requested, messages=messages or [],
                               tools=tools or [], toolChoice=tool_choice, stream=stream)
                if options.get("temperature") is not None:
                    payload["temperature"] = options["temperature"]
                if (limit := options.get("max_tokens") or options.get("max_completion_tokens")) is not None:
                    payload["maxTokens"] = limit
                result = request(METHOD, payload, text_parts=live.StreamText(sink) if sink is not None else None)
                if requested and result.get("model") != requested:
                    raise RuntimeError("Vibe ACP answered with a different model than requested")
                return response_from_wire(result, stream=stream)

            def complete(sink):
                binding = _pool_binding() if warm is not None else None
                if warm is not None and binding is None:
                    raise RuntimeError(ROUTED_REFUSAL)
                if warm is not None:
                    home, vibe_home = binding
                    args = tuple(self._acp_args) + (('--vibe-home', vibe_home) if vibe_home else ())
                    key = pool_key(home, vibe_home, self._acp_command, args, self._acp_cwd, requested)
                    worker_type = warm.Worker

                    def create():
                        # A pool worker outlives the disposable SDK wrapper for a single call.
                        owner = type(self)(acp_command=self._acp_command, acp_args=args,
                                           acp_cwd=self._acp_cwd)
                        return worker_type(owner)

                    with warm.POOL.lease(key, create, deadline, sink) as worker:
                        def request(method, params, **kwargs):
                            return worker.request(method, params, deadline=deadline,
                                                  stall_seconds=STALL_SECONDS if method == METHOD else None,
                                                  **kwargs)
                        result = invoke(worker.session, request, sink)
                        if requested:
                            option = self._model_option(worker.session)
                            option["currentValue"] = requested
                        return result
                token = stream_context.set(sink)
                started = monotonic()
                try:
                    with self._session(max(0, deadline - monotonic()), allow_file_requests=False) as (session, request):
                        if warm is not None:
                            warm.log_ready('one-shot', started)
                        return invoke(session, request, sink)
                finally:
                    stream_context.reset(token)

            return live.LiveStream(complete, requested or self.placeholder_model, structured=True) if stream else complete(None)

    return NativeVibeClient

"""Hermes-side client for structured inference through the local Vibe ACP extension."""
import json
import logging
import os
import stat
from asyncio import to_thread
from pathlib import Path
from time import monotonic
from types import SimpleNamespace as NS

METHOD = "_hermes/v1/complete"
STALL_SECONDS = 40.0
# Launch-environment only (never a profile .env or a request). Deny by default.
SHARED_VIBE_HOME_ENV = "MISTRAL_ACP_SHARED_VIBE_HOME"
ROUTED_PROFILE_HOMES_ENV = "MISTRAL_ACP_ROUTED_PROFILE_HOMES"
ROUTED_REFUSAL = "Mistral Vibe ACP is available only in the local launch profile"
log = logging.getLogger("mistral_acp.native")


def load_shared_vibe_home(raw):
    """The one operator-set Vibe home shared by all allowlisted routed profiles, or None."""
    if not raw or not raw.strip():
        return None
    if not Path(raw.strip()).is_absolute():
        log.error("%s must be an absolute path; routed profiles stay refused", SHARED_VIBE_HOME_ENV)
        return None
    return str(Path(raw.strip()))


def load_routed_profiles(raw):
    """Canonical allowlist of profile homes that may be served from the shared Vibe home."""
    if not raw or not raw.strip():
        return frozenset()
    from hermes_constants import hermes_home_key
    try:
        data = json.loads(raw)
    except ValueError:
        log.error("%s is not valid JSON; no routed profile is allowed", ROUTED_PROFILE_HOMES_ENV)
        return frozenset()
    if not isinstance(data, list):
        log.error("%s must be a JSON list of absolute profile homes", ROUTED_PROFILE_HOMES_ENV)
        return frozenset()
    homes = set()
    for entry in data:
        if not isinstance(entry, str) or not Path(entry).is_absolute():
            log.error("%s contains an invalid entry; no routed profile is allowed", ROUTED_PROFILE_HOMES_ENV)
            return frozenset()
        homes.add(hermes_home_key(entry))
    return frozenset(homes)


def _load_launch_config():
    try:
        return (load_shared_vibe_home(os.environ.get(SHARED_VIBE_HOME_ENV)),
                load_routed_profiles(os.environ.get(ROUTED_PROFILE_HOMES_ENV)))
    except Exception:  # fail closed: a broken allowlist binds nothing
        log.exception("routed-profile configuration could not be loaded; routed profiles stay refused")
        return None, frozenset()


_SHARED_HOME, _ROUTED_HOMES = _load_launch_config()


def _owned_private_dir(path):
    """A real directory (not a symlink), owned by this user, with no group/other permission bits."""
    try:
        directory = Path(path)
        if directory.resolve(strict=True) != directory:
            return False
        info = directory.lstat()
    except (OSError, RuntimeError):
        return False
    return (stat.S_ISDIR(info.st_mode) and not stat.S_ISLNK(info.st_mode)
            and info.st_uid == os.getuid() and not info.st_mode & 0o077)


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


def response_from_wire(result, *, stream, proxy_strict=False):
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
    if proxy_strict and not calls and finish not in {"stop", "length", "max_tokens", "content_filter"}:
        raise RuntimeError("Vibe returned an unknown native finish reason")
    finish = ("tool_calls" if calls else "length" if finish in {"length", "max_tokens"}
              else "content_filter" if proxy_strict and finish == "content_filter" else "stop")
    raw_usage = result["usage"]
    usage = NS(prompt_tokens=raw_usage["prompt_tokens"], completion_tokens=raw_usage["completion_tokens"],
               total_tokens=raw_usage["prompt_tokens"] + raw_usage["completion_tokens"],
               prompt_tokens_details=NS(cached_tokens=raw_usage.get("cached_tokens", None if proxy_strict else 0)))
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
    """``(pool home, shared Vibe home or None)`` for a warm lease, or None to refuse.

    The launch profile keeps its own account (None), exactly as before. A routed profile is served
    only when it is on the launch-set allowlist AND the launch set a valid shared Vibe home; the
    shared home is passed explicitly (``--vibe-home``), never inherited from the launch account.
    """
    home = _pool_home()
    if home is not None:
        return home, None
    home = _routed_profile_home()
    if home is None or home not in _ROUTED_HOMES:
        return None
    if _SHARED_HOME is None or not _owned_private_dir(_SHARED_HOME):
        return None
    return home, _SHARED_HOME


def bound_launcher_args(args, binding):
    """Build the exact account selection for an authenticated local binding."""
    if binding is None:
        raise RuntimeError(ROUTED_REFUSAL)
    if any(arg == "--vibe-home" or arg.startswith("--vibe-home=") for arg in args):
        raise RuntimeError("Unexpected caller-selected Vibe home")
    home = binding[1]
    return tuple(args) + (("--vibe-home", home) if home else ())


class ImageInputUnsupported(RuntimeError):
    """The selected model cannot see images.

    Hermes reads the wording: "does not support image input" makes the agent loop drop the images
    and retry the same model instead of switching provider, and status 400 with
    "model_not_supported" sends an auxiliary vision call on to its configured fallback_chain.
    """
    status_code = 400

    def __init__(self, model):
        super().__init__(f"Mistral Vibe ACP: model {model!r} does not support image input "
                         "(model_not_supported). Use a vision model, e.g. via auxiliary.vision.")


def has_image(messages):
    return any(isinstance(part, dict) and part.get("type") == "image_url"
               for row in messages if isinstance(row.get("content"), list) for part in row["content"])


class AsyncNativeVibeClient:
    """Awaitable facade for Hermes' async auxiliary calls (vision_analyze among them).

    The call runs in a thread, which keeps the caller's context variables. A requested stream is
    answered with the complete response, which Hermes' auxiliary path accepts.
    """

    def __init__(self, sync_client):
        self._sync = sync_client
        self.api_key, self.base_url = sync_client.api_key, sync_client.base_url
        self.chat = NS(completions=NS(create=self._create))

    async def _create(self, **kwargs):
        kwargs.pop("stream", None)
        kwargs.pop("stream_options", None)
        return await to_thread(self._sync.chat.completions.create, **kwargs)

    def close(self):
        self._sync.close()


def client_class(base, stream_context, live, warm=None, vision_support=lambda model: None,
                 proxy_generation=lambda env: None):
    class NativeVibeClient(base):
        HERMES_ASYNC_CLIENT = AsyncNativeVibeClient
        marker_base_url = "process://mistral-vibe-native"
        default_args = ("--hermes-native",)
        placeholder_model = "mistral-acp-native"

        def _create_chat_completion(self, *, model=None, messages=None, tools=None,
                                    tool_choice=None, timeout=None, stream=False, **options):
            requested = str(model or "").strip()
            if not requested or requested in {self.placeholder_model, "mistral-acp"}:
                requested = None
            # Only a definite "no" refuses; an unknown model is left for Mistral to judge.
            if (not options.get("_hermes_proxy") and requested and vision_support(requested) is False
                    and has_image(messages or [])):
                raise ImageInputUnsupported(requested)
            candidates = [timeout] if isinstance(timeout, (int, float)) else [
                getattr(timeout, name, None) for name in ("read", "connect", "write", "pool")
            ]
            seconds = max((t for t in candidates if isinstance(t, (int, float)) and t > 0), default=120.0)
            deadline = monotonic() + seconds

            def invoke(session, request, sink):
                self._select_requested_model(session, request, requested)
                payload = dict(sessionId=session["sessionId"], model=requested, messages=messages or [],
                               tools=tools or [], toolChoice=tool_choice, stream=stream)
                # Never forward temperature: Mistral 5 rejects anything but 1.0 (HTTP 400), and
                # request middleware may inject one. Vibe applies the model's own default.
                if (limit := options.get("max_tokens") or options.get("max_completion_tokens")) is not None:
                    payload["maxTokens"] = limit
                if options.get("_hermes_proxy") is True:
                    payload["proxyStrict"] = True
                    payload["proxyGeneration"] = options.get("_hermes_proxy_generation")
                # Proxy text is held until the raw response identity and usage are proven.
                result = request(METHOD, payload, text_parts=live.StreamText(sink)
                                 if sink is not None and options.get("_hermes_proxy") is not True else None)
                if requested and result.get("model") != requested:
                    raise RuntimeError("Vibe ACP answered with a different model than requested")
                return response_from_wire(result, stream=stream, proxy_strict=options.get("_hermes_proxy") is True)

            def complete(sink):
                binding = _pool_binding() if warm is not None else None
                if warm is not None and binding is None:
                    raise RuntimeError(ROUTED_REFUSAL)
                if warm is not None:
                    home, vibe_home = binding
                    launcher_args = tuple(self._acp_args)
                    if options.get("_hermes_proxy") is True:
                        if vibe_home is not None:
                            raise RuntimeError(ROUTED_REFUSAL)
                        generation = proxy_generation(self._process_env())
                        if not generation or generation != options.get("_hermes_proxy_generation"):
                            raise RuntimeError("Proxy account generation changed")
                        launcher_args += ("--hermes-proxy-mode",)
                    args = bound_launcher_args(launcher_args, binding)
                    key = pool_key(home, vibe_home, self._acp_command, args, self._acp_cwd, requested)
                    if options.get("_hermes_proxy") is True:
                        key = (*key, generation)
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

            return live.LiveStream(complete, requested or self.placeholder_model, structured=True,
                                   bounded=options.get("_hermes_proxy") is True) if stream else complete(None)

    return NativeVibeClient

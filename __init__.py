"""A structured Hermes model provider over Mistral Vibe's local ACP process."""
from contextvars import ContextVar
import importlib.util
from pathlib import Path
import sys

from agent.acp_client import ACPClient
from providers import register_provider
from providers.base import ProviderProfile


def _load_sibling(name):
    spec = importlib.util.spec_from_file_location(f'{__name__}.{name}', Path(__file__).with_name(f'{name}.py'))
    if spec is None or spec.loader is None:
        raise ImportError(f'Cannot load Mistral ACP component: {name}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # This plugin's own namespace only.
    spec.loader.exec_module(module)
    return module


class VibeTransport(ACPClient):
    default_command = str(Path(__file__).with_name('vibe-acp-local').resolve())
    default_args = ('--hermes-native',)
    marker_base_url = 'process://mistral-vibe-native'
    placeholder_model = 'mistral-acp'
    label = 'Mistral Vibe ACP'
    missing_command_hint = ('Install the supported Vibe version: uv tool install mistral-vibe==2.24.5 '
                            '(or see the README for a plugin-private venv).')
    auth_required_hint = 'Sign in using the Mistral Vibe CLI: vibe --setup.'

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        process_env = self._process_env

        def scoped_env():
            env = dict(process_env())
            env.pop(_catalog.PROFILE_ENV, None)
            binding = _native._pool_binding()
            if binding is not None and binding[1] is None:
                env[_catalog.PROFILE_ENV] = binding[0]
            return env

        self._process_env = scoped_env

    def _spawn(self):
        # Also gate the inherited short-lived ACP routes (including discovery).
        # The warm pool already computes the binding before leasing a worker.
        binding = _native._pool_binding()
        if binding is None:
            raise RuntimeError(_native.ROUTED_REFUSAL)
        args = tuple(self._acp_args)
        home = binding[1]
        if home is not None:
            if args[-2:] != ('--vibe-home', home):
                raise RuntimeError(_native.ROUTED_REFUSAL)
            args = args[:-2]
        if _native.bound_launcher_args(args, binding) != tuple(self._acp_args):
            raise RuntimeError(_native.ROUTED_REFUSAL)
        process = super()._spawn()
        if (stream := _STREAM.get()) is not None:
            stream.attach(process.terminate)
        return process

    def list_models(self, *, timeout_seconds=15.0):
        binding = _native._pool_binding()
        args = _native.bound_launcher_args(self._acp_args, binding)
        # Client wrappers may be shared across concurrent turns; never mutate argv in place.
        owner = type(self)(acp_command=self._acp_command, acp_args=args, acp_cwd=self._acp_cwd)
        return ACPClient.list_models(owner, timeout_seconds=timeout_seconds)

    @staticmethod
    def _model_option(result):
        return next((item for item in (result or {}).get('configOptions', [])
                     if isinstance(item, dict) and 'model' in (item.get('id'), item.get('category'))), {})

    def _select_requested_model(self, session, request, requested):
        if not requested:
            return
        option = self._model_option(session)
        offered = {item.get('value') for item in option.get('options', [])
                   if isinstance(item, dict) and not self.model_entry_disabled(item)}
        if requested not in offered:
            raise RuntimeError(f'Vibe does not offer {requested!r} in this session. Check your Vibe model configuration.')
        if option.get('currentValue') != requested:
            selection = request('session/set_config_option', {
                'sessionId': session['sessionId'], 'configId': option.get('id') or 'model', 'value': requested,
            })
            if self._model_option(selection).get('currentValue') != requested:
                raise RuntimeError(f'Vibe did not confirm model {requested!r}')


_STREAM = ContextVar('mistral_acp_stream', default=None)
_catalog = _load_sibling('vibe_model_catalog')
_native = _load_sibling('native_provider')
_ALIASES = {'large': 'mistral-large-4', 'flash': 'mistral-5-flash', 'nano': 'mistral-5-nano',
            'medium': 'mistral-medium-latest', 'glm': 'zai-glm-5-3',
            'glm-flash': 'zai-glm-5-3-flash', 'deepseek': 'deepseek-v4-1-flash-1017',
            'ds': 'deepseek-v4-1-flash-1017'}


def _vision_support(model):
    """True/False from the account's live catalog, None when the model is not listed."""
    wanted = _ALIASES.get(model, model)
    return next((bool(m['vision']) for m in _catalog.read_cache() or () if m['id'] == wanted and 'vision' in m), None)


class _ModelCapabilities(dict):
    """Per-model metadata Hermes reads before routing an image; follows the catalog cache."""

    def get(self, model, default=None):
        vision = _vision_support(model)
        return default if vision is None else {'supports_vision': vision}


_client = _native.client_class(VibeTransport, _STREAM, _load_sibling('live_stream'), _load_sibling('warm_session'),
                               vision_support=_vision_support, proxy_generation=_catalog.account_generation)


class MistralACPProfile(ProviderProfile):
    def fetch_models(self, **_):
        """The account's tool-calling chat models. The Vibe child fetches Mistral's `/v1/models` with
        Vibe's own sign-in and caches it; Hermes only reads that cache, never a credential."""
        if _native._pool_binding() is None:
            return None
        models = _catalog.read_cache(_catalog.TTL_SECONDS)
        if models is None:
            try:
                _client().list_models()  # a fresh child refreshes the cache while it starts
            except Exception:
                pass
            models = _catalog.read_cache()
        return [m['id'] for m in models] if models else None

    def get_model_context_length(self, model):
        wanted = self.model_aliases.get(model, model)
        return next((m['context'] for m in _catalog.read_cache() or () if m['id'] == wanted), None)

    def subscription_proxy_adapter(self, *, models: frozenset[str]):
        # The extension is optional on pre-contract Hermes releases.
        try:
            from hermes_sdk.subscription_proxy import ProxyReply, SubscriptionProxyAdapter
        except ImportError:
            return None
        binding = _native._pool_binding()
        if binding is None or binding[1] is not None:
            return None
        def proxy_client():
            # Fixed package launcher, args and local profile working directory.
            # No ambient ACP command override or caller-supplied workspace.
            return _client(acp_command=_client.default_command, acp_args=_client.default_args,
                           acp_cwd=binding[0])
        adapter = _load_sibling("subscription_proxy")
        return adapter.make_adapter(SubscriptionProxyAdapter, ProxyReply, models,
                                    proxy_client, _native._pool_binding, _catalog)

    def create_client(self, **kwargs):
        # Always use this package's scoped launcher, not an inherited launcher
        # path or argv from a prior plugin revision or CLI installation.
        for key in ('command', 'args', 'acp_command', 'acp_args', 'cwd'):
            kwargs.pop(key, None)
        return _client(**kwargs)


register_provider(MistralACPProfile(
    name='mistral-acp',
    aliases=('vibe-acp', 'mistral-vibe-acp', 'mistral-acp-native'),
    api_mode='chat_completions',
    display_name='Mistral Vibe (ACP)',
    description='Local Vibe ACP with structured Hermes-owned tools and live streaming',
    signup_url='https://console.mistral.ai/',
    env_vars=(),
    base_url=_client.marker_base_url,
    auth_type='external_process',
    process_command=_client.default_command,
    process_args=_client.default_args,
    login_args=('--setup',),
    supports_health_check=False,
    supports_vision=False,
    # Vibe tool messages are plain strings: Hermes must send tool images as a text summary.
    supports_vision_tool_messages=False,
    model_capabilities=_ModelCapabilities(),
    supports_streaming=True,
    # Offline floor; the live catalog (fetch_models) adds whatever else the account can use.
    fallback_models=('mistral-large-4', 'mistral-5-flash', 'mistral-5-nano', 'mistral-medium-latest',
                     'zai-glm-5-3', 'zai-glm-5-3-flash', 'deepseek-v4-1-flash-1017'),
    model_aliases=dict(_ALIASES),
))

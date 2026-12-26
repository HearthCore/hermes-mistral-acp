"""Version-scoped Vibe launcher: temporary model selection and opt-in Hermes inference."""
from importlib.metadata import version
import os
from pathlib import Path
import runpy
import sys


SUPPORTED_VERSION = "2.24.5"


def session_model_setter(original, operation, response, invalid_request, layer):
    async def set_config_option(self, config_id, session_id, value, **kwargs):
        if config_id != "model":
            return await original(self, config_id, session_id, value, **kwargs)
        session = self._get_session(session_id)
        config = session.app_server.resources.config
        if not isinstance(value, str) or not any(m.alias == value for m in config.current.models):
            raise invalid_request(f"Unsupported model {value!r}")
        if config.current.active_model.alias != value:
            result = await config.write(
                [operation(op="set", path="/active_model", value=value, target_layer=layer)],
                reason="ACP session model selection",
                reload_runtime=True,
            )
            if result.rejected or result.failures or config.current.active_model.alias != value:
                raise invalid_request(f"Could not select session model {value!r}")
        return response(config_options=self._config_options(session))

    return set_config_option


def offer_catalog_models(*, proof_only=False, proxy_mode=False, startup_generation=None):
    """Add the account's live Mistral chat models to Vibe's defaults so they appear in the
    session model list. A user-defined model with the same alias still wins. Fails soft."""
    from vibe.core.config import vibe_schema
    from vibe.core.config.models import ModelConfig

    catalog = runpy.run_path(str(Path(__file__).with_name("vibe_model_catalog.py")))
    provider = vibe_schema.DEFAULT_PROVIDERS[0]  # Mistral's own host only: never send the key elsewhere
    generation = startup_generation
    bind_proxy_proof = proxy_mode or proof_only
    if bind_proxy_proof and catalog["account_generation"](os.environ) != generation:
        generation = None
    # The caller strips inherited MISTRAL_API_KEY before entering this launcher.
    # Bind evidence to a generation observed before native credential loading.
    vibe_schema.load_dotenv_values()
    if bind_proxy_proof and catalog["account_generation"](os.environ) != generation:
        generation = None
    if bind_proxy_proof and (generation is None or not catalog["native_static_key_matches"](
            os.environ, vibe_schema.dotenv_values, generation, provider.api_key_env_var)):
        raise SystemExit("Native static Mistral credential source could not be verified")
    if proxy_mode:
        models = catalog["read_proxy_catalog"](os.environ)
        if not models or generation is None:
            raise SystemExit("No fresh scoped Mistral catalog evidence was recorded")
        os.environ["MISTRAL_ACP_PROXY_GENERATION"] = generation
    else:
        models = catalog["refresh"](provider.api_base, os.environ.get(provider.api_key_env_var),
                                    proof_env=os.environ if proof_only else None,
                                    proof_generation=generation, force=proof_only)
    if proof_only:
        return bool(models and catalog["read_proxy_catalog"](os.environ))
    known = {m.alias for m in vibe_schema.DEFAULT_MODELS}
    for item in models or []:
        if item["id"] not in known:
            vibe_schema.DEFAULT_MODELS.append(ModelConfig(
                name=item["id"], provider=provider.name, alias=item["id"], display_name=item["label"],
                temperature=1.0 if item["reasoning"] else 0.2, supports_images=item["vision"]))


def take_vibe_home(argv):
    """Remove the launcher-supplied ``--vibe-home PATH`` pair from *argv* in place; return PATH or None.

    Only the launcher passes this flag, from the operator's launch configuration. It must be
    absolute and given at most once.
    """
    if "--vibe-home" not in argv:
        return None
    if argv.count("--vibe-home") > 1:
        raise SystemExit("--vibe-home may be given only once")
    index = argv.index("--vibe-home")
    if index + 1 >= len(argv) or not Path(argv[index + 1]).is_absolute():
        raise SystemExit("--vibe-home needs an absolute path")
    path = argv[index + 1]
    del argv[index:index + 2]
    return path


def main():
    installed = version("mistral-vibe")
    if installed != SUPPORTED_VERSION:
        raise SystemExit(
            f"This local Vibe ACP extension supports {SUPPORTED_VERSION}, not {installed}. "
            "Use stock vibe-acp explicitly or review the extension for the new Vibe release."
        )
    if "--hermes-native" in sys.argv[1:]:
        sys.argv.remove("--hermes-native")
    proxy_mode = "--hermes-proxy-mode" in sys.argv[1:]
    os.environ.pop("MISTRAL_ACP_PROXY_MODE", None)
    os.environ.pop("MISTRAL_ACP_PROXY_GENERATION", None)
    if proxy_mode:
        sys.argv.remove("--hermes-proxy-mode")
        os.environ["MISTRAL_ACP_PROXY_MODE"] = "1"
    # Set VIBE_HOME explicitly before Vibe is imported or reads its config (routed profiles only).
    if (vibe_home := take_vibe_home(sys.argv)) is not None:
        os.environ["VIBE_HOME"] = vibe_home
    # Child-only overrides. The vendor CLI remains the owner of its sign-in;
    # do not inherit a metered key supplied by the Hermes process.
    os.environ.pop("MISTRAL_API_KEY", None)
    os.environ.pop("DEBUG_MODE", None)
    os.environ["VIBE_ENABLE_TELEMETRY"] = "false"
    os.environ["VIBE_ENABLE_CONNECTORS"] = "false"
    os.environ["VIBE_DEFAULT_AGENT"] = "ask"
    os.environ["VIBE_DISABLED_TOOLS"] = '["*"]'
    catalog = runpy.run_path(str(Path(__file__).with_name("vibe_model_catalog.py")))
    proof_only = "--hermes-proxy-catalog" in sys.argv[1:]
    generation = catalog["account_generation"](os.environ) if proxy_mode or proof_only else None
    if proof_only:
        if generation is None or not offer_catalog_models(proof_only=True, startup_generation=generation):
            raise SystemExit("No fresh scoped Mistral catalog evidence was recorded")
        print("Fresh scoped Mistral catalog evidence recorded")
        return
    from vibe.acp.entrypoint import main as vibe_main

    if not any(flag in sys.argv[1:] for flag in ("--setup", "--help", "-h", "--version", "-v")):
        from acp.schema import SetSessionConfigOptionResponse
        from vibe.acp.agent import VibeAcpAgent
        from vibe.acp.exceptions import InvalidRequestError
        from vibe.app_server.protocol import ConfigWriteOpWire
        from vibe.core.config.layers.overrides import OverridesLayer

        VibeAcpAgent.set_config_option = session_model_setter(
            VibeAcpAgent.set_config_option, ConfigWriteOpWire,
            SetSessionConfigOptionResponse, InvalidRequestError, OverridesLayer.NAME,
        )
        install = runpy.run_path(str(Path(__file__).with_name("vibe_native_completion.py")))["install"]
        install(VibeAcpAgent)
        offer_catalog_models(proxy_mode=proxy_mode, startup_generation=generation)
    vibe_main()


if __name__ == "__main__":
    main()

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


def offer_catalog_models():
    """Add the account's live Mistral chat models to Vibe's defaults so they appear in the
    session model list. A user-defined model with the same alias still wins. Fails soft."""
    from vibe.core.config import vibe_schema
    from vibe.core.config.models import ModelConfig

    catalog = runpy.run_path(str(Path(__file__).with_name("vibe_model_catalog.py")))
    provider = vibe_schema.DEFAULT_PROVIDERS[0]  # Mistral's own host only: never send the key elsewhere
    vibe_schema.load_dotenv_values()
    models = catalog["refresh"](provider.api_base, os.environ.get(provider.api_key_env_var))
    known = {m.alias for m in vibe_schema.DEFAULT_MODELS}
    for item in models or []:
        if item["id"] not in known:
            vibe_schema.DEFAULT_MODELS.append(ModelConfig(
                name=item["id"], provider=provider.name, alias=item["id"], display_name=item["label"],
                temperature=1.0 if item["reasoning"] else 0.2, supports_images=item["vision"]))


def main():
    installed = version("mistral-vibe")
    if installed != SUPPORTED_VERSION:
        raise SystemExit(
            f"This local Vibe ACP extension supports {SUPPORTED_VERSION}, not {installed}. "
            "Use stock vibe-acp explicitly or review the extension for the new Vibe release."
        )
    if "--hermes-native" in sys.argv[1:]:
        sys.argv.remove("--hermes-native")
    # Child-only overrides. The vendor CLI remains the owner of its sign-in;
    # do not inherit a metered key supplied by the Hermes process.
    os.environ.pop("MISTRAL_API_KEY", None)
    os.environ.pop("DEBUG_MODE", None)
    os.environ["VIBE_ENABLE_TELEMETRY"] = "false"
    os.environ["VIBE_ENABLE_CONNECTORS"] = "false"
    os.environ["VIBE_DEFAULT_AGENT"] = "ask"
    os.environ["VIBE_DISABLED_TOOLS"] = '["*"]'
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
        offer_catalog_models()
    vibe_main()


if __name__ == "__main__":
    main()

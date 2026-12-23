# Mistral Vibe ACP for Hermes Agent

A community model provider that uses the local Mistral Vibe CLI over Agent Client Protocol (ACP). Hermes owns the conversation, structured tool calls, approvals, execution and streaming display. This is an independent integration, not endorsed by Mistral or Nous Research. It does not use the separate `mistral-vibe` HTTP plugin.

## Install

Requires Hermes Agent **0.23.4 or newer**, `uv`, and **Mistral Vibe 2.24.5**. The release was tested on macOS. Install and sign in to Vibe first:

```sh
uv tool install mistral-vibe==2.24.5
vibe --setup
hermes plugins install Thorballer/hermes-mistral-acp --enable
```

Select **Mistral Vibe (ACP)** in `/model`, or use `hermes -z 'Reply with OK.' --provider mistral-acp -m deepseek-v4-1-flash-1017`. Model choices are Mistral Large 4, GLM 5.3, GLM 5.3 Flash, and DeepSeek V4.1 Flash, subject to Vibe's session model configuration and your Mistral account. Use the Vibe CLI to configure models not offered by its default installation; the plugin will reject an unavailable model rather than silently switch. Aliases: `large`, `glm`, `glm-flash`, and `deepseek`.

## Security, privacy and compatibility

- Each request is sent over stdio to an installed Vibe subprocess. Vibe itself reads its own configuration and sign-in, and its backend makes the inference calls to Mistral. This plugin does not open Vibe's credential files or the system keychain directly; nothing is copied into Hermes's credential pool. The process does not inherit a Hermes `MISTRAL_API_KEY`. A separately configured Vibe account or API key is controlled by Vibe.
- A version-checked Python shim changes behavior only inside the launched Vibe process. It uses Vibe's session override layer for model selection, disables Vibe prompt execution on this transport, and disables Vibe tools, connectors and optional telemetry in the child. Neither installed Vibe code nor its saved config is edited. If the required version is missing, the plugin fails closed.
- Warm workers are reused only in the local launch profile and separated by model and workspace. Hosted, foreign-profile, and unbound multiplex requests fail closed rather than using the launch user's account. The pool is bounded; idle workers expire after one hour. Each turn gets a fresh ACP session on a warm process, so no conversation state carries between turns and the prompt prefix stays byte-identical for server-side caching. No silent fallback to HTTP or the stock Vibe coding loop. Text and function calls are supported; image inputs are not.
- **Billing is not guaranteed.** Vibe handles authentication and inference. Hermes token counts do not establish the credit bucket charged; confirm usage with Mistral before relying on a subscription allowance.

## Billing and the `--hermes-native` fallback

Mistral's 2026-11-23 allowance change moves usage from third-party tools onto the monthly API allowance, while keeping "the use of Mistral harnesses via ACP with third-party tools" accepted. This plugin is that shape: the agent is Mistral's own `vibe-acp`, and the ACP client is Hermes.

The one place this plugin is **not** stock Vibe is `--hermes-native`, which bypasses Vibe's coding prompt and agent loop so Hermes owns the tool loop. Vibe still authenticates, still builds the request with its own backend and request builders, and still sends it — but its agent loop does not run.

If Mistral's classifier requires the Vibe agent loop to have run, that bypass is what would move usage to the API allowance. To fall back to unambiguously stock Vibe, remove `--hermes-native` from the launcher arguments in `__init__.py`. You lose structured tool calls and pay the harness's prompt overhead, but the session is then stock Vibe end to end.

Verify empirically after a billing-period reset: note the Vibe Code budget percentage and the API usage figure, run several turns, and re-check. If Vibe moved and API did not, the carve-out applies.

## Operator-bound routed profiles (opt-in, default off)

By default a routed Hermes profile (for example `developer` served from a launch process of another profile) is refused before any subprocess starts. Serving one is an explicit operator decision, made in the launch environment, never in a profile's own `.env` or in a request:

- `MISTRAL_ACP_PROFILE_VIBE_HOMES` is a JSON object mapping an absolute profile home to a **dedicated** absolute Vibe home, for example `{"/root/.hermes/profiles/developer": "/root/.hermes/profiles/developer/vibe-home"}`.
- The Vibe home must be a real directory (no symlink), owned by the gateway user, mode `0700`, and must not be the launch user's own Vibe account (`~/.vibe` or the launch `VIBE_HOME`). Any other shape refuses the profile.
- The routed turn must carry a local scope whose home and stamped secret home both equal the mapped profile home. Hosted scopes and unstamped or foreign secrets are refused.
- Each bound profile gets its own warm-worker pool key (profile, Vibe home, command, args, workspace, model). The worker runs `vibe-acp` with `--vibe-home` set, so the Vibe sign-in and `config.toml` come from that dedicated home. Nothing is copied from the launch account or from Hermes secrets.

Activation (pilot: developer), done by the operator and not by this plugin:

1. Install the pinned Vibe 2.24.5 (`uv tool install mistral-vibe==2.24.5`) and make sure the launcher resolves it (see Limitations).
2. Create the dedicated home with mode `0700` and sign in there yourself: `mkdir -m 700 <vibe-home>`, then `VIBE_HOME=<vibe-home> vibe --setup`. Do not copy `.env`, keychain entries or `config.toml` from another home.
3. Set `MISTRAL_ACP_PROFILE_VIBE_HOMES` in the gateway launch environment (systemd unit or equivalent), then restart the gateway through the normal approved process. The plugin reads the variable once at load; a malformed value logs an error and binds nothing.

Rollback: unset `MISTRAL_ACP_PROFILE_VIBE_HOMES` (or remove the profile's entry) and restart the gateway. Routed requests are refused again immediately after the restart. The dedicated Vibe home can be kept or deleted by the operator; the plugin never writes to it beyond what Vibe itself does.

Limitations:
- A bound Vibe home is a separate account only if the operator signs in with a separate Mistral account or key. The plugin does not verify billing or account identity.
- `/etc/mistral-vibe` (managed config) and the Vibe installation are shared by all profiles on the host.
- Only the warm, structured path is bound. The one-shot path has no binding and stays unavailable to routed profiles.
- Unit tests cover the decision logic and the shim argument handling; live inference was not exercised for this change.

## Development

This provider builds on Hermes's shared `ACPClient`. Run `PYTHONPATH=/path/to/hermes-agent python3 -m unittest discover -p 'test_*.py'` and `hermes plugins validate "$PWD" --install-deps`. Compatibility with Vibe is pinned because the subprocess shim uses its Python runtime internals.

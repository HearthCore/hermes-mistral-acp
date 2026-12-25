# Mistral Vibe ACP for Hermes Agent

A community model provider that uses the local Mistral Vibe CLI over Agent Client Protocol (ACP). Hermes owns the conversation, structured tool calls, approvals, execution and streaming display. This is an independent integration, not endorsed by Mistral or Nous Research. It does not use the separate `mistral-vibe` HTTP plugin.

## Install

Requires Hermes Agent **0.23.4 or newer**, `uv`, and **Mistral Vibe 2.24.5**. Tested on macOS and Linux (POSIX `sh`, no OS-specific code). Install and sign in to Vibe first:

```sh
uv tool install mistral-vibe==2.24.5
vibe --setup
hermes plugins install Thorballer/hermes-mistral-acp --enable
```

Already running a different global Vibe (the plugin refuses any version but 2.24.5)? Keep it and give the plugin its own copy instead of the `uv tool install` line. The launcher prefers this venv (override the path with `HERMES_MISTRAL_ACP_VIBE_DIR`); sign-in is still shared through Vibe's own config:

```sh
d="${XDG_DATA_HOME:-$HOME/.local/share}/hermes-mistral-acp/vibe"
uv venv "$d" && uv pip install --python "$d/bin/python" mistral-vibe==2.24.5
```

A newer global Vibe may have written config that 2.24.5 cannot parse (e.g. `thinking = "xhigh"`, which fails with a `VibeConfigSchema` validation error). Create `"$d/home"` to opt in to a private `VIBE_HOME` for the plugin; the launcher uses it unless `VIBE_HOME` is already set. Sign in there with `VIBE_HOME="$d/home" "$d/bin/vibe" --setup`, or link your existing `~/.vibe/.env` into it.

Select **Mistral Vibe (ACP)** in `/model`, or use `hermes -z 'Reply with OK.' --provider mistral-acp -m mistral-5-flash`. Aliases: `large`, `flash`, `nano`, `medium`, `glm`, `glm-flash`, `deepseek`.

### Which models are offered

The list is live. On startup the Vibe child calls Mistral's `GET /v1/models` with Vibe's own sign-in, keeps chat models that support function calling (no audio, OCR, embedding, moderation or deprecated rows, one id per underlying model) and adds them to the session model list. It caches the result for 10 minutes in `$XDG_CACHE_HOME/hermes-mistral-acp/models.json`. Hermes reads that file, with no credentials, for the `/model` picker and each model's context window. Today that includes Mistral 5 Flash and Nano, Large 4, Medium, Small, Ministral, Codestral, GLM and DeepSeek. Models defined in your own Vibe config keep priority for the same alias. If the API is unreachable the last cache, then a built-in list, is used. The plugin rejects an unavailable model rather than silently switch.

## Security, privacy and compatibility

- Each request is sent over stdio to an installed Vibe subprocess. Vibe itself reads its own configuration and sign-in, and its backend makes the inference calls to Mistral. This plugin does not open Vibe's credential files or the system keychain directly; nothing is copied into Hermes's credential pool. The process does not inherit a Hermes `MISTRAL_API_KEY`. A separately configured Vibe account or API key is controlled by Vibe.
- A version-checked Python shim changes behavior only inside the launched Vibe process. It uses Vibe's session override layer for model selection, disables Vibe prompt execution on this transport, and disables Vibe tools, connectors and optional telemetry in the child. Neither installed Vibe code nor its saved config is edited. If the required version is missing, the plugin fails closed.
- Warm workers are reused only in the local launch profile and separated by model and workspace. Hosted, foreign-profile, and unbound multiplex requests fail closed rather than using the launch user's account. The pool is bounded; idle workers expire after one hour. Each turn gets a fresh ACP session on a warm process, so no conversation state carries between turns and the prompt prefix stays byte-identical for server-side caching. No silent fallback to HTTP or the stock Vibe coding loop. Text, function calls, and inline images on user messages are supported. Models the catalog marks without vision refuse images with `does not support image input`, so Hermes can describe them through `auxiliary.vision` instead.
- **Billing is not guaranteed.** Vibe handles authentication and inference. Hermes token counts do not establish the credit bucket charged; confirm usage with Mistral before relying on a subscription allowance.

## Billing and the `--hermes-native` fallback

Mistral's 2026-11-23 allowance change moves usage from third-party tools onto the monthly API allowance, while keeping "the use of Mistral harnesses via ACP with third-party tools" accepted. This plugin is that shape: the agent is Mistral's own `vibe-acp`, and the ACP client is Hermes.

The one place this plugin is **not** stock Vibe is `--hermes-native`, which bypasses Vibe's coding prompt and agent loop so Hermes owns the tool loop. Vibe still authenticates, still builds the request with its own backend and request builders, and still sends it — but its agent loop does not run.

If Mistral's classifier requires the Vibe agent loop to have run, that bypass is what would move usage to the API allowance. To fall back to unambiguously stock Vibe, remove `--hermes-native` from the launcher arguments in `__init__.py`. You lose structured tool calls and pay the harness's prompt overhead, but the session is then stock Vibe end to end.

Verify empirically after a billing-period reset: note the Vibe Code budget percentage and the API usage figure, run several turns, and re-check. If Vibe moved and API did not, the carve-out applies.

## Operator-allowlisted routed profiles (opt-in, default off)

By default a routed Hermes profile (one served by a launch process of another profile) is refused before any subprocess starts. Serving routed profiles is an explicit operator decision, made only in the gateway launch environment, never in a profile's own `.env` or in a request:

- `MISTRAL_ACP_ROUTED_PROFILE_HOMES`: a JSON list of absolute profile home paths that may be served. Unset or empty means no routed profile is served.
- `MISTRAL_ACP_SHARED_VIBE_HOME`: one absolute Vibe home holding the Vibe sign-in that all allowlisted profiles share. It must be a real directory (no symlink), owned by the gateway user, with no group or other permission bits.
- A routed turn must carry a local scope and a secret scope stamped with the same profile home. Hosted scopes, unstamped or foreign secrets, and profiles missing from the allowlist are refused.
- The launch profile keeps its own account exactly as before. Routed profiles never fall back to the launch account implicitly; they use only the explicitly configured shared home.
- Each profile gets its own warm-worker pool key (profile, Vibe home, command, arguments, workspace, model), so profiles sharing one account never share a worker. The launcher passes `--vibe-home` to the shim, which sets `VIBE_HOME` before Vibe is imported.
- A malformed setting logs an error and serves nothing (fail closed). Nothing is copied from any Vibe home or from Hermes secrets.

Setup, done by the operator and not by this plugin:

1. Install the pinned Vibe 2.24.5 (`uv tool install mistral-vibe==2.24.5`) and make sure the launcher resolves it (see Limitations).
2. Sign in to the shared Vibe home once with the operator's own account, using the pinned Vibe. Do not copy `.env`, keychain entries or `config.toml` between homes.
3. Set `MISTRAL_ACP_SHARED_VIBE_HOME` and `MISTRAL_ACP_ROUTED_PROFILE_HOMES` in the gateway launch environment, then restart the gateway through the normal process. The plugin reads both once at load; malformed values log an error and serve nothing.

Rollback: unset `MISTRAL_ACP_ROUTED_PROFILE_HOMES` (or remove the profile from it) and restart the gateway. Routed requests are refused again after the restart. The plugin never writes to the shared home beyond what Vibe itself does.

Limitations:
- The plugin does not verify the account identity or billing of the shared Vibe home.
- `/etc/mistral-vibe` (managed config) and the Vibe installation are shared by all profiles on the host.
- Only the warm, structured path is bound. The one-shot path has no binding and stays unavailable to routed profiles.
- Unit tests cover the decision logic and the shim argument handling; live inference was not exercised for this change.

## Hermes Subscription Proxy (optional)

Requires the native Hermes `hermes_sdk.subscription_proxy` provider extension. On Hermes versions without this SDK contract the provider continues working through the regular ACP path and the proxy capability is unavailable. This is a separate, explicitly enabled, model-only transport; it does not start a Hermes or Vibe agent loop, execute caller tools, copy credentials, or add another OAuth account.

Configure the **canonical provider ID** in the exact local profile selected for the proxy. Use only canonical model IDs actually offered by this Vibe account:

```yaml
providers:
  mistral-acp:
    subscription_proxy:
      enabled: true
      models:
        - mistral-5-flash
```

Start the native Hermes proxy for that provider, using the existing proxy bearer and host configuration:

```sh
hermes proxy start --provider mistral-acp
```

The proxy's `/v1/models` lists only authorized exact model IDs from a fresh native Vibe-authenticated catalog, intersected with the operator's grant. Its cache is separate from the provider's legacy offline picker cache and scoped to the local launch profile, actual Vibe home and native credential-file generation. The generation uses only owner and filesystem identity/timestamps of Vibe 2.24.5's native `.env`, never the credential contents or a token hash. A shared login is supported only via the documented absolute link from the configured private Vibe venv's `home/.env` to the same operator HOME's real `.vibe/.env`, with real owner-private credential directories, owner-owned non-group/world-writable ancestry and an owner-owned single-link regular 0600 target. No arbitrary, relative, chained or repointed symlink is accepted. Rotation invalidates proof and selects a new warm-worker key. At proxy-only startup/refresh, Vibe's native dotenv parser also verifies static eligibility against the already-loaded native key; no value is persisted, returned, logged or hashed. Dynamic interpolation, missing/non-private/FIFO/keyring-only or otherwise unverifiable credentials fail closed. The ordinary provider remains unchanged. A successful authenticated catalog fetch is recent evidence, not proof of subscription billing or guaranteed future access. The proxy host refreshes missing/expired metadata at startup or on authorized discovery/completion, using the pinned launcher in catalog-only mode (one canonical `/models` GET; no inference). Evidence expires after ten minutes; fresh evidence causes no refresh. Concurrent refreshes share one attempt, failed attempts back off for 60 seconds, and a refresh is bounded to 20 seconds. An unavailable or stale catalog fails closed instead of falling back. No background inference, keep-alive or separate credential storage is introduced. Existing Vibe sign-in remains untouched.

The endpoint supports `POST /v1/chat/completions`, both buffered JSON and OpenAI SSE responses. This first proxy slice intentionally buffers a bounded native response until its actual Mistral SDK response model, usage and account generation are verified; SSE is then emitted with stable IDs and `[DONE]`. It is **not live token-by-token streaming**. The underlying single native stream carries only one completion and can be cancelled while pending. Requests are bounded to 8 MiB, raw/result output to 4 MiB, raw vendor events to 32,768; omitted output limit defaults to 8,192 tokens, explicit limit is at most 32,768. Proxy ACP pipe queues and lines are bounded and abort an overflowing lease. Accepted fields are `model`, `messages`, structured function `tools` and `tool_choice`, `stream`, `stream_options.include_usage`, one positive `max_tokens` or `max_completion_tokens` within the stated limit, `n=1`, and a finite numeric `temperature` in `[0, 2]`. As in the ordinary ACP adapter, a valid temperature is intentionally not forwarded: Vibe/Mistral uses its provider-default sampling, so this field does not control generation. Invalid temperatures are rejected. Text, structured tool call/result IDs and inline base64 user images on verified vision models are supported; remote image URLs, images in tool messages, alternate routes, other generation/response-format options, multiple choices and `/v1/responses` are not. Except for this documented temperature compatibility behavior, unsupported requests fail explicitly rather than silently dropping fields or falling back to another model. The exact runtime model name and every raw response model must equal the granted canonical ID and use the standard Mistral endpoint. The pinned SDK 2.6.0 proxy-only guard disables SDK retries and HTTP redirects. Actual usage counters must be explicitly present and consistent; optional cache details are omitted rather than invented. Identity, usage or bound failures produce sanitized errors before any client-visible completion data; no false `[DONE]` marker.

The proxy initially supports only its own **local launch profile**. Ordinary, operator-allowlisted routed ACP profiles still work exactly as before. The proxy cannot accept a caller-selected profile, account, endpoint, launcher, workspace, or fallback. Its warm native workers are separated from ordinary provider workers. Do not expose the port beyond the native Hermes proxy's intended access-control boundary. No billing/free-tier assumption is made; explicitly verify actual route, account eligibility and cost before a live completion test.

Rollback: remove `subscription_proxy.enabled` or the explicit provider grant and stop the native proxy using Hermes's normal operation. Existing ACP provider behavior is unaffected. No changes to the pinned Vibe version or to its saved sign-in are required.

## Development

This provider builds on Hermes's shared `ACPClient`. Run `PYTHONPATH=/path/to/hermes-agent python3 -m unittest discover -p 'test_*.py'` and `hermes plugins validate "$PWD" --install-deps`. Compatibility with Vibe is pinned because the subprocess shim uses its Python runtime internals.

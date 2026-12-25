"""Opt-in native Chat Completions adapter. No agent loop, HTTP credential, or provider fallback."""
import asyncio
import base64
import binascii
import json
import subprocess
import time
from uuid import uuid4


_FIELDS = frozenset({"model", "messages", "tools", "tool_choice", "stream", "stream_options",
                     "max_tokens", "max_completion_tokens", "n"})
_END = object()
CATALOG_REFRESH_TIMEOUT = 20
CATALOG_RETRY_BACKOFF = 60


def _json(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _error(message, code):
    return {"error": {"message": message, "type": "invalid_request_error" if code < 500 else "server_error",
                      "code": "unsupported_request" if code == 400 else "provider_unavailable"}}


def _checked_request(request, models):
    if not isinstance(request, dict) or set(request) - _FIELDS:
        raise ValueError("Unsupported Chat Completions parameter")
    model = request.get("model")
    if not isinstance(model, str) or model not in models:
        raise ValueError("Model is not in the exact authorized catalog")
    if "n" in request and (type(request["n"]) is not int or request["n"] != 1):
        raise ValueError("Only n=1 is supported")
    stream = request.get("stream", False)
    if type(stream) is not bool:
        raise ValueError("stream must be boolean")
    stream_options = request.get("stream_options", {})
    if (not isinstance(stream_options, dict) or set(stream_options) - {"include_usage"}
            or type(stream_options.get("include_usage", False)) is not bool or (stream_options and not stream)):
        raise ValueError("Unsupported stream_options")
    limits = {key: request[key] for key in ("max_tokens", "max_completion_tokens") if key in request}
    if len(limits) > 1 or any(type(value) is not int or value <= 0 for value in limits.values()):
        raise ValueError("Specify one positive token limit")
    messages = request.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    images = False
    for row in messages:
        if not isinstance(row, dict) or set(row) - {"role", "content", "name", "tool_calls", "tool_call_id",
                                                  "reasoning_content", "reasoning"}:
            raise ValueError("Unsupported message field")
        role = row.get("role")
        if role not in ("system", "developer", "user", "assistant", "tool"):
            raise ValueError("Unsupported message role")
        content = row.get("content")
        if isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    raise ValueError("Invalid content part")
                if part.get("type") == "text" and set(part) == {"type", "text"} and isinstance(part["text"], str):
                    continue
                if part.get("type") == "image_url" and set(part) == {"type", "image_url"} and role == "user":
                    image = part["image_url"]
                    if isinstance(image, dict) and set(image) == {"url"} and isinstance(image["url"], str):
                        head, comma, data = image["url"].partition(",")
                        if head.startswith("data:image/") and head.endswith(";base64") and comma and data:
                            try:
                                base64.b64decode(data, validate=True)
                            except (ValueError, binascii.Error):
                                raise ValueError("Invalid inline base64 image") from None
                            images = True
                            continue
                raise ValueError("Only text and inline base64 user images are supported")
        elif not isinstance(content, str) and not (content is None and role == "assistant" and row.get("tool_calls")):
            raise ValueError("Invalid message content")
        for field in ("name", "reasoning_content", "reasoning", "tool_call_id"):
            if field in row and not isinstance(row[field], str):
                raise ValueError("Invalid message metadata")
        if role == "tool" and not row.get("tool_call_id"):
            raise ValueError("Tool result needs a tool_call_id")
        if "tool_calls" in row:
            if role != "assistant" or not isinstance(row["tool_calls"], list):
                raise ValueError("Invalid tool calls")
            for call in row["tool_calls"]:
                if (not isinstance(call, dict) or set(call) != {"id", "type", "function"}
                        or call["type"] != "function" or not isinstance(call["id"], str) or not call["id"]
                        or not isinstance(call["function"], dict) or set(call["function"]) != {"name", "arguments"}
                        or not all(isinstance(call["function"][key], str) for key in ("name", "arguments"))):
                    raise ValueError("Invalid structured tool call")
    if images and models[model].get("vision") is not True:
        raise ValueError("Selected model does not support vision")
    tools = request.get("tools", [])
    if not isinstance(tools, list):
        raise ValueError("tools must be a list")
    names = set()
    for tool in tools:
        if not isinstance(tool, dict) or set(tool) != {"type", "function"} or tool["type"] != "function":
            raise ValueError("Only function tools are supported")
        function = tool["function"]
        if (not isinstance(function, dict) or set(function) - {"name", "description", "parameters"}
                or not isinstance(function.get("name"), str) or not function["name"]
                or function["name"] in names or not isinstance(function.get("description", ""), str)
                or not isinstance(function.get("parameters", {}), dict)):
            raise ValueError("Invalid function tool")
        names.add(function["name"])
    choice = request.get("tool_choice")
    if isinstance(choice, dict):
        if (set(choice) != {"type", "function"} or choice["type"] != "function"
                or not isinstance(choice["function"], dict) or set(choice["function"]) != {"name"}
                or not isinstance(choice["function"]["name"], str) or choice["function"]["name"] not in names):
            raise ValueError("Requested tool was not supplied")
    elif choice not in (None, "auto", "none", "required"):
        raise ValueError("Unsupported tool_choice")
    if choice == "required" and not names:
        raise ValueError("Required tool choice needs tools")
    return dict(model=model, messages=messages, tools=tools, tool_choice=choice,
                stream=stream, _hermes_proxy=True, **limits), stream_options.get("include_usage", False)


def _usage(usage):
    result = {key: getattr(usage, key, None) for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
    if any(type(value) is not int or value < 0 for value in result.values()):
        raise ValueError("Invalid native usage")
    if result["total_tokens"] != result["prompt_tokens"] + result["completion_tokens"]:
        raise ValueError("Invalid native usage")
    cached = getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", None)
    if type(cached) is int and 0 <= cached <= result["prompt_tokens"]:
        result["prompt_tokens_details"] = {"cached_tokens": cached}
    return result


def _message(answer, *, delta=False):
    result = {}
    if not delta:
        result["role"] = "assistant"
        result["content"] = getattr(answer, "content", None)
    elif getattr(answer, "content", None) is not None:
        result["content"] = answer.content
    if getattr(answer, "reasoning_content", None) is not None:
        result["reasoning_content"] = answer.reasoning_content
    if calls := getattr(answer, "tool_calls", None):
        result["tool_calls"] = [dict(id=call.id, type="function", function=dict(name=call.function.name,
                               arguments=call.function.arguments), **({"index": i} if delta else {}))
                               for i, call in enumerate(calls)]
    return result


def make_adapter(base, reply, granted, factory, pool_binding, catalog):
    """The provider factory is bound to the exact local launch scope, never caller parameters."""
    binding = pool_binding()
    if binding is None or binding[1] is not None or not granted:
        return None

    class Adapter(base):
        name = "mistral-acp"
        display_name = "Mistral Vibe (ACP)"

        def __init__(self):
            self._refresh_lock = asyncio.Lock()
            self._next_refresh = 0.0

        def _scope_ok(self):
            return pool_binding() == binding

        def _catalog(self):
            if not self._scope_ok():
                return {}
            client = factory()
            try:
                env = client._process_env()
                if env.get(catalog.PROFILE_ENV) != binding[0]:
                    return {}
                data = catalog.read_proxy_catalog(env) or []
                return {item["id"]: item for item in data}
            finally:
                client.close()

        def _models(self):
            return {key: value for key, value in self._catalog().items() if key in granted}

        async def refresh_catalog(self):
            """One bounded metadata-only Vibe discovery, only when scoped proof is stale/missing.

            Called by the explicit opt-in proxy host, not by normal provider use or cheap readiness.
            No model invocation, credential copy, background loop, or automatic fallback.
            """
            if not self._scope_ok():
                return
            async with self._refresh_lock:
                if not self._scope_ok() or time.monotonic() < self._next_refresh:
                    return
                try:
                    if await asyncio.to_thread(self._catalog):
                        return
                except Exception:
                    return
                self._next_refresh = time.monotonic() + CATALOG_RETRY_BACKOFF
                client, proc = None, None
                try:
                    client = factory()
                    env = client._process_env()
                    if env.get(catalog.PROFILE_ENV) != binding[0] or not self._scope_ok():
                        return
                    # No RPC session or inference: this launcher mode only performs native catalog GET.
                    proc = subprocess.Popen([client._acp_command, *client._acp_args, "--hermes-proxy-catalog"],
                                            cwd=client._acp_cwd, env=env, stdin=subprocess.DEVNULL,
                                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    await asyncio.to_thread(proc.wait, CATALOG_REFRESH_TIMEOUT)
                except (OSError, subprocess.SubprocessError):
                    pass  # fail closed; scope proof remains absent or expired
                finally:
                    if proc is not None and proc.poll() is None:
                        proc.kill()
                        # Reap promptly even if this caller was cancelled; no model worker is involved.
                        try:
                            proc.wait(timeout=2)
                        except subprocess.SubprocessError:
                            pass
                    if client is not None:
                        client.close()

        def is_authenticated(self):
            try:
                return bool(self._catalog())
            except Exception:
                return False

        def allowed_models(self):
            try:
                return frozenset(self._models())
            except Exception:
                return frozenset()

        async def complete(self, request):
            if not self._scope_ok():
                return reply(status=403, body=_json(_error("Local profile scope refused", 403)))
            try:
                models = self._models()
                if not models:
                    return reply(status=503, body=_json(_error("Fresh scoped catalog evidence unavailable", 503)))
                args, include_usage = _checked_request(request, models)
            except ValueError as exc:
                return reply(status=400, body=_json(_error(str(exc), 400)))
            except Exception:
                return reply(status=503, body=_json(_error("Scoped provider unavailable", 503)))
            model = args["model"]
            request_id = "chatcmpl-" + uuid4().hex
            created = int(time.time())
            common = {"id": request_id, "created": created, "model": model}
            client = None
            native = None
            try:
                if not self._scope_ok():
                    raise RuntimeError("Scope changed")
                client = factory()
                # One native streaming lease for either response shape. This permits prompt
                # cancellation even for an HTTP caller that requests a buffered completion.
                native = client.chat.completions.create(**{**args, "stream": True})
            except Exception:
                if client is not None:
                    client.close()
                return reply(status=502, body=_json(_error("Native completion failed", 502)))

            closed = False

            async def close():
                nonlocal closed
                if not closed:
                    closed = True
                    # Close aborts only this leased native stream; never kill sibling pool workers.
                    try:
                        native.close()
                    finally:
                        client.close()

            async def chunks():
                while True:
                    if not self._scope_ok():
                        raise RuntimeError("Scope changed")
                    item = await asyncio.to_thread(next, native, _END)
                    if item is _END:
                        break
                    if not self._scope_ok():
                        raise RuntimeError("Scope changed")
                    if item.model != model:
                        raise RuntimeError("Native model mismatch")
                    yield item

            if not args["stream"]:
                content, reason, calls, finish, usage = [], [], None, None, None
                try:
                    async for item in chunks():
                        for choice in item.choices:
                            delta = _message(choice.delta, delta=True)
                            if delta.get("content") is not None:
                                content.append(delta["content"])
                            if delta.get("reasoning_content") is not None:
                                reason.append(delta["reasoning_content"])
                            if delta.get("tool_calls"):
                                calls = [{k: v for k, v in call.items() if k != "index"} for call in delta["tool_calls"]]
                            if choice.finish_reason:
                                finish = choice.finish_reason
                        if item.usage is not None:
                            usage = _usage(item.usage)
                    if finish is None or usage is None:
                        raise RuntimeError("Incomplete native completion")
                    message = {"role": "assistant", "content": "".join(content) if content else None}
                    if reason:
                        message["reasoning_content"] = "".join(reason)
                    if calls:
                        message["tool_calls"] = calls
                    return reply(status=200, body=_json({**common, "object": "chat.completion", "usage": usage,
                                 "choices": [{"index": 0, "message": message, "finish_reason": finish}]}))
                except Exception:
                    return reply(status=502, body=_json(_error("Native completion failed", 502)))
                finally:
                    await close()

            async def stream():
                finished = accounted = False
                sent_role = False
                try:
                    async for item in chunks():
                        choices = []
                        for choice in item.choices:
                            delta = _message(choice.delta, delta=True)
                            if not sent_role:
                                delta["role"] = "assistant"
                                sent_role = True
                            choices.append({"index": 0, "delta": delta, "finish_reason": choice.finish_reason})
                            finished = finished or choice.finish_reason is not None
                        if item.usage is not None:
                            usage = _usage(item.usage)
                            accounted = True
                            if not include_usage:
                                continue
                        else:
                            usage = None
                        data = {**common, "object": "chat.completion.chunk", "choices": choices}
                        if include_usage:
                            data["usage"] = usage
                        yield b"data: " + _json(data) + b"\n\n"
                    if not finished or not accounted:
                        raise RuntimeError("Incomplete native completion")
                    yield b"data: [DONE]\n\n"
                except Exception:
                    yield b"data: " + _json(_error("Native completion failed", 502)) + b"\n\n"
                finally:
                    await close()

            return reply(status=200, stream=stream(), close=close)

    return Adapter()

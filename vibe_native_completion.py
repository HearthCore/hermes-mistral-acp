"""Opt-in structured completion on the already-authenticated Vibe ACP session."""
import asyncio
from contextlib import aclosing, contextmanager, nullcontext
import os
from pathlib import Path
from importlib.metadata import version
import runpy
import json
from time import perf_counter
from uuid import uuid4
from weakref import WeakValueDictionary

METHOD = "hermes/v1/complete"
PROXY_MAX_RAW_BYTES = 4 * 1024 * 1024
PROXY_MAX_EVENTS = 32768


class VerifiedProviderStream:
    """Pinned Mistral SDK stream, verified before Vibe discards raw model/usage metadata."""

    def __init__(self, source, expected, proof):
        self.source, self.expected, self.proof = source, expected, proof
        self.response = source.response
        self.iterator = None

    async def __aenter__(self):
        entered = await self.source.__aenter__()
        self.iterator = (entered if entered is not None else self.source).__aiter__()
        return self

    async def __aexit__(self, *exc):
        return await self.source.__aexit__(*exc)

    def __aiter__(self):
        return self

    async def __anext__(self):
        event = await anext(self.iterator)
        data = event.data
        if data.model != self.expected:
            raise RuntimeError("Native Mistral response model does not match the grant")
        self.proof["events"] += 1
        self.proof["bytes"] += len(data.model_dump_json().encode("utf-8"))
        if self.proof["events"] > PROXY_MAX_EVENTS or self.proof["bytes"] > PROXY_MAX_RAW_BYTES:
            raise RuntimeError("Native Mistral response exceeded the proxy output budget")
        usage = data.usage
        if usage is not None:
            fields = usage.model_fields_set
            names = ("prompt_tokens", "completion_tokens", "total_tokens")
            if not set(names) <= fields:
                raise RuntimeError("Native Mistral usage evidence is incomplete")
            measured = {name: getattr(usage, name) for name in names}
            if (any(type(value) is not int or value < 0 for value in measured.values())
                    or measured["total_tokens"] != measured["prompt_tokens"] + measured["completion_tokens"]):
                raise RuntimeError("Native Mistral usage evidence is invalid")
            details = getattr(usage, "prompt_tokens_details", None)
            cached = details.get("cached_tokens") if isinstance(details, dict) else getattr(details, "cached_tokens", None)
            if type(cached) is int and 0 <= cached <= measured["prompt_tokens"]:
                measured["cached_tokens"] = cached
            previous = self.proof.get("usage")
            if previous and any(measured[name] < previous[name] for name in names):
                raise RuntimeError("Native Mistral usage evidence is contradictory")
            self.proof["usage"] = measured
        return event


@contextmanager
def verified_provider_client(backend, expected, proof):
    """Proxy-only pinned backend guard: no redirects/retries, actual model evidence at SDK seam."""
    original = backend._get_client
    native = original()
    http = backend._http_client
    if http is None:
        raise RuntimeError("Cannot verify native Mistral HTTP transport")
    previous_redirects = http.follow_redirects
    http.follow_redirects = False

    class Chat:
        async def stream_async(self, **kwargs):
            if kwargs.get("model") != expected:
                raise RuntimeError("Native Mistral request model does not match the grant")
            # In mistralai 2.6.0 None overrides the configured SDK retry policy.
            source = await native.chat.stream_async(**{**kwargs, "retries": None})
            return VerifiedProviderStream(source, expected, proof)

    class Client:
        chat = Chat()

    backend._get_client = lambda: Client()
    try:
        yield
    finally:
        backend._get_client = original
        http.follow_redirects = previous_redirects



def file_result_for_model(raw):
    """Re-encode the read_file display gutter as range metadata, not file text."""
    if not isinstance(raw, str):
        return raw
    try:
        result = json.loads(raw)
    except ValueError:
        return raw
    if (not isinstance(result, dict) or result.get("error") or result.get("success") is False
            or type(result.get("total_lines")) is not int or not isinstance(result.get("content"), str)
            or "first_content_line" in result):
        return raw
    parsed = [line.partition("|") for line in result["content"].split("\n")]
    prefix = parsed[0][0]
    if not prefix.isascii() or not prefix.isdecimal() or len(prefix) > 12:
        return raw
    start = int(prefix)
    if start < 1 or any(number != str(i) or not sep for i, (number, sep, _) in enumerate(parsed, start)):
        return raw
    # This is only the provider's projection. Hermes retains the original
    # numbered result, pagination, truncation markers and all other fields.
    result["content"] = "\n".join(text for _, _, text in parsed)
    result["first_content_line"] = start
    return json.dumps(result, ensure_ascii=False)


def prepare_messages(rows, message_type):
    messages = []
    tool_names = {}
    for row in rows:
        role = row["role"]
        content = row.get("content")
        if role == "assistant":
            for call in row.get("tool_calls") or ():
                if isinstance(call, dict) and isinstance(call.get("id"), str):
                    tool_names[call["id"]] = (call.get("function") or {}).get("name")
        elif role == "tool" and tool_names.get(row.get("tool_call_id")) == "read_file":
            content = file_result_for_model(content)
        images = []
        if isinstance(content, list):
            texts = []
            for part in content:
                kind = part.get("type") if isinstance(part, dict) else None
                if kind == "text":
                    texts.append(part["text"])
                    continue
                url = (part.get("image_url") or {}).get("url", "") if kind == "image_url" else ""
                head, _, data = url.partition(",")
                if not (head.startswith("data:image/") and head.endswith(";base64") and data):
                    raise ValueError("Hermes native Vibe mode supports text and inline base64 images only")
                # Vibe's Mistral mapper sends images on user messages only and drops them
                # elsewhere, so refuse instead of losing the picture silently.
                if role != "user":
                    raise ValueError(f"Hermes native Vibe mode supports images in user messages only, not {role}")
                images.append(dict(source=dict(kind="inline", data=data), alias=f"image{len(images) + 1}",
                                   mime_type=head[len("data:"):-len(";base64")]))
            content = "\n".join(texts)
        if content is not None and not isinstance(content, str):
            raise ValueError("Invalid message content")
        messages.append(message_type(
            role="system" if role == "developer" else role,
            content=content,
            **({"images": images} if images else {}),
            name=row.get("name"),
            tool_call_id=row.get("tool_call_id"),
            tool_calls=row.get("tool_calls"),
            reasoning_content=row.get("reasoning_content") or row.get("reasoning"),
        ))
    return messages


def prepare_tools(rows, tool_type):
    tools = []
    for row in rows:
        function = row.get("function") or {}
        if function.get("name") == "read_file":
            description = (function.get("description") or "") + (
                " When first_content_line is present, the content field has no display gutter;"
                " use first_content_line as its starting line number. Otherwise, the LINE_NUM|"
                " prefix is metadata, not part of the file; omit it when returning the contents."
            )
            row = {**row, "function": {**function, "description": description}}
        tools.append(tool_type.model_validate(row))
    return tools


def install(agent_class):
    from acp import RequestError
    from acp.schema import AgentMessageChunk, AgentThoughtChunk, TextContentBlock
    from vibe.acp.exceptions import InvalidRequestError
    from vibe.app_server._legacy_session_runtime import LegacySessionRuntimeController
    from vibe.core.config import DEFAULT_MISTRAL_API_ENV_KEY
    from vibe.core.tools.mcp.registry import MCPRegistry
    from vibe.core.types import AvailableTool, LLMMessage

    loops = WeakValueDictionary()
    original_open = LegacySessionRuntimeController._open_runtime
    original_extension = getattr(agent_class, "ext_method", None)

    async def open_runtime(self, *args, **kwargs):
        opened = await original_open(self, *args, **kwargs)
        loop = opened.agent_loop
        loops[loop.session_id] = loop
        return opened

    async def extension(self, method, params):
        if method != METHOD:
            if original_extension is None:
                raise RequestError.method_not_found(f"_{method}")
            return await original_extension(self, method, params)
        session = self._get_session(params.get("sessionId"))
        loop = loops.get(session.id)
        if loop is None:
            raise InvalidRequestError("Hermes native completion requires Vibe's Python session runtime")
        model = loop.config.get_active_model()
        if params.get("model") not in (None, model.alias):
            raise InvalidRequestError("Vibe runtime did not activate the requested model")
        provider = loop.config.get_provider_for_model(model)
        if provider.name != "mistral" or provider.api_key_env_var != DEFAULT_MISTRAL_API_ENV_KEY:
            raise InvalidRequestError("Hermes native completion requires Vibe's standard Mistral sign-in")
        proxy_mode = os.environ.get("MISTRAL_ACP_PROXY_MODE") == "1"
        if proxy_mode != (params.get("proxyStrict") is True):
            raise InvalidRequestError("Proxy completion must use its dedicated native transport")
        proof = {"events": 0, "bytes": 0}
        if proxy_mode:
            from vibe.core.config import vibe_schema
            from vibe.core.llm.backend.mistral import MistralBackend, get_server_url_from_api_base
            canonical = vibe_schema.DEFAULT_PROVIDERS[0]
            catalog = runpy.run_path(str(Path(__file__).with_name("vibe_model_catalog.py")))
            models = catalog["read_proxy_catalog"](os.environ) or []
            generation = catalog["account_generation"](os.environ)
            if (version("mistralai") != "2.6.0" or generation is None
                    or generation != os.environ.get("MISTRAL_ACP_PROXY_GENERATION")
                    or generation != params.get("proxyGeneration")
                    or params.get("model") != model.name or model.alias != model.name
                    or provider.api_base.rstrip("/") != canonical.api_base.rstrip("/")
                    or model.name not in {item["id"] for item in models}
                    or not isinstance(loop.backend, MistralBackend)
                    or loop.backend._server_url.rstrip("/") != get_server_url_from_api_base(canonical.api_base).rstrip("/")
                    or not os.environ.get(provider.api_key_env_var)
                    or loop.backend._api_key != os.environ.get(provider.api_key_env_var)
                    or params.get("stream") is not True):
                raise InvalidRequestError("Proxy model/account catalog does not match the native runtime")
        try:
            messages = prepare_messages(params["messages"], LLMMessage)
            tools = prepare_tools(params.get("tools") or [], AvailableTool)
            choice = params.get("toolChoice")
            if isinstance(choice, dict):
                name = choice["function"]["name"]
                choice = next((tool for tool in tools if tool.function.name == name), None)
                if choice is None:
                    raise ValueError("Requested tool was not supplied")
            elif choice not in (None, "none", "auto", "required", "any"):
                raise ValueError("Unsupported tool choice")
            if choice == "required":
                choice = "any"
        except (KeyError, TypeError, ValueError) as exc:
            raise InvalidRequestError(str(exc)) from exc
        # Use the authenticated runtime's backend and ordinary request builders.
        # Do not append to its conversation or dispatch through its agent loop.
        metadata = loop._build_backend_metadata("main_call").model_dump(exclude_none=True)
        metadata["message_id"] = str(uuid4())
        request = dict(model=model, messages=messages, tools=tools or None, tool_choice=choice,
                       temperature=params.get("temperature", model.temperature),
                       max_tokens=params.get("maxTokens"), extra_headers=loop._get_extra_headers(provider),
                       metadata=metadata)
        started = perf_counter()
        idle_seconds = 35.0  # Bound silent vendor retries; streamed progress has a fresh window.
        try:
            if params.get("stream"):
                result = None
                message_id = str(uuid4())
                guard = verified_provider_client(loop.backend, model.name, proof) if proxy_mode else nullcontext()
                heartbeat = 0.0
                with guard:
                    async with aclosing(loop.backend.complete_streaming(**request)) as chunks:
                        async with asyncio.timeout(idle_seconds) as watchdog:
                            async for part in chunks:
                                message = part.message
                                if message.content or message.reasoning_content or message.tool_calls:
                                    watchdog.reschedule(asyncio.get_running_loop().time() + idle_seconds)
                                if proxy_mode:
                                    # No model-bearing output crosses ACP before all raw SDK
                                    # identity and usage checks complete; only fixed progress.
                                    now = perf_counter()
                                    if now - heartbeat >= 5:
                                        heartbeat = now
                                        await self.client.session_update(session_id=session.id, update=AgentThoughtChunk(
                                            session_update="agent_thought_chunk", message_id=message_id,
                                            content=TextContentBlock(type="text", text="inference in progress"),
                                        ))
                                elif text := message.content:
                                    await self.client.session_update(session_id=session.id, update=AgentMessageChunk(
                                        session_update="agent_message_chunk", message_id=message_id,
                                        content=TextContentBlock(type="text", text=text),
                                    ))
                                elif message.reasoning_content or message.tool_calls:
                                    # Forward the model's own reasoning so the client can show
                                    # progress; fall back to a keepalive when only a tool call
                                    # arrived (that still resets the stall watchdog).
                                    await self.client.session_update(session_id=session.id, update=AgentThoughtChunk(
                                        session_update="agent_thought_chunk", message_id=message_id,
                                        content=TextContentBlock(type="text",
                                                                 text=message.reasoning_content or "inference in progress"),
                                    ))
                                result = part if result is None else result + part
            else:
                async with asyncio.timeout(idle_seconds):
                    result = await loop.backend.complete(**request)
        except TimeoutError as exc:
            raise InvalidRequestError("Mistral Vibe sent no completion progress for 35 seconds") from exc
        if result is None or result.usage is None:
            raise InvalidRequestError("Vibe backend returned no accounted completion")
        if proxy_mode:
            if (not proof.get("usage") or proof["usage"]["completion_tokens"] > params["maxTokens"]
                    or catalog["account_generation"](os.environ) != generation):
                raise InvalidRequestError("Proxy completion lacks verified current account/usage evidence")
        loop._update_stats(usage=result.usage, time_seconds=perf_counter() - started)
        reply = result.message.model_dump(include={"content", "reasoning_content", "tool_calls"}, exclude_none=True)
        return dict(message=reply, model=model.alias, usage=proof["usage"] if proxy_mode else result.usage.model_dump(),
                    finishReason=result.stop.reason if result.stop else None)

    async def reject_prompt(self, *args, **kwargs):
        raise InvalidRequestError("The Vibe agent loop is disabled: Hermes owns the tool loop")

    async def no_vibe_mcp_tools(self, *args, **kwargs):
        # Discovery can start a configured stdio server even without a tool call.
        # All MCP processes and tools for this chat belong to Hermes instead.
        return {}

    LegacySessionRuntimeController._open_runtime = open_runtime
    MCPRegistry.get_tools_async = no_vibe_mcp_tools
    agent_class.ext_method = extension
    agent_class.prompt = reject_prompt

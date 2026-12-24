import asyncio
from contextlib import contextmanager
import json
from contextvars import ContextVar
from typing import Any
from types import SimpleNamespace as NS
import unittest

import live_stream
from pathlib import Path
from tempfile import TemporaryDirectory
from native_provider import ImageInputUnsupported, client_class, METHOD, repair_launcher, response_from_wire
from vibe_native_completion import prepare_messages, prepare_tools

MESSAGES = [dict(role="system", content="Hermes system"), dict(role="user", content="Please read it.")]
TOOL: dict[str, Any] = dict(type="function", function=dict(name="read_file", description="Read a file", parameters={}))
RESULT: dict[str, Any] = dict(model="fixture", message=dict(tool_calls=[dict(
    id="tool-call", function=dict(name="read_file", arguments='{"path":"fixture"}'),
)]), usage=dict(prompt_tokens=12, completion_tokens=4, cached_tokens=3))


class PoolScopeTest(unittest.TestCase):
    def setUp(self):
        from agent.secret_scope import reset_multiplex_context, set_multiplex_context
        from hermes_constants import get_routing_process_hermes_home
        from hermes_scope import BoundSecrets, LOCAL_OWNER, LOCAL_TENANT, Scope, push_state
        self.addCleanup(reset_multiplex_context, set_multiplex_context(True))
        self.launch = str(get_routing_process_hermes_home())
        self.foreign = str(Path(self.launch) / 'profiles' / 'foreign')
        self.local = Scope(LOCAL_TENANT, self.launch, LOCAL_OWNER)
        self.hosted = Scope('test-tenant', self.launch, LOCAL_OWNER, owner=LOCAL_OWNER, can_administer=True)
        self.secrets = BoundSecrets({}, None)
        self.foreign_secrets = BoundSecrets({}, self.foreign)
        self.push_state = push_state

    def test_explicit_unstamped_launch_scope_can_reuse_workers(self):
        from hermes_constants import hermes_home_key
        from native_provider import _pool_home
        with self.push_state(scope=self.local, home=self.launch, secrets=self.secrets):
            self.assertEqual(_pool_home(), hermes_home_key(self.launch))

    def test_absent_foreign_conflicting_and_hosted_scopes_cannot_reuse(self):
        from native_provider import _pool_home
        for scope, home, secrets in (
            (None, self.launch, None),
            (None, self.launch, self.secrets),
            (self.local, self.launch, None),
            (self.local, self.foreign, self.secrets),
            (self.local, self.launch, self.foreign_secrets),
            (self.hosted, self.launch, self.secrets),
        ):
            with self.subTest(scope=scope, home=home, secrets=secrets):
                with self.push_state(scope=scope, home=home, secrets=secrets):
                    self.assertIsNone(_pool_home())


class NativeProviderTest(unittest.TestCase):
    def test_structured_request_does_not_run_vibe_tools_or_prompt(self):
        calls = []

        class ACPBase:
            @contextmanager
            def _session(self, seconds, *, allow_file_requests):
                if allow_file_requests:
                    raise AssertionError("Native mode must deny ACP filesystem requests")
                def send(method, params, **options):
                    calls.append((method, params))
                    return RESULT
                yield {"sessionId": "session"}, send

            def _select_requested_model(self, session, request, requested):
                self.selected = requested

        cls = client_class(ACPBase, ContextVar("test", default=None), live_stream)
        c = cls()
        response = c._create_chat_completion(model="fixture", messages=MESSAGES, tools=[TOOL])
        self.assertEqual(c.selected, "fixture")
        method, payload = calls[0]
        self.assertEqual(method, METHOD)
        self.assertEqual(payload["messages"], MESSAGES)
        self.assertEqual(payload["tools"], [TOOL])
        self.assertIsInstance(response, NS)
        assert isinstance(response, NS)
        self.assertEqual(response.choices[0].message.tool_calls[0].function.name, "read_file")

    def test_inline_images_reach_vibe_on_user_messages_only(self):
        def message(**kwargs):
            return kwargs

        parts = [dict(type="text", text="What is this?"),
                 dict(type="image_url", image_url=dict(url="data:image/jpeg;base64,AAAA"))]
        sent = prepare_messages([dict(role="user", content=parts)], message)[0]
        self.assertEqual(sent["content"], "What is this?")
        self.assertEqual(sent["images"], [dict(source=dict(kind="inline", data="AAAA"), alias="image1",
                                               mime_type="image/jpeg")])
        self.assertNotIn("images", prepare_messages(MESSAGES, message)[1])
        for role in ("tool", "assistant", "system"):
            with self.assertRaisesRegex(ValueError, "user messages only"):
                prepare_messages([dict(role=role, content=parts)], message)
        remote = [dict(type="image_url", image_url=dict(url="https://example.invalid/a.png"))]
        with self.assertRaisesRegex(ValueError, "inline base64"):
            prepare_messages([dict(role="user", content=remote)], message)

    def test_model_without_vision_refuses_images_before_vibe(self):
        sessions = []

        class ACPBase:
            @contextmanager
            def _session(self, seconds, *, allow_file_requests):
                sessions.append(1)
                yield {"sessionId": "session"}, lambda method, params, **options: dict(RESULT, model=params["model"])

            def _select_requested_model(self, session, request, requested):
                pass

        seen = dict(blind=False, sighted=True)
        c = client_class(ACPBase, ContextVar("test", default=None), live_stream, vision_support=seen.get)()
        image = [dict(role="user", content=[dict(type="image_url", image_url=dict(url="data:image/png;base64,AA"))])]
        for stream in (False, True):
            with self.assertRaisesRegex(ImageInputUnsupported, "does not support image input") as caught:
                c._create_chat_completion(model="blind", messages=image, stream=stream)
            self.assertEqual(caught.exception.status_code, 400)
        self.assertEqual(sessions, [])
        for model, messages in (("blind", MESSAGES), ("sighted", image), ("unlisted", image)):
            c._create_chat_completion(model=model, messages=messages)
        self.assertEqual(len(sessions), 3)

    def test_unsupported_image_wording_is_what_hermes_reacts_to(self):
        from agent.auxiliary_error_policy import Failure, classify_attempt, fallback_label
        from agent.message_sanitization import _looks_like_image_content_rejection

        error = ImageInputUnsupported("blind")
        self.assertTrue(_looks_like_image_content_rejection(str(error)))
        verdict = classify_attempt(error, "mistral-acp", model="blind")
        self.assertEqual(fallback_label(Failure(error, verdict)), "model incompatible with route")

    def test_async_auxiliary_calls_can_be_awaited(self):
        calls = []

        def create(**kwargs):
            calls.append(kwargs)
            return "response"

        sync = NS(api_key="k", base_url="process://x", chat=NS(completions=NS(create=create)))
        cls = client_class(object, ContextVar("test", default=None), live_stream)
        client = cls.HERMES_ASYNC_CLIENT(sync)
        result = asyncio.run(client.chat.completions.create(model="m", stream=True, stream_options={}))
        self.assertEqual(result, "response")
        self.assertEqual(calls, [dict(model="m")])

    def test_temperature_never_reaches_vibe(self):
        payloads = []

        class ACPBase:
            @contextmanager
            def _session(self, seconds, *, allow_file_requests):
                def send(method, params, **options):
                    payloads.append(params)
                    return RESULT
                yield {"sessionId": "session"}, send

            def _select_requested_model(self, session, request, requested):
                pass

        c = client_class(ACPBase, ContextVar("test", default=None), live_stream)()
        for temperature in (0.2, 1.0, 0, None):
            c._create_chat_completion(model="fixture", messages=MESSAGES, temperature=temperature,
                                      max_tokens=7)
        self.assertEqual(len(payloads), 4)
        for payload in payloads:
            self.assertNotIn("temperature", payload)
            self.assertEqual(payload["maxTokens"], 7)

    def test_preserves_call_ids_and_usage(self):
        response = response_from_wire(RESULT, stream=True)
        assert isinstance(response, list)
        final, usage = response
        self.assertEqual(final.choices[0].finish_reason, "tool_calls")
        self.assertEqual(final.choices[0].delta.tool_calls[0].id, "tool-call")
        self.assertEqual(usage.usage.prompt_tokens_details.cached_tokens, 3)
        self.assertEqual(usage.usage.total_tokens, 16)

    def test_tool_only_completion_has_no_text_and_keeps_tool_finish(self):
        response = response_from_wire(RESULT, stream=False)
        assert isinstance(response, NS)
        choice = response.choices[0]
        self.assertIsNone(choice.message.content)
        self.assertEqual(choice.finish_reason, "tool_calls")

    def test_does_not_flatten_tool_results_or_replace_system_message(self):
        assistant = dict(role="assistant", tool_calls=RESULT["message"]["tool_calls"])
        tool = dict(role="tool", tool_call_id="tool-call", content="test result")
        out = prepare_messages(MESSAGES + [assistant, tool], NS)
        self.assertEqual([m.role for m in out], ["system", "user", "assistant", "tool"])
        self.assertEqual(out[0].content, "Hermes system")
        self.assertEqual(out[-2].tool_calls, assistant["tool_calls"])
        self.assertEqual(out[-1].tool_call_id, "tool-call")

    def test_expired_snapshot_does_not_break_client_creation(self):
        with TemporaryDirectory() as root:
            snapshot = Path(root) / 'runtime/provider-plugins/owned-old/_hermes_user_provider_test/mistral-acp/vibe-acp-local'
            self.assertEqual(repair_launcher(str(snapshot), '/fresh/vibe-acp-local'), '/fresh/vibe-acp-local')
            self.assertEqual(repair_launcher('/custom/vibe-acp-local', '/fresh/vibe-acp-local'), '/custom/vibe-acp-local')
            snapshot.parent.mkdir(parents=True)
            snapshot.touch()
            self.assertEqual(repair_launcher(str(snapshot), '/fresh/vibe-acp-local'), str(snapshot))

    def test_file_tool_explains_display_prefix_without_mutating_schema(self):
        class Tool:
            model_validate = staticmethod(dict)

        result = prepare_tools([TOOL], Tool)[0]
        self.assertIn('not part of the file', result['function']['description'])
        self.assertEqual(result['function']['parameters'], TOOL['function']['parameters'])
        self.assertEqual(TOOL['function']['description'], 'Read a file')

    def test_file_gutter_moves_to_metadata_without_changing_literal_file_text(self):
        numbered = json.dumps(dict(content='3|1|literal\n4|\n5|alpha', total_lines=10, next_offset=6))
        call = dict(role='assistant', tool_calls=RESULT['message']['tool_calls'])
        result = dict(role='tool', tool_call_id='tool-call', content=numbered)
        error_payload = json.dumps({'error': 'not found', 'content': '1|not a file', 'total_lines': 1})
        error = dict(role='tool', tool_call_id='tool-call', content=error_payload)
        other = dict(role='tool', tool_call_id='other', content=numbered)
        projected = prepare_messages([call, result, error, other], NS)
        page = json.loads(projected[1].content)
        self.assertEqual(page, dict(content='1|literal\n\nalpha', total_lines=10, next_offset=6, first_content_line=3))
        self.assertEqual(result['content'], numbered)
        self.assertEqual(projected[2].content, error_payload)
        self.assertEqual(projected[3].content, numbered)

    def test_unsupported_multimodal_content_does_not_silently_disappear(self):
        with self.assertRaisesRegex(ValueError, "text and inline base64 images only"):
            prepare_messages([dict(role="user", content=[dict(type="image_url")])], NS)


class StableCommandKeyTest(unittest.TestCase):
    """The warm pool must key on a path that survives Hermes's per-process staging."""

    def test_staging_paths_collapse_to_one_key(self):
        from native_provider import stable_command_key
        a = ('/Users/x/.hermes/runtime/provider-plugins/owned-z8moyig9/'
             '_hermes_user_provider_0c54ae421f_mistral_acp_4697a96db061/mistral-acp/vibe-acp-local')
        b = ('/Users/x/.hermes/runtime/provider-plugins/owned-pb2vj75w/'
             '_hermes_user_provider_0c54ae421f_mistral_acp_4697a96db061/mistral-acp/vibe-acp-local')
        self.assertEqual(stable_command_key(a), stable_command_key(b))

    def test_custom_launcher_keeps_its_path(self):
        from native_provider import stable_command_key
        custom = '/opt/mine/vibe-acp-local'
        self.assertEqual(stable_command_key(custom), custom)

    def test_empty_is_passthrough(self):
        from native_provider import stable_command_key
        self.assertIsNone(stable_command_key(None))

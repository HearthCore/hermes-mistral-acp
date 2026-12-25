"""Synthetic plugin registration + its actual native completion facade, no vendor network or model calls."""
import asyncio
from contextlib import contextmanager
from dataclasses import dataclass
import importlib.util
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import tempfile
from threading import Event
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

import vibe_model_catalog as catalog
from vibe_native_completion import VerifiedProviderStream, verified_provider_client
import warm_session
from queue import Queue
from threading import Lock


@dataclass
class ProxyReply:
    status: int
    body: bytes | None = None
    stream: object = None
    close: object = None


class SubscriptionProxyAdapter:
    pass


# Exercise the real SDK types whenever the coordinated core extension is available.
try:
    from hermes_sdk.subscription_proxy import ProxyReply, SubscriptionProxyAdapter
except ImportError:
    pass


class Profile:
    def __init__(self, **kwargs):
        vars(self).update(kwargs)


class ACPClient:
    def __init__(self, **_):
        self._process_env = lambda: dict(self.environment)
        self._acp_command = "fixture-launcher"
        self._acp_args = ["--hermes-native"]
        self._acp_cwd = "/fixture"
        self.chat = NS(completions=NS(create=self._create_chat_completion))

    def close(self):
        pass

    @staticmethod
    def model_entry_disabled(item):
        return False


MESSAGES = [{"role": "user", "content": "call a tool"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "prior", "type": "function",
              "function": {"name": "inspect", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "prior", "content": "observed"}]
TOOLS = [{"type": "function", "function": {"name": "inspect", "parameters": {"type": "object"}}}]
MODELS = [{"id": "exact", "vision": True}, {"id": "not-granted", "vision": False}]


def account_file(env):
    vibe = Path(env.get("VIBE_HOME") or Path(env["HOME"]) / ".vibe")
    vibe.mkdir(parents=True, exist_ok=True)
    path = vibe / ".env"
    path.write_text("synthetic credential fixture; never a real credential")
    path.chmod(0o600)
    return path


def write_proof(env, models=MODELS):
    return catalog._write_proxy_catalog(env, models, generation=catalog.account_generation(env))


def load_plugin(*, sdk=True):
    modules, registered = {}, []
    for name in ("agent", "agent.acp_client", "providers", "providers.base", "hermes_sdk"):
        modules[name] = ModuleType(name)
    modules["agent.acp_client"].ACPClient = ACPClient
    modules["providers"].register_provider = registered.append
    modules["providers.base"].ProviderProfile = Profile
    if sdk:
        mod = ModuleType("hermes_sdk.subscription_proxy")
        mod.ProxyReply, mod.SubscriptionProxyAdapter = ProxyReply, SubscriptionProxyAdapter
        modules[mod.__name__] = mod
    else:
        modules["hermes_sdk.subscription_proxy"] = None
    spec = importlib.util.spec_from_file_location("fixture_mistral_proxy", Path(__file__).with_name("__init__.py"))
    plugin = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(plugin)
    return plugin, registered[0], modules


class ProxyTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name).resolve()
        self.profile_home = str(root / "profile")
        self.binding = (self.profile_home, None)
        ACPClient.environment = {"HOME": str(root), "XDG_CACHE_HOME": str(root / "cache")}
        self.env = {**ACPClient.environment, catalog.PROFILE_ENV: self.profile_home}
        self.account = account_file(self.env)
        write_proof(self.env)
        self.plugin, self.profile, self.modules = load_plugin()
        self.calls, self.aborts = [], []
        self.wire_model = "exact"
        self.stall = False
        self.arrived = Event()
        self.released = Event()
        self.patch = patch.object(self.plugin._native, "_pool_binding", side_effect=lambda: self.binding)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        warm = sys.modules.get("fixture_mistral_proxy.warm_session")
        # The plugin loads sibling modules dynamically; obtain the actual pool object from
        # the provider factory's client closure (not a replacement completion implementation).
        if warm is None:
            warm = next(cell.cell_contents for cell in self.plugin._client._create_chat_completion.__closure__
                        if getattr(cell.cell_contents, "__name__", "").endswith(".warm_session"))

        @contextmanager
        def lease(key, create, deadline, sink):
            test = self
            if sink:
                def abort():
                    self.aborts.append("abort")
                    self.released.set()
                sink.attach(abort)
            class Worker:
                session = {"sessionId": "native-session", "configOptions": [{"id": "model", "currentValue": "exact",
                            "options": [{"value": "exact"}]}]}

                def request(self, method, params, **kwargs):
                    test.calls.append((key, method, params))
                    text_sink = kwargs.get("text_parts")
                    if text_sink is not None:
                        text_sink.append("Hello ")
                    if test.stall:
                        test.arrived.set()
                        test.released.wait(3)
                    return {"model": test.wire_model, "message": {"content": "Hello world", "tool_calls": [{"id": "call-2",
                             "function": {"name": "inspect", "arguments": "{}"}}]},
                             "usage": {"prompt_tokens": 9, "completion_tokens": 4, "cached_tokens": 3}}
            try:
                yield Worker()
            finally:
                if sink:
                    sink.detach()
        p = patch.object(warm.POOL, "lease", lease)
        p.start()
        self.addCleanup(p.stop)
        with patch.dict(sys.modules, self.modules):
            self.adapter = self.profile.subscription_proxy_adapter(models=frozenset({"exact", "missing"}))

    def request(self, **kw):
        return {"model": "exact", "messages": MESSAGES, "tools": TOOLS, **kw}

    async def test_native_entrypoint_and_buffered_tool_completion(self):
        self.assertTrue(self.adapter.is_authenticated())
        self.assertEqual(self.adapter.allowed_models(), frozenset({"exact"}))
        self.assertEqual(self.calls, [])
        reply = await self.adapter.complete(self.request())
        self.assertEqual(reply.status, 200)
        body = json.loads(reply.body)
        self.assertEqual(body["model"], "exact")
        self.assertEqual(body["choices"][0]["message"]["content"], "Hello world")
        self.assertEqual(body["choices"][0]["message"]["tool_calls"][0]["id"], "call-2")
        self.assertEqual(body["usage"]["prompt_tokens_details"]["cached_tokens"], 3)
        key, method, payload = self.calls[0]
        self.assertIn("--hermes-proxy-mode", key[3])
        self.assertEqual(method, "_hermes/v1/complete")
        self.assertEqual(payload["messages"], MESSAGES)
        self.assertEqual(payload["tools"], TOOLS)
        self.assertTrue(payload["proxyStrict"])
        self.assertEqual(payload["proxyGeneration"], catalog.account_generation(self.env))
        self.assertEqual(payload["maxTokens"], 8192)
        self.assertEqual(len(self.calls), 1)

    async def test_stream_usage_done_and_stable_id(self):
        reply = await self.adapter.complete(self.request(stream=True, stream_options={"include_usage": True}))
        chunks = [item async for item in reply.stream]
        self.assertEqual(chunks[-1], b"data: [DONE]\n\n")
        data = [json.loads(item[6:]) for item in chunks[:-1]]
        self.assertEqual(len({item["id"] for item in data}), 1)
        self.assertEqual(data[0]["choices"][0]["delta"]["role"], "assistant")
        self.assertEqual(data[-1]["choices"], [])
        self.assertEqual(data[-1]["usage"]["total_tokens"], 13)
        self.assertEqual(len(self.calls), 1)
        await reply.close()

    async def test_valid_temperature_uses_native_provider_default(self):
        for temperature in (0, 0.7, 2):
            with self.subTest(temperature=temperature):
                reply = await self.adapter.complete(self.request(temperature=temperature))
                self.assertEqual(reply.status, 200)
                self.assertNotIn("temperature", self.calls[-1][2])
                self.assertEqual(self.calls[-1][2]["maxTokens"], 8192)
        self.assertEqual(len(self.calls), 3)

    async def test_invalid_temperature_rejected_before_native(self):
        for temperature in (True, False, None, "0", -0.1, 2.1, float("nan"), float("inf"), float("-inf")):
            with self.subTest(temperature=temperature):
                reply = await self.adapter.complete(self.request(temperature=temperature))
                self.assertEqual(reply.status, 400)
        self.assertEqual(self.calls, [])

    async def test_bad_options_scope_and_model_do_not_call_native(self):
        for fields in ({"model": "missing"}, {"model": "not-granted"}, {"top_p": 1},
                       {"n": True}, {"max_tokens": 32769}, {"provider": "foreign"}, {"response_format": {}},
                       {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://bad.invalid/x"}}]}]},
                       {"messages": [{"role": "tool", "tool_call_id": "x", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}]}):
            with self.subTest(fields=fields):
                self.assertEqual((await self.adapter.complete(self.request(**fields))).status, 400)
        self.binding = ("/other", None)
        self.assertFalse(self.adapter.is_authenticated())
        self.assertEqual((await self.adapter.complete(self.request())).status, 403)
        self.assertEqual(self.calls, [])

    async def test_inline_user_image_and_max_tokens(self):
        rows = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}]
        reply = await self.adapter.complete(self.request(messages=rows, max_completion_tokens=42))
        self.assertEqual(reply.status, 200)
        self.assertEqual(self.calls[0][2]["messages"], rows)
        self.assertEqual(self.calls[0][2]["maxTokens"], 42)

    async def test_model_mismatch_stream_no_done_and_buffered_error(self):
        self.wire_model = "different"
        reply = await self.adapter.complete(self.request(stream=True))
        self.assertEqual(reply.status, 502)
        self.assertIsNone(reply.stream)
        self.assertNotIn(b"Hello", reply.body)
        reply = await self.adapter.complete(self.request())
        self.assertEqual(reply.status, 502)
        self.assertNotIn(b"different", reply.body)
        self.assertEqual(len(self.calls), 2)

    async def test_missing_and_stale_catalog_never_fallback(self):
        path = catalog.proxy_catalog_path(self.env)
        proof = json.loads(path.read_text())
        proof["fetched_at"] -= catalog.TTL_SECONDS + 1
        path.write_text(json.dumps(proof))
        self.assertFalse(self.adapter.is_authenticated())
        self.assertEqual(self.adapter.allowed_models(), frozenset())
        self.assertEqual((await self.adapter.complete(self.request())).status, 503)
        self.assertEqual(self.calls, [])

    async def test_disconnect_aborts_only_its_active_lease(self):
        self.stall = True
        task = asyncio.create_task(self.adapter.complete(self.request(stream=True)))
        self.assertTrue(await asyncio.to_thread(self.arrived.wait, 1))
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(self.aborts, ["abort"])
        self.assertEqual(len(self.calls), 1)

    async def test_cancel_buffered_request_aborts_lease(self):
        self.stall = True
        task = asyncio.create_task(self.adapter.complete(self.request()))
        self.assertTrue(await asyncio.to_thread(self.arrived.wait, 1))
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(self.aborts, ["abort"])

    async def test_stale_catalog_refresh_singleflight_no_inference(self):
        path = catalog.proxy_catalog_path(self.env)
        path.unlink()
        subprocess_module = self.adapter.refresh_catalog.__func__.__globals__["subprocess"]
        calls = []
        test = self
        class FixtureProcess:
            def __init__(self, argv, **kwargs):
                calls.append((argv, kwargs["env"]))
                self.returncode = None
            def wait(self, timeout=None):
                write_proof(test.env)
                self.returncode = 0
                return self.returncode
            def poll(self):
                return self.returncode
        with patch.object(subprocess_module, "Popen", FixtureProcess):
            await asyncio.gather(*(self.adapter.refresh_catalog() for _ in range(5)))
            await self.adapter.refresh_catalog()
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0][-1], "--hermes-proxy-catalog")
        self.assertEqual(calls[0][1][catalog.PROFILE_ENV], self.profile_home)
        self.assertEqual(self.adapter.allowed_models(), frozenset({"exact"}))
        self.assertEqual(self.calls, [])

    async def test_refresh_failure_backoff(self):
        catalog.proxy_catalog_path(self.env).unlink()
        subprocess_module = self.adapter.refresh_catalog.__func__.__globals__["subprocess"]
        with patch.object(subprocess_module, "Popen", side_effect=OSError) as child:
            await self.adapter.refresh_catalog()
            await self.adapter.refresh_catalog()
        self.assertEqual(child.call_count, 1)
        self.assertFalse(self.adapter.is_authenticated())
        self.assertEqual(self.calls, [])

    async def test_cancel_metadata_refresh_kills_and_reaps_only_its_child(self):
        catalog.proxy_catalog_path(self.env).unlink()
        subprocess_module = self.adapter.refresh_catalog.__func__.__globals__["subprocess"]
        started, stopped = Event(), Event()
        killed = []
        class FixtureProcess:
            def wait(self, timeout=None):
                started.set()
                stopped.wait(2)
                return -9
            def poll(self):
                return -9 if stopped.is_set() else None
            def kill(self):
                killed.append(True)
                stopped.set()
        with patch.object(subprocess_module, "Popen", return_value=FixtureProcess()):
            task = asyncio.create_task(self.adapter.refresh_catalog())
            self.assertTrue(await asyncio.to_thread(started.wait, 1))
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertEqual(killed, [True])
        self.assertEqual(self.calls, [])

    async def test_account_rotation_invalidates_proof_and_warm_key(self):
        self.assertEqual((await self.adapter.complete(self.request())).status, 200)
        old = self.calls[-1][0]
        self.account.write_text("new synthetic generation")
        self.assertFalse(self.adapter.is_authenticated())
        self.assertEqual((await self.adapter.complete(self.request())).status, 503)
        write_proof(self.env)
        self.assertEqual((await self.adapter.complete(self.request())).status, 200)
        self.assertNotEqual(old, self.calls[-1][0])
        self.assertEqual(len(self.calls), 2)

    async def test_old_sdk_and_routed_scope(self):
        _, provider, modules = load_plugin(sdk=False)
        with patch.dict(sys.modules, modules):
            self.assertIsNone(provider.subscription_proxy_adapter(models=frozenset({"exact"})))
        self.binding = (self.profile_home, "/shared")
        with patch.dict(sys.modules, self.modules):
            self.assertIsNone(self.profile.subscription_proxy_adapter(models=frozenset({"exact"})))


class RawSDKProofTest(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def event(model="exact", usage=None):
        data = NS(model=model, usage=usage, model_dump_json=lambda: '{"fixture":"raw"}')
        return NS(data=data)

    @staticmethod
    def source(events):
        class Stream:
            response = NS(headers={})
            async def __aenter__(self):
                self.it = iter(events)
                return self
            async def __aexit__(self, *exc):
                pass
            def __aiter__(self):
                return self
            async def __anext__(self):
                value = next(self.it, None)
                if value is None:
                    raise StopAsyncIteration
                return value
        return Stream()

    async def test_actual_sdk_seam_disables_retry_redirect_and_verifies_usage(self):
        usage = NS(model_fields_set={"prompt_tokens", "completion_tokens", "total_tokens"},
                   prompt_tokens=9, completion_tokens=4, total_tokens=13)
        seen = []
        async def open_stream(**kwargs):
            seen.append(kwargs)
            return self.source([self.event(usage=usage)])
        native = NS(chat=NS(stream_async=open_stream))
        backend = NS(_get_client=lambda: native, _http_client=NS(follow_redirects=True))
        proof = {"events": 0, "bytes": 0}
        with verified_provider_client(backend, "exact", proof):
            self.assertFalse(backend._http_client.follow_redirects)
            async with await backend._get_client().chat.stream_async(model="exact") as stream:
                self.assertEqual(len([event async for event in stream]), 1)
        self.assertTrue(backend._http_client.follow_redirects)
        self.assertIsNone(seen[0]["retries"])
        self.assertEqual(proof["usage"], {"prompt_tokens": 9, "completion_tokens": 4, "total_tokens": 13})

    async def test_wrong_raw_model_missing_usage_fields_and_byte_limit(self):
        missing = NS(model_fields_set=set(), prompt_tokens=0, completion_tokens=0, total_tokens=0)
        for event in (self.event(model="wrong"), self.event(usage=missing)):
            with self.subTest(event=event):
                async with VerifiedProviderStream(self.source([event]), "exact", {"events": 0, "bytes": 0}) as stream:
                    with self.assertRaises(RuntimeError):
                        await anext(stream)
        with patch("vibe_native_completion.PROXY_MAX_RAW_BYTES", 1):
            async with VerifiedProviderStream(self.source([self.event()]), "exact", {"events": 0, "bytes": 0}) as stream:
                with self.assertRaises(RuntimeError):
                    await anext(stream)


class BoundedWorkerTest(unittest.TestCase):
    def test_slow_consumer_queue_abort_wakes_reader_and_drops_partial_data(self):
        worker = warm_session.Worker.__new__(warm_session.Worker)
        worker.inbox = Queue(maxsize=2)
        worker._inbox_lock, worker._inbox_bytes, worker._overflow = Lock(), 0, False
        aborted = []
        worker.abort = lambda: aborted.append(True)
        self.assertTrue(worker._proxy_enqueue("first"))
        self.assertTrue(worker._proxy_enqueue("second"))
        self.assertFalse(worker._proxy_enqueue("third"))
        worker._proxy_fail()
        worker._proxy_fail()
        self.assertEqual(aborted, [True])
        self.assertIs(worker.inbox.get_nowait(), warm_session._OVERFLOW)
        self.assertTrue(worker.inbox.empty())


class CatalogEvidenceTest(unittest.TestCase):
    def _shared(self, root):
        home = root / "operator"
        home.mkdir(mode=0o700)
        vibe = home / ".vibe"
        vibe.mkdir(mode=0o700)
        target = vibe / ".env"
        target.write_text("MISTRAL_API_KEY=synthetic-fixture\n")
        target.chmod(0o600)
        private = home / ".local/share/hermes-mistral-acp/vibe"
        source = private / "home"
        source.mkdir(parents=True, mode=0o700)
        link = source / ".env"
        link.symlink_to(target)
        env = {"HOME": str(home), "VIBE_HOME": str(source), "XDG_CACHE_HOME": str(home / "cache"),
               catalog.PROFILE_ENV: str(home / "profile"), "MISTRAL_API_KEY": "synthetic-fixture"}
        return env, link, target

    def test_native_shared_source_and_rotation(self):
        with tempfile.TemporaryDirectory() as temp:
            env, link, target = self._shared(Path(temp).resolve())
            generation = catalog.account_generation(env)
            self.assertIsNotNone(generation)
            self.assertTrue(write_proof(env))
            self.assertEqual(catalog.read_proxy_catalog(env), MODELS)
            target.write_text("MISTRAL_API_KEY=rotated-synthetic\n")
            self.assertNotEqual(catalog.account_generation(env), generation)
            self.assertIsNone(catalog.read_proxy_catalog(env))
            link.unlink()
            link.symlink_to(target)
            self.assertIsNotNone(catalog.account_generation(env))

    def test_shared_source_rejects_repoint_relative_chain_and_public(self):
        with tempfile.TemporaryDirectory() as temp:
            env, link, target = self._shared(Path(temp).resolve())
            original = catalog.account_generation(env)
            self.assertIsNotNone(original)
            alias_home = link.parent.with_name("redirected-home")
            alias_home.symlink_to(link.parent, target_is_directory=True)
            self.assertIsNone(catalog.account_generation({**env, "VIBE_HOME": str(alias_home)}))
            other = target.with_name("other")
            other.write_text("synthetic foreign account")
            other.chmod(0o600)
            link.unlink()
            link.symlink_to(other)
            self.assertIsNone(catalog.account_generation(env))
            link.unlink()
            link.symlink_to(os.path.relpath(target, link.parent))
            self.assertIsNone(catalog.account_generation(env))
            link.unlink()
            link.symlink_to(target)
            target.unlink()
            target.symlink_to(other)
            self.assertIsNone(catalog.account_generation(env))
            target.unlink()
            target.write_text("synthetic restored")
            target.chmod(0o644)
            self.assertIsNone(catalog.account_generation(env))
            target.chmod(0o600)
            target.parent.chmod(0o755)
            self.assertIsNone(catalog.account_generation(env))
            target.parent.chmod(0o700)
            link.parent.chmod(0o755)
            self.assertIsNone(catalog.account_generation(env))

    def test_native_static_eligibility_rejects_dynamic_credentials_and_race(self):
        with tempfile.TemporaryDirectory() as temp:
            env, _, target = self._shared(Path(temp).resolve())
            from dotenv import dotenv_values
            def parser(*, stream, interpolate):
                self.assertFalse(interpolate)
                return dotenv_values(stream=stream, interpolate=interpolate)
            generation = catalog.account_generation(env)
            self.assertTrue(catalog.native_static_key_matches(env, parser, generation, "MISTRAL_API_KEY"))
            self.assertFalse(catalog.native_static_key_matches(
                {**env, "MISTRAL_API_KEY": "wrong"}, parser, generation, "MISTRAL_API_KEY"))
            target.write_text("MISTRAL_API_KEY=${OTHER_TOKEN}\n")
            self.assertFalse(catalog.native_static_key_matches(
                env, parser, catalog.account_generation(env), "MISTRAL_API_KEY"))
            target.write_text("MISTRAL_API_KEY=synthetic-fixture\n")
            generation = catalog.account_generation(env)
            def rotating_parser(**kwargs):
                values = parser(**kwargs)
                target.write_text("MISTRAL_API_KEY=rotated-synthetic\n")
                return values
            self.assertFalse(catalog.native_static_key_matches(env, rotating_parser, generation, "MISTRAL_API_KEY"))

    def test_native_loader_proves_static_eligibility_before_catalog_request(self):
        import vibe_session_model as launcher
        from dotenv import dotenv_values
        with tempfile.TemporaryDirectory() as temp:
            env, link, target = self._shared(Path(temp).resolve())
            env.pop("MISTRAL_API_KEY")
            def native_load():
                for key, value in dotenv_values(link).items():
                    if value and not os.environ.get(key):
                        os.environ[key] = value
            provider = NS(api_base="https://example.invalid/v1", api_key_env_var="MISTRAL_API_KEY")
            schema = NS(DEFAULT_PROVIDERS=[provider], DEFAULT_MODELS=[],
                        load_dotenv_values=native_load, dotenv_values=dotenv_values)
            config = ModuleType("vibe.core.config")
            config.vibe_schema = schema
            model_module = ModuleType("vibe.core.config.models")
            model_module.ModelConfig = NS
            modules = {"vibe": ModuleType("vibe"), "vibe.core": ModuleType("vibe.core"),
                       "vibe.core.config": config, "vibe.core.config.models": model_module}
            proof = {"account_generation": catalog.account_generation,
                     "native_static_key_matches": catalog.native_static_key_matches}
            from unittest.mock import Mock
            proof["refresh"] = Mock(return_value=MODELS)
            proof["read_proxy_catalog"] = Mock(return_value=MODELS)
            with patch.dict(sys.modules, modules), patch.object(launcher.runpy, "run_path", return_value=proof):
                with patch.dict(os.environ, env, clear=True):
                    self.assertTrue(launcher.offer_catalog_models(
                        proof_only=True, startup_generation=catalog.account_generation(env)))
                    self.assertTrue(proof["refresh"].called)
                proof["refresh"].reset_mock()
                target.write_text("MISTRAL_API_KEY=${OTHER_TOKEN}\n")
                with patch.dict(os.environ, {**env, "OTHER_TOKEN": "synthetic-fixture"}, clear=True):
                    with self.assertRaises(SystemExit):
                        launcher.offer_catalog_models(proof_only=True, startup_generation=catalog.account_generation(env))
                    proof["refresh"].assert_not_called()
                proof["account_generation"] = Mock(side_effect=AssertionError("ordinary ACP queried proof"))
                proof["refresh"].return_value = []
                with patch.dict(os.environ, {**env, "OTHER_TOKEN": "synthetic-fixture"}, clear=True):
                    launcher.offer_catalog_models()
                    proof["account_generation"].assert_not_called()
                    self.assertIsNone(proof["refresh"].call_args.kwargs["proof_env"])

    def test_explicit_metadata_refresh_stamps_only_exact_success(self):
        raw = {"data": [{"id": "m", "name": "m", "capabilities": {"completion_chat": True, "function_calling": True}}]}
        class Response(BytesIO):
            status = 200
            def geturl(self):
                return "https://example.invalid/v1/models"
        with tempfile.TemporaryDirectory() as temp:
            env = {"HOME": temp, "XDG_CACHE_HOME": temp, catalog.PROFILE_ENV: str(Path(temp) / "profile")}
            account_file(env)
            generation = catalog.account_generation(env)
            with patch.object(catalog.urllib.request, "build_opener") as opener, patch.object(catalog, "_write_cache") as legacy:
                opener.return_value.open.return_value = Response(json.dumps(raw).encode())
                self.assertEqual(catalog.refresh("https://example.invalid/v1", "fixture", proof_env=env, proof_generation=catalog.account_generation(env), force=True)[0]["id"], "m")
                self.assertEqual(catalog.read_proxy_catalog(env)[0]["id"], "m")
                legacy.assert_not_called()
                response = Response(json.dumps(raw).encode())
                response.geturl = lambda: "https://other.invalid/models"
                opener.return_value.open.return_value = response
                self.assertIsNone(catalog.refresh("https://example.invalid/v1", "fixture", proof_env=env, proof_generation=catalog.account_generation(env), force=True))
                self.assertIsNone(catalog.read_proxy_catalog(env))

    def test_scoped_evidence_is_not_the_legacy_cache(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            env = {"HOME": temp, "XDG_CACHE_HOME": str(root / "cache"), catalog.PROFILE_ENV: str(root / "profile")}
            account_file(env)
            write_proof(env)
            self.assertEqual(catalog.read_proxy_catalog(env), MODELS)
            self.assertIsNone(catalog.read_proxy_catalog({**env, catalog.PROFILE_ENV: str(root / "other")}))
            self.assertIsNone(catalog.read_proxy_catalog({**env, "VIBE_HOME": str(root / "other-account")}))
            path = catalog.proxy_catalog_path(env)
            with patch.object(catalog.urllib.request, "build_opener") as opener:
                opener.return_value.open.side_effect = OSError
                self.assertIsNone(catalog.refresh("https://example.invalid/v1", "fixture", proof_env=env, proof_generation=catalog.account_generation(env), force=True))
            self.assertIsNone(catalog.read_proxy_catalog(env))
            account_file(env)
            write_proof(env)
            path.chmod(0o644)
            self.assertIsNone(catalog.read_proxy_catalog(env))


if __name__ == "__main__":
    unittest.main()

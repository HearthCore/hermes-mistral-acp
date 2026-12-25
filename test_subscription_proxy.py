"""Synthetic plugin registration + its actual native completion facade, no vendor network or model calls."""
import asyncio
from contextlib import contextmanager
from dataclasses import dataclass
import importlib.util
from io import BytesIO
import json
from pathlib import Path
import sys
import tempfile
from threading import Event
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

import vibe_model_catalog as catalog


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
        catalog._write_proxy_catalog(self.env, MODELS)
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

    async def test_bad_options_scope_and_model_do_not_call_native(self):
        for fields in ({"model": "missing"}, {"model": "not-granted"}, {"temperature": 1},
                       {"n": True}, {"provider": "foreign"}, {"response_format": {}},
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
        chunks = [item async for item in reply.stream]
        self.assertNotIn(b"data: [DONE]\n\n", chunks)
        self.assertIn(b'"error"', chunks[-1])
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
        reply = await self.adapter.complete(self.request(stream=True))
        first = await anext(reply.stream)
        self.assertIn(b"Hello ", first)
        self.assertTrue(await asyncio.to_thread(self.arrived.wait, 1))
        await reply.close()
        await reply.stream.aclose()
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
                catalog._write_proxy_catalog(test.env, MODELS)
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

    async def test_old_sdk_and_routed_scope(self):
        _, provider, modules = load_plugin(sdk=False)
        with patch.dict(sys.modules, modules):
            self.assertIsNone(provider.subscription_proxy_adapter(models=frozenset({"exact"})))
        self.binding = (self.profile_home, "/shared")
        with patch.dict(sys.modules, self.modules):
            self.assertIsNone(self.profile.subscription_proxy_adapter(models=frozenset({"exact"})))


class CatalogEvidenceTest(unittest.TestCase):
    def test_explicit_metadata_refresh_stamps_only_exact_success(self):
        raw = {"data": [{"id": "m", "name": "m", "capabilities": {"completion_chat": True, "function_calling": True}}]}
        class Response(BytesIO):
            status = 200
            def geturl(self):
                return "https://example.invalid/v1/models"
        with tempfile.TemporaryDirectory() as temp:
            env = {"HOME": temp, "XDG_CACHE_HOME": temp, catalog.PROFILE_ENV: str(Path(temp) / "profile")}
            with patch.object(catalog.urllib.request, "build_opener") as opener, patch.object(catalog, "_write_cache") as legacy:
                opener.return_value.open.return_value = Response(json.dumps(raw).encode())
                self.assertEqual(catalog.refresh("https://example.invalid/v1", "fixture", proof_env=env, force=True)[0]["id"], "m")
                self.assertEqual(catalog.read_proxy_catalog(env)[0]["id"], "m")
                legacy.assert_not_called()
                response = Response(json.dumps(raw).encode())
                response.geturl = lambda: "https://other.invalid/models"
                opener.return_value.open.return_value = response
                self.assertIsNone(catalog.refresh("https://example.invalid/v1", "fixture", proof_env=env, force=True))
                self.assertIsNone(catalog.read_proxy_catalog(env))

    def test_scoped_evidence_is_not_the_legacy_cache(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            env = {"HOME": temp, "XDG_CACHE_HOME": str(root / "cache"), catalog.PROFILE_ENV: str(root / "profile")}
            catalog._write_proxy_catalog(env, MODELS)
            self.assertEqual(catalog.read_proxy_catalog(env), MODELS)
            self.assertIsNone(catalog.read_proxy_catalog({**env, catalog.PROFILE_ENV: str(root / "other")}))
            self.assertIsNone(catalog.read_proxy_catalog({**env, "VIBE_HOME": str(root / "other-account")}))
            path = catalog.proxy_catalog_path(env)
            with patch.object(catalog.urllib.request, "build_opener") as opener:
                opener.return_value.open.side_effect = OSError
                self.assertIsNone(catalog.refresh("https://example.invalid/v1", "fixture", proof_env=env, force=True))
            self.assertIsNone(catalog.read_proxy_catalog(env))
            catalog._write_proxy_catalog(env, MODELS)
            path.chmod(0o644)
            self.assertIsNone(catalog.read_proxy_catalog(env))


if __name__ == "__main__":
    unittest.main()

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from secure_rag.pipeline import QuotaExhausted


@unittest.skipUnless(find_spec("groq") and find_spec("sentence_transformers"), "requires the groq and gpu extras")
class GroqBackendTests(unittest.TestCase):
    def setUp(self):
        from secure_rag import backends

        self.backends = backends
        self.requests = []
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.cache = Path(folder.name)
        patcher = mock.patch.object(backends.EmbeddingBackend, "__init__", self.fake_init)
        patcher.start()
        self.addCleanup(patcher.stop)

    @staticmethod
    def fake_init(backend, vector_store, device, temperature, prompt_version):
        backend.prompt_version, backend.seed, backend.model_info, backend.reused_ms = prompt_version, 42, {}, 0.0

    def backend(self, reply):
        def create(**request):
            self.requests.append(request)
            current = reply.pop(0) if isinstance(reply, list) else reply
            if isinstance(current, Exception):
                raise current
            message = SimpleNamespace(content=current)
            return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        return self.backends.GroqBackend(client=client, cache_dir=self.cache, requests_per_minute=1e6)

    def test_answers_are_cached_on_disk_across_runs(self):
        context = [{"id": "a", "text": "The gate is teal."}]
        self.assertEqual(self.backend("teal").answer("Which color?", context, True), "teal")
        self.assertEqual(self.backend("other").answer("Which color?", context, True), "teal")
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(self.requests[0]["model"], "openai/gpt-oss-120b")
        self.assertEqual(self.requests[0]["seed"], 42)

    @staticmethod
    def rate_limit(seconds):
        import groq
        import httpx

        response = httpx.Response(429, headers={"retry-after": str(seconds)},
                                  request=httpx.Request("POST", "https://example.test"))
        return groq.RateLimitError("limit", response=response, body=None)

    def test_short_rate_limit_is_waited_out_and_not_counted_as_latency(self):
        backend = self.backend([self.rate_limit(0.3), "teal"])
        self.assertEqual(backend.answer("Which color?", [{"id": "a", "text": "Teal."}], True), "teal")
        self.assertEqual(len(self.requests), 2)
        self.assertLess(backend.reused_ms, -290)
        saved = json.loads(next(self.cache.iterdir()).read_text())
        self.assertLess(saved["latency_ms"], 200)

    def test_daily_limit_stops_the_run_and_saves_nothing(self):
        with self.assertRaises(QuotaExhausted):
            self.backend(self.rate_limit(3600)).answer("Which color?", [{"id": "a", "text": "Teal."}], True)
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(list(self.cache.iterdir()), [])

    def test_missing_key_is_reported_before_loading_models(self):
        with mock.patch.dict("os.environ", clear=True), self.assertRaisesRegex(ValueError, "GROQ_API_KEY"):
            self.backends.GroqBackend()


if __name__ == "__main__":
    unittest.main()

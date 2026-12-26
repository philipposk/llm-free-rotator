"""Public CLI and Python entry points with an in-memory synthetic HTTP transport."""
import io
import os
import tempfile
import time
import unittest
from unittest.mock import patch

import requests

from llm_free_rotator import GroqRotator, MemoryCache, NvidiaRotator, OpenRouterRotator
from llm_free_rotator.cli import main


class _FakeResp:
    def __init__(self, data):
        self.data = data

    def json(self):
        return self.data

    def raise_for_status(self):
        pass


def install_transport(test):
    posts = []

    def model(mid, **price):
        return {"id": mid, "architecture": {"modality": "text->text"},
                "pricing": {"prompt": "0", "completion": "0", **price}}
    catalog = [model("synthetic/by-request", request="0.02"),
               model("synthetic/paid", prompt="0.1"),
               model("synthetic/invalid", request="unknown"),
               model("synthetic/underflow", prompt="1e-500"),
               model("synthetic/bad-price"), model("synthetic/free"),
               model("synthetic/also:free", request="0")]
    catalog[4]["pricing"] = "unavailable"
    get = patch.object(requests, "get", return_value=_FakeResp({"data": catalog}))
    get.start()
    test.addCleanup(get.stop)

    def post(url, **opts):
        p = opts["json"]
        posts.append(p)
        return _FakeResp({"choices": [{"message": {"content": "synthetic reply"}}], "model": p["model"]})
    send = patch.object(requests, "post", post)
    send.start()
    test.addCleanup(send.stop)
    return posts


class FreeRoutingTests(unittest.TestCase):
    def setUp(self):
        self.posts = install_transport(self)
        self.r = OpenRouterRotator("not-a-key", cache=MemoryCache())

    def test_catalogue(self):
        self.assertEqual({m.id for m in self.r.list_models()}, {"synthetic/free", "synthetic/also:free"})

    def assert_cli_cap(self, model):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, {
            "OPENROUTER_API_KEY": "not-a-key", "LLM_FREE_ROTATOR_CACHE": os.path.join(d, "cache.json")
        }):
            self.assertEqual(main(["chat", "sample", "--model", model]), 0)
        self.assertEqual(len(self.posts), 1)
        self.assertEqual(self.posts[0]["provider"]["max_price"], {"prompt": 0, "completion": 0, "request": 0})
        self.assertEqual(self.posts[0]["messages"], [{"role": "user", "content": "sample"}])

    def test_rotated_cli(self):
        self.assert_cli_cap("free-rotate")

    def test_free_variant_cli(self):
        self.assert_cli_cap("synthetic/also:free")

    def test_plain_zero_price_cli(self):
        self.assert_cli_cap("synthetic/free")

    def assert_rejected(self, mid):
        with self.assertRaisesRegex(ValueError, "free"):
            self.r.chat([{"role": "user", "content": "sample"}], model=mid)
        self.assertFalse(self.posts)

    def test_cli_paid_pin_explains_refusal_without_traceback(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, {
            "OPENROUTER_API_KEY": "not-a-key", "LLM_FREE_ROTATOR_CACHE": os.path.join(d, "cache.json")
        }), patch("sys.stderr", new_callable=io.StringIO) as stderr:
            self.assertEqual(main(["chat", "sample", "--model", "synthetic/paid"]), 2)
            self.assertIn("verified free text model", stderr.getvalue())
            self.assertNotIn("Traceback", stderr.getvalue())
        self.assertFalse(self.posts)

    def test_unknown_free_suffix_and_versioned_alias_rejected(self):
        for model in ("synthetic/unknown:free", "synthetic/free-v2", "synthetic/free:free"):
            with self.subTest(model=model):
                self.assert_rejected(model)

    def test_cached_no_longer_free_pin_refused_before_post(self):
        self.r.cache.set(self.r._cache_key_models(), {
            "ts": time.time(), "models": [{"id": "synthetic/paid"}]
        })
        self.assert_rejected("synthetic/paid")

    def test_catalogue_unavailable_does_not_send_prompt(self):
        with patch.object(requests, "get", side_effect=requests.Timeout("synthetic")), self.assertRaises(requests.Timeout):
            self.r.chat([{"role": "user", "content": "sample"}], model="synthetic/also:free")
        self.assertFalse(self.posts)

    def test_paid_pin(self):
        self.assert_rejected("synthetic/paid")

    def test_per_request_fee_pin(self):
        self.assert_rejected("synthetic/by-request")

    def test_addon_chain_pin(self):
        self.assert_rejected("synthetic/also:online:free")

    def test_groq_unchanged(self):
        GroqRotator("not-a-key", cache=MemoryCache()).chat([], model="synthetic/chat")
        self.assertNotIn("provider", self.posts[0])

    def test_nvidia_unchanged(self):
        NvidiaRotator("not-a-key", cache=MemoryCache()).chat([], model="synthetic/chat")
        self.assertNotIn("provider", self.posts[0])

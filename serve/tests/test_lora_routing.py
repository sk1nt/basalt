"""`base:adapter` routing: --lora specs, served_names, Router models/service_for, sampling_keys, HTTP end-to-end."""
from __future__ import annotations

import http.client
import json
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.api.lora import REQUEST_KEY, lora_key, parse_lora_specs, split_adapter  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.engine.process import ProcessEngine  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.router import Router  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.server import ModelError, lora_words  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
BASE, ADAPTER = "muse-glimmer-1.5", "gradeforge-v1"


def make_svc(model=BASE, lora_names=(ADAPTER,), engine=None):
    tok = ByteTokenizer()
    engine = engine or MockEngine(tok, ["Hello."], max_context=4096)
    return Service(engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"),
                   model_name=model, lora_names=list(lora_names)), tok


class ParseSpecs(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(parse_lora_specs(["a=/p/a.safetensors", "b-1=/p/b"]),
                         [("a", "/p/a.safetensors"), ("b-1", "/p/b")])
        self.assertEqual(parse_lora_specs(None), [])
        self.assertEqual(parse_lora_specs([]), [])

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            parse_lora_specs(["a=/1", "a=/2"])

    def test_bad_name(self):
        for bad in ("a b=/1", "= /1", "a/b=/1", "x" * 65 + "=/1"):
            with self.assertRaises(ValueError, msg=bad):
                parse_lora_specs([bad])

    def test_missing_eq_and_empty_path(self):
        with self.assertRaises(ValueError):
            parse_lora_specs(["just-a-name"])
        with self.assertRaises(ValueError):
            parse_lora_specs(["a="])


class LoraForwarding(unittest.TestCase):
    def test_forwards_lora_name_path_into_process_engine_args(self):
        specs = parse_lora_specs(["zero=/adapters/zero.safetensors", "other=/adapters/other"])
        self.assertEqual(lora_words(specs, {"--lora"}, []),
                         ["--lora", "zero=/adapters/zero.safetensors", "--lora", "other=/adapters/other"])
        # unknown flag set (known is None) must not skip forwarding
        self.assertEqual(lora_words(specs, None, []),
                         ["--lora", "zero=/adapters/zero.safetensors", "--lora", "other=/adapters/other"])

    def test_no_duplicate_when_engine_args_already_carry_lora(self):
        specs = parse_lora_specs(["zero=/adapters/zero.safetensors"])
        self.assertEqual(lora_words(specs, {"--lora"}, ["--lora", "zero=/adapters/zero.safetensors"]), [])
        self.assertEqual(lora_words(specs, {"--lora"}, ["--lora=zero=/adapters/zero.safetensors"]), [])

    def test_unsupported_engine_binary_raises(self):
        with self.assertRaises(ModelError):
            lora_words(parse_lora_specs(["zero=/adapters/zero.safetensors"]), {"--kv"}, [])
        self.assertEqual(lora_words([], {"--kv"}, []), [])


class SplitAndKey(unittest.TestCase):
    def test_split_adapter(self):
        self.assertEqual(split_adapter(f"{BASE}:{ADAPTER}", [BASE], [ADAPTER]), ADAPTER)
        self.assertIsNone(split_adapter(f"{BASE}:nope", [BASE], [ADAPTER]))
        self.assertIsNone(split_adapter(f"other:{ADAPTER}", [BASE], [ADAPTER]))
        self.assertIsNone(split_adapter(BASE, [BASE], [ADAPTER]))
        self.assertIsNone(split_adapter(None, [BASE], [ADAPTER]))

    def test_lora_key(self):
        self.assertEqual(lora_key(ADAPTER), " lora=gradeforge-v1")
        self.assertEqual(lora_key(None), "")
        self.assertEqual(lora_key(""), "")
        self.assertEqual(lora_key("bad name"), "")


class ServedAndRouter(unittest.TestCase):
    def test_served_names(self):
        svc, _ = make_svc()
        self.assertIn(f"{BASE}:{ADAPTER}", svc.served_names())
        svc2, _ = make_svc(lora_names=())
        self.assertNotIn(f"{BASE}:{ADAPTER}", svc2.served_names())

    def test_service_for_single_and_pool(self):
        svc, _ = make_svc()
        r = Router([svc])
        self.assertIs(r.service_for(f"{BASE}:{ADAPTER}"), svc)
        self.assertIsNone(r.service_for(f"{BASE}:unknown"))

        primary, _ = make_svc()
        replica, _ = make_svc()
        r = Router([primary], pools={primary: [primary, replica]})
        self.assertIs(r.service_for(f"{BASE}:{ADAPTER}"), primary)
        self.assertIsNone(r.service_for(f"{BASE}:unknown"))

    def test_models_rows(self):
        svc, _ = make_svc()
        ids = [row["id"] for row in Router([svc]).models()]
        self.assertEqual(ids, [BASE, f"{BASE}:{ADAPTER}"])
        row = Router([svc]).models()[1]
        self.assertEqual(row["root"], BASE)
        self.assertEqual(row["lora"], ADAPTER)

        plain, _ = make_svc(lora_names=())
        self.assertEqual([row["id"] for row in Router([plain]).models()], [BASE])


class SamplingKeys(unittest.TestCase):
    def test_emits_and_omits(self):
        self.assertIn("lora=gradeforge-v1", ProcessEngine.sampling_keys({REQUEST_KEY: ADAPTER}))
        self.assertNotIn("lora=", ProcessEngine.sampling_keys({}))
        self.assertNotIn("lora=", ProcessEngine.sampling_keys({REQUEST_KEY: "bad name"}))


class HttpRouting(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.engine = MockEngine(tok, ["Hello."], max_context=4096)
        svc = Service(self.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"),
                      model_name=BASE, lora_names=[ADAPTER])
        self.httpd = serve(svc, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, body):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            c.request("POST", "/v1/chat/completions", body=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, r.read().decode()
        finally:
            c.close()

    def test_adapter_routed_with_key(self):
        status, raw = self.post({"model": f"{BASE}:{ADAPTER}",
                                 "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8})
        self.assertEqual(status, 200, raw)
        self.assertEqual(self.engine.requests[-1][1].get(REQUEST_KEY), ADAPTER)

    def test_client_supplied_lora_key_stripped(self):
        status, raw = self.post({"model": BASE, REQUEST_KEY: ADAPTER,
                                 "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8})
        self.assertEqual(status, 200, raw)
        self.assertIsNone(self.engine.requests[-1][1].get(REQUEST_KEY))

    def test_unknown_adapter_404(self):
        status, raw = self.post({"model": f"{BASE}:nope",
                                 "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8})
        self.assertEqual(status, 404, raw)
        self.assertEqual(json.loads(raw)["error"]["code"], "model_not_found")


if __name__ == "__main__":
    unittest.main()

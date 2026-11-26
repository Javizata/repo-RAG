"""Wire-level tests: the real urllib clients against a local fake of the documented Ollama API.

They cannot prove compatibility with every Ollama release, but they exercise everything that a mock of
``post_json`` cannot: request bodies as sent on the wire, NDJSON streaming, HTTP errors, and the CLI.
"""
import contextlib
import io
import json
import os
import re
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from rowrag.cli import main
from rowrag.embeddings import HashingEmbedder, OllamaEmbedder
from rowrag.http import BackendError
from rowrag.llm import OllamaLLM

from .helpers import FIX

EMB = HashingEmbedder(64)


def fake_model_reply(messages):
    """A tiny stand-in for the LLM: recognises each pipeline task from its system prompt."""
    system, user = messages[0]["content"], messages[-1]["content"]
    if system.startswith("You write alternative search queries"):
        return json.dumps({"queries": ["maximum concurrent connections"]})
    if system.startswith("You are a relevance judge"):
        rows = re.findall(r"^\[(\d+)\] (.*)$", user.split("Passages:\n", 1)[1], re.M)
        hit = [int(n) for n, text in rows if "max_connections" in text]
        return json.dumps({"ranking": hit + [int(n) for n, _ in rows if int(n) not in hit]})
    if system.startswith("You turn a question into a lookup"):
        options = re.search(r"id: (\S+)\n  caption: [^\n]*\n  columns: Option,", user)
        return json.dumps({"table": options.group(1) if options else None, "op": "lookup",
                           "filters": [{"column": "Option", "value": "max_connections"}]})
    if "documentation assistant" in system:
        return "The default is 1024 [1]." if "max_connections" in user else "[[NO_ANSWER]]"
    return "ok"


class FakeOllama(BaseHTTPRequestHandler):
    requests: list = []
    models = {"qwen2.5:7b", "nomic-embed-text"}

    def log_message(self, *args):
        pass

    def _json(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/tags":
            self._json(200, {"models": [{"name": m if ":" in m else m + ":latest"} for m in sorted(self.models)]})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).requests.append((self.path, payload))
        if payload.get("model") not in self.models:
            return self._json(404, {"error": f"model '{payload.get('model')}' not found"})
        if self.path == "/api/embed":
            texts = payload["input"] if isinstance(payload["input"], list) else [payload["input"]]
            return self._json(200, {"embeddings": EMB.embed_documents([t.split(": ", 1)[-1] for t in texts])})
        if self.path == "/api/chat":
            text = fake_model_reply(payload["messages"])
            if not payload.get("stream", True):
                return self._json(200, {"message": {"role": "assistant", "content": text}, "done": True,
                                        "prompt_eval_count": 7, "eval_count": 3})
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            for i in range(0, len(text), 4):
                line = {"message": {"role": "assistant", "content": text[i:i + 4]}, "done": False}
                self.wfile.write((json.dumps(line) + "\n").encode())
            done = {"message": {"role": "assistant", "content": ""}, "done": True, "prompt_eval_count": 7, "eval_count": 3}
            self.wfile.write((json.dumps(done) + "\n").encode())
            return
        self._json(404, {"error": "unknown endpoint"})


class FakeServerMixin:
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
        cls.host = f"http://127.0.0.1:{cls.server.server_address[1]}"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        FakeOllama.requests = []


class WireTests(FakeServerMixin, unittest.TestCase):
    def test_chat_non_streaming_and_streaming_over_real_http(self):
        llm = OllamaLLM(self.host, "qwen2.5:7b", num_ctx=4096)
        msgs = [{"role": "system", "content": "You are a documentation assistant."},
                {"role": "user", "content": "max_connections?"}]
        out = llm.complete(msgs, temperature=0.1, max_tokens=50, seed=7)
        self.assertEqual((out.text, out.prompt_tokens, out.completion_tokens), ("The default is 1024 [1].", 7, 3))
        got = []
        streamed = llm.complete(msgs, temperature=0.1, max_tokens=50, seed=7, on_token=got.append)
        self.assertEqual(streamed.text, "The default is 1024 [1].")
        self.assertGreater(len(got), 3, "tokens arrive incrementally")
        (_, plain), (_, stream) = FakeOllama.requests
        self.assertEqual(plain["options"], {"temperature": 0.1, "num_predict": 50, "num_ctx": 4096, "seed": 7})
        self.assertIs(plain["stream"], False)
        self.assertIs(stream["stream"], True)

    def test_embeddings_over_real_http(self):
        emb = OllamaEmbedder(self.host, "nomic-embed-text", "search_document: ", "search_query: ", batch=2)
        vecs = emb.embed_documents(["alpha beta", "gamma", "delta"])
        self.assertEqual(len(vecs), 3)
        expected = EMB.embed_documents(["alpha beta"])[0]
        self.assertTrue(all(abs(a - b) < 1e-9 for a, b in zip(vecs[0], expected)))
        self.assertEqual([len(p["input"]) for _, p in FakeOllama.requests], [2, 1])
        self.assertTrue(all(i.startswith("search_document: ") for _, p in FakeOllama.requests for i in p["input"]))

    def test_local_ollama_bypasses_a_configured_proxy(self):
        dead_proxy = {"HTTP_PROXY": "http://127.0.0.1:9", "http_proxy": "http://127.0.0.1:9",
                      "HTTPS_PROXY": "http://127.0.0.1:9", "https_proxy": "http://127.0.0.1:9"}
        with mock.patch.dict(os.environ, dead_proxy):
            out = OllamaLLM(self.host, "qwen2.5:7b").complete([{"role": "user", "content": "hi"}])
        self.assertEqual(out.text, "ok")

    def test_unknown_model_and_dead_server_give_actionable_errors(self):
        with self.assertRaisesRegex(BackendError, "ollama pull ghost"):
            OllamaLLM(self.host, "ghost").complete([{"role": "user", "content": "hi"}])
        with self.assertRaisesRegex(BackendError, "ollama serve"):
            OllamaLLM("http://127.0.0.1:9", "qwen2.5:7b", timeout=2).complete([{"role": "user", "content": "hi"}])


def run_cli(*argv, env=None):
    out, err = io.StringIO(), io.StringIO()
    with mock.patch.dict(os.environ, env or {}), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


class CliOverTheWireTests(FakeServerMixin, unittest.TestCase):
    def test_doctor_ingest_and_ask_against_the_fake_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            idx = str(Path(tmp) / "index")
            env = {"OLLAMA_HOST": self.host}
            base = ["--env", str(Path(tmp) / "none.env"), "--index", idx,
                    "--llm-backend", "ollama", "--embed-backend", "ollama"]

            code, out, err = run_cli("doctor", *base, env=env)
            self.assertEqual(code, 0, out + err)
            self.assertIn("[ok] model qwen2.5:7b is pulled", out)

            code, out, err = run_cli("ingest", "local", str(FIX), *base, env=env)
            self.assertEqual(code, 0, err)
            self.assertIn("with ollama:nomic-embed-text", out)

            FakeOllama.requests = []
            code, out, err = run_cli("ask", "What is the default value of max_connections?", *base, "--trace", env=env)
            self.assertEqual(code, 0, err)
            self.assertIn("The default is 1024 [1].", out)
            self.assertIn("Sources:", out)

            chats = [p for path, p in FakeOllama.requests if path == "/api/chat"]
            self.assertGreaterEqual(len(chats), 4)  # expand, rerank, table plan, answer
            self.assertEqual({p["options"]["num_ctx"] for p in chats}, {8192}, "same num_ctx on every call")
            final = chats[-1]
            self.assertEqual((final["options"]["temperature"], final["options"]["seed"], final["stream"]), (0.1, 7, True))
            self.assertTrue(all(p["options"]["temperature"] == 0.0 for p in chats[:-1]), "helper stages are greedy")
            self.assertIn("generate", err)

    def test_missing_model_is_reported_with_the_fix(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = ["--env", str(Path(tmp) / "none.env"), "--index", str(Path(tmp) / "index"),
                    "--llm-backend", "ollama", "--embed-backend", "ollama"]
            code, _, err = run_cli("ingest", "local", str(FIX), *base, "--embed-model", "ghost-embed",
                                   env={"OLLAMA_HOST": self.host})
            self.assertEqual(code, 1)
            self.assertIn("ollama pull ghost-embed", err)


if __name__ == "__main__":
    unittest.main()

import json
import unittest
from unittest import mock

from rowrag.config import Settings
from rowrag.http import HttpError
from rowrag.llm import (BackendError, ExtractiveLLM, OllamaLLM, OpenAICompatLLM, ScriptedLLM,
                        _parse_think, extractive_answer, make_llm)
from rowrag.models import Passage
from rowrag.prompts import (NO_ANSWER, abstention, answer_messages, extract_json, is_abstention,
                            parse_answer_prompt, strip_sentinel)

MSGS = [{"role": "user", "content": "hi"}]


class PromptTests(unittest.TestCase):
    def test_extract_json_variants(self):
        self.assertEqual(extract_json('{"a": 1}'), {"a": 1})
        self.assertEqual(extract_json('```json\n{"a": [1, 2]}\n```'), {"a": [1, 2]})
        self.assertEqual(extract_json('Sure! Here you go: {"ranking": [2, 1]} Hope it helps.'), {"ranking": [2, 1]})
        self.assertIsNone(extract_json("no json here"))
        self.assertIsNone(extract_json("[1, 2, 3]"))
        self.assertIsNone(extract_json("{broken"))

    def test_abstention_detection(self):
        self.assertTrue(is_abstention(NO_ANSWER))
        self.assertTrue(is_abstention(f"  {NO_ANSWER}\n"))
        self.assertFalse(is_abstention("The default is 30 seconds [1]."))
        long = f"{NO_ANSWER} " + "but here is a long explanation that really answers the question. " * 2
        self.assertFalse(is_abstention(long))
        self.assertNotIn(NO_ANSWER, strip_sentinel(long))
        self.assertIn("documentación", abstention("es"))
        self.assertEqual(abstention(None), abstention("en"))

    def test_answer_prompt_roundtrip(self):
        passages = [Passage(1, "a > b", "u1", "line one\nline two"), Passage(2, "c > d", "u2", "other text")]
        msgs = answer_messages("What is X?", passages, "es")
        self.assertIn("Spanish", msgs[0]["content"])
        self.assertIn(NO_ANSWER, msgs[0]["content"])
        question, parsed = parse_answer_prompt(msgs[-1]["content"])
        self.assertEqual(question, "What is X?")
        self.assertEqual([(p.n, p.title, p.text) for p in parsed],
                         [(1, "a > b", "line one\nline two"), (2, "c > d", "other text")])


class OllamaTests(unittest.TestCase):
    def test_payload_carries_every_sampling_parameter(self):
        seen = {}

        def fake_post(url, payload, **kw):
            seen.update(url=url, payload=payload, kw=kw)
            return {"message": {"content": "ok"}, "prompt_eval_count": 11, "eval_count": 3}

        llm = OllamaLLM("http://h:11434/", "qwen2.5:7b", num_ctx=4096, keep_alive="10m")
        with mock.patch("rowrag.llm.post_json", fake_post):
            out = llm.complete(MSGS, temperature=0.1, max_tokens=300, json_mode=True, seed=7)
        p = seen["payload"]
        self.assertEqual(seen["url"], "http://h:11434/api/chat")
        self.assertEqual(p["options"], {"temperature": 0.1, "num_predict": 300, "num_ctx": 4096, "seed": 7})
        self.assertEqual((p["format"], p["stream"], p["keep_alive"]), ("json", False, "10m"))
        self.assertEqual(seen["kw"]["retries"], 0, "a 10-minute generation must not be silently re-run")
        self.assertEqual((out.text, out.prompt_tokens, out.completion_tokens), ("ok", 11, 3))

    def test_think_is_sent_only_when_configured(self):
        seen = []

        def fake_post(url, payload, **kw):
            seen.append(payload)
            return {"message": {"content": "ok"}}

        with mock.patch("rowrag.llm.post_json", fake_post):
            OllamaLLM("http://h", "qwen3:8b").complete(MSGS)
            OllamaLLM("http://h", "qwen3:8b", think=False).complete(MSGS)
        self.assertNotIn("think", seen[0])
        self.assertIs(seen[1]["think"], False)
        self.assertEqual([_parse_think(v) for v in ("", "false", "ON", "high")], [None, False, True, "high"])

    def test_streaming_collects_tokens_and_usage(self):
        lines = [json.dumps({"message": {"content": "Hel"}, "done": False}),
                 json.dumps({"message": {"content": "lo"}, "done": False}),
                 json.dumps({"message": {"content": ""}, "done": True, "prompt_eval_count": 5, "eval_count": 2})]
        got = []
        with mock.patch("rowrag.llm.post_lines", lambda *a, **k: iter(lines)):
            out = OllamaLLM("http://h", "m").complete(MSGS, on_token=got.append)
        self.assertEqual(got, ["Hel", "lo"])
        self.assertEqual((out.text, out.prompt_tokens, out.completion_tokens), ("Hello", 5, 2))

    def test_stream_error_line_raises(self):
        with mock.patch("rowrag.llm.post_lines", lambda *a, **k: iter([json.dumps({"error": "boom"})])):
            with self.assertRaisesRegex(BackendError, "boom"):
                OllamaLLM("http://h", "m").complete(MSGS, on_token=lambda t: None)

    def test_errors_explain_how_to_fix_them(self):
        llm = OllamaLLM("http://h:1", "qwen2.5:7b")
        with mock.patch("rowrag.llm.post_json", mock.Mock(side_effect=HttpError(0, "u", "refused"))):
            with self.assertRaisesRegex(BackendError, "ollama serve"):
                llm.complete(MSGS)
        with mock.patch("rowrag.llm.post_json", mock.Mock(side_effect=HttpError(404, "u", "no model"))):
            with self.assertRaisesRegex(BackendError, "ollama pull qwen2.5:7b"):
                llm.complete(MSGS)


class OpenAITests(unittest.TestCase):
    def test_payload_and_usage(self):
        seen = {}

        def fake_post(url, payload, **kw):
            seen.update(url=url, payload=payload, headers=kw["headers"])
            return {"choices": [{"message": {"content": "hi"}}], "usage": {"prompt_tokens": 4, "completion_tokens": 1}}

        llm = OpenAICompatLLM("http://x/v1/", "KEY", "m")
        with mock.patch("rowrag.llm.post_json", fake_post):
            out = llm.complete(MSGS, temperature=0.0, max_tokens=50, json_mode=True, seed=3)
        self.assertEqual(seen["url"], "http://x/v1/chat/completions")
        self.assertEqual(seen["headers"], {"Authorization": "Bearer KEY"})
        self.assertEqual(seen["payload"]["response_format"], {"type": "json_object"})
        self.assertEqual((out.text, out.prompt_tokens, out.completion_tokens), ("hi", 4, 1))

    def test_server_without_json_mode_is_retried_without_it(self):
        payloads = []

        def fake_post(url, payload, **kw):
            payloads.append(dict(payload))
            if "response_format" in payload:
                raise HttpError(400, url, "response_format unsupported")
            return {"choices": [{"message": {"content": "{}"}}]}

        with mock.patch("rowrag.llm.post_json", fake_post):
            out = OpenAICompatLLM("http://x", "", "m").complete(MSGS, json_mode=True)
        self.assertEqual(out.text, "{}")
        self.assertEqual(len(payloads), 2)
        self.assertNotIn("response_format", payloads[1])

    def test_sse_streaming(self):
        lines = ['data: ' + json.dumps({"choices": [{"delta": {"role": "assistant"}}]}),
                 'data: ' + json.dumps({"choices": [{"delta": {"content": "A"}}]}),
                 ': keep-alive',
                 'data: ' + json.dumps({"choices": [{"delta": {"content": "B"}}]}),
                 'data: [DONE]']
        got = []
        with mock.patch("rowrag.llm.post_lines", lambda *a, **k: iter(lines)):
            out = OpenAICompatLLM("http://x", "", "m").complete(MSGS, on_token=got.append)
        self.assertEqual((out.text, got), ("AB", ["A", "B"]))

    def test_http_failure_becomes_backend_error(self):
        with mock.patch("rowrag.llm.post_json", mock.Mock(side_effect=HttpError(401, "u", "bad key"))):
            with self.assertRaisesRegex(BackendError, "401"):
                OpenAICompatLLM("http://x", "", "m").complete(MSGS)


class ExtractiveTests(unittest.TestCase):
    PASSAGES = [
        Passage(1, "acme > Config > Options", "", "Columns: Option, Default, Description.\n"
                "Row 1 -> Option: timeout; Default: 30; Description: Request timeout in seconds.\n"
                "Row 2 -> Option: max_connections; Default: 1024; Description: Maximum number of concurrent connections."),
        Passage(2, "acme > Install", "", "Acme Gateway runs on Linux, macOS and Windows."),
    ]

    def test_answers_with_cited_best_lines(self):
        out = extractive_answer("What is the default of max_connections?", self.PASSAGES)
        self.assertIn("max_connections", out)
        self.assertTrue(out.rstrip().endswith("[1]"))
        self.assertNotIn("Columns:", out)

    def test_abstains_when_nothing_matches(self):
        self.assertEqual(extractive_answer("How do I bake bread?", self.PASSAGES), NO_ANSWER)
        self.assertEqual(extractive_answer("the of and", self.PASSAGES), NO_ANSWER)

    def test_only_the_answer_task_is_served(self):
        llm = ExtractiveLLM()
        self.assertEqual(llm.complete(MSGS, task="rerank").text, "")
        msgs = answer_messages("On which operating systems does Acme Gateway run?", self.PASSAGES, "en")
        got = []
        out = llm.complete(msgs, task="answer", on_token=got.append)
        self.assertIn("Linux", out.text)
        self.assertEqual("".join(got), out.text)


class ScriptedTests(unittest.TestCase):
    def test_values_exceptions_callables_and_sequences(self):
        llm = ScriptedLLM({"a": "x", "b": BackendError("down"), "c": lambda m: m[0]["content"].upper(),
                           "d": ["first", "second"]})
        self.assertEqual(llm.complete(MSGS, task="a").text, "x")
        with self.assertRaises(BackendError):
            llm.complete(MSGS, task="b")
        self.assertEqual(llm.complete(MSGS, task="c").text, "HI")
        self.assertEqual([llm.complete(MSGS, task="d").text for _ in range(3)], ["first", "second", "second"])
        with self.assertRaises(BackendError):
            llm.complete(MSGS, task="unscripted")
        self.assertEqual(llm.tasks(), ["a", "b", "c", "d", "d", "d", "unscripted"])


class FactoryTests(unittest.TestCase):
    def test_make_llm(self):
        self.assertIsInstance(make_llm(Settings(llm_backend="extractive")), ExtractiveLLM)
        self.assertIsInstance(make_llm(Settings(llm_backend="ollama")), OllamaLLM)
        with self.assertRaises(ValueError):
            make_llm(Settings(llm_backend="openai"))
        with self.assertRaises(ValueError):
            make_llm(Settings(llm_backend="nope"))


if __name__ == "__main__":
    unittest.main()

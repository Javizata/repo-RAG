import pathlib
import re
import tempfile
import unittest
from dataclasses import fields

from rowrag.config import Settings, load_dotenv

SRC = pathlib.Path(__file__).resolve().parents[1] / "src" / "rowrag"


class SettingsTests(unittest.TestCase):
    def test_environment_overrides_with_coercion(self):
        s = Settings.from_env(env={"ROWRAG_TEMPERATURE": "0.3", "ROWRAG_TRANSLATE": "false", "ROWRAG_POOL_MAX": "25",
                                   "LLM_MODEL": "llama3.1:8b", "OLLAMA_HOST": "http://box:11434"}, dotenv=None)
        self.assertEqual((s.temperature, s.translate, s.pool_max), (0.3, False, 25))
        self.assertEqual((s.llm_model, s.ollama_host), ("llama3.1:8b", "http://box:11434"))

    def test_prefixed_name_wins_over_the_alias_and_empty_values_are_ignored(self):
        s = Settings.from_env(env={"ROWRAG_LLM_MODEL": "a", "LLM_MODEL": "b", "EMBED_MODEL": ""}, dotenv=None)
        self.assertEqual(s.llm_model, "a")
        self.assertEqual(s.embed_model, Settings().embed_model)

    def test_dotenv_is_read_but_the_real_environment_wins(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / ".env"
            path.write_text('# comment\n\nLLM_MODEL="from-file"\nEMBED_MODEL=\'nomic\'\nROWRAG_SEED=11\nnot a pair\n',
                            encoding="utf-8")
            self.assertEqual(load_dotenv(str(path)), {"LLM_MODEL": "from-file", "EMBED_MODEL": "nomic", "ROWRAG_SEED": "11"})
            s = Settings.from_env(env={"LLM_MODEL": "from-env"}, dotenv=str(path))
            self.assertEqual((s.llm_model, s.embed_model, s.seed), ("from-env", "nomic", 11))

    def test_no_dead_configuration(self):
        """Every setting must be read somewhere: a knob that changes nothing is a lie in the documentation."""
        sources = "\n".join(p.read_text(encoding="utf-8") for p in SRC.rglob("*.py") if p.name != "config.py")
        unused = [f.name for f in fields(Settings) if not re.search(rf"\b{f.name}\b", sources)]
        self.assertEqual(unused, [])


if __name__ == "__main__":
    unittest.main()

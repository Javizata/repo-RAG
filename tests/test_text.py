import unittest

from rowrag.text import detect_language, fold, stem, tokenize


class TextTests(unittest.TestCase):
    def test_fold_strips_accents(self):
        self.assertEqual(fold("Versión ÑANDÚ"), "version nandu")

    def test_accented_words_are_not_split(self):
        # the original regex-based tokenizer turned "versión" into ["versi", "n"]
        self.assertEqual(tokenize("versión"), tokenize("version"))
        self.assertNotIn("n", tokenize("información de la versión"))

    def test_plural_and_silent_e_fold_to_the_same_stem(self):
        pairs = [("release", "releases"), ("cache", "caches"), ("size", "sizes"), ("box", "boxes"),
                 ("query", "queries"), ("gpu", "gpus"), ("value", "values"), ("status", "statuses"),
                 ("class", "classes"), ("table", "tables"), ("case", "cases")]
        for singular, plural in pairs:
            self.assertEqual(stem(singular), stem(plural), (singular, plural))

    def test_identifiers_are_kept_whole_and_split(self):
        tokens = tokenize("Set OLLAMA_HOST or num_ctx; see v0.5.0 and keepAlive")
        for expected in ("ollama_host", "num_ctx", "v0.5.0", "ollama", "host", "num", "ctx", "keep"):
            self.assertIn(expected, tokens)

    def test_language_detection(self):
        cases = {
            "What is the default value of num_ctx?": "en",
            "¿Cuál es el valor por defecto de num_ctx?": "es",
            "Quelle est la valeur par défaut de temperature ?": "fr",
            "Qual é o valor padrão de temperature?": "pt",
            "como puedo cambiar el puerto": "es",
            "how can I change the port": "en",
        }
        for text, expected in cases.items():
            self.assertEqual(detect_language(text), expected, text)

    def test_ambiguous_or_short_text_is_not_forced(self):
        self.assertIsNone(detect_language("num_ctx"))
        self.assertIsNone(detect_language("xqz"))


if __name__ == "__main__":
    unittest.main()

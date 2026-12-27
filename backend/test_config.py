"""Offline configuration and startup-wiring regression tests."""
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError
from config import Settings

KEYS = set(Settings.model_fields)


class ConfigTests(unittest.TestCase):
    def test_defaults(self):
        with patch.dict(os.environ, {}, clear=True):
            s = Settings.from_env()
        self.assertEqual(s.OLLAMA_URL, "http://localhost:11434")
        self.assertEqual(s.MODEL_NAME, "llama3.2:1b")
        self.assertEqual(s.MAX_RESULTS, 3)
        self.assertAlmostEqual(s.CONFIDENCE_THRESHOLD, 0.55)
        self.assertFalse(s.DEBUG)
        self.assertEqual(s.CHROMA_PATH.name, "chroma_data")

    def test_overrides_and_types(self):
        overrides = {"OLLAMA_URL": "http://ollama:11434/", "MODEL_NAME": "llama3.2:config-test",
                     "CHROMA_PATH": "/app/chroma_data/second", "MAX_RESULTS": "5",
                     "CONFIDENCE_THRESHOLD": "0.7", "DEBUG": "true",
                     "EMBEDDING_MODEL": "example-model"}
        with patch.dict(os.environ, overrides, clear=True):
            s = Settings.from_env()
        self.assertEqual(s.OLLAMA_URL, "http://ollama:11434")
        self.assertEqual(s.MODEL_NAME, overrides["MODEL_NAME"])
        self.assertEqual(s.CHROMA_PATH, Path(overrides["CHROMA_PATH"]).resolve())
        self.assertEqual(s.MAX_RESULTS, 5)
        self.assertAlmostEqual(s.CONFIDENCE_THRESHOLD, 0.7)
        self.assertTrue(s.DEBUG)
        self.assertEqual(s.EMBEDDING_MODEL, "example-model")

    def test_false_boolean(self):
        with patch.dict(os.environ, {"DEBUG": "false"}, clear=True):
            self.assertFalse(Settings.from_env().DEBUG)

    def test_invalid_config_fails_fast(self):
        for key, value in [("MAX_RESULTS", "0"), ("MAX_RESULTS", "11"),
                           ("MAX_RESULTS", "abc"), ("CONFIDENCE_THRESHOLD", "0"),
                           ("CONFIDENCE_THRESHOLD", "nan"), ("CONFIDENCE_THRESHOLD", "2.1"),
                           ("DEBUG", "maybe"), ("MODEL_NAME", " "), ("CHROMA_PATH", ""),
                           ("OLLAMA_URL", "invalid"), ("OLLAMA_URL", "http://user:pass@host")]:
            with self.subTest(key=key, value=value):
                with patch.dict(os.environ, {key: value}, clear=True):
                    with self.assertRaises(ValidationError):
                        Settings.from_env()

    def test_fresh_process_wires_settings_to_rag_and_api(self):
        env = {k: v for k, v in os.environ.items() if k not in KEYS}
        env.update(OLLAMA_URL="http://ollama:11434", MODEL_NAME="llama3.2:config-test",
                   MAX_RESULTS="5", CONFIDENCE_THRESHOLD="0.7", DEBUG="true",
                   CHROMA_PATH="/app/chroma_data/config-test")
        script = """
import json, logging
from unittest.mock import Mock
import rag, main
from schemas import AskRequest
q = AskRequest(question="Test")
http = Mock()
http.get.return_value.json.return_value = {"models": [{"name": rag.OLLAMA_MODEL}]}
http.post.return_value.json.return_value = {"message": {"content": "test [S1]"}}
rag.check_ollama(http)
rag.generate(http, "Test", [{"source":"test.txt","text":"Test"}])
print(json.dumps({"model":rag.OLLAMA_MODEL,"url":http.get.call_args.args[0],
 "chat_url":http.post.call_args.args[0],
 "payload_model":http.post.call_args.kwargs["json"]["model"],
 "n_results":q.n_results,"distance":q.max_distance,"db":str(main.RAGService().db_path),
 "debug":main.logger.isEnabledFor(logging.DEBUG),
 "explicit_override":AskRequest(question="Test", n_results=2, max_distance=0.4).n_results}))
"""
        output = subprocess.check_output([sys.executable, "-c", script], env=env,
                                         cwd=Path(__file__).resolve().parent, text=True)
        result = json.loads(output)
        self.assertEqual(result["model"], "llama3.2:config-test")
        self.assertEqual(result["payload_model"], result["model"])
        self.assertEqual(result["url"], "http://ollama:11434/api/tags")
        self.assertEqual(result["chat_url"], "http://ollama:11434/api/chat")
        self.assertEqual(result["n_results"], 5)
        self.assertEqual(result["distance"], 0.7)
        self.assertEqual(result["db"], str(Path("/app/chroma_data/config-test").resolve()))
        self.assertTrue(result["debug"])
        self.assertEqual(result["explicit_override"], 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)

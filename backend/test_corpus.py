"""Offline checks for the final project corpus and ingestion metadata."""
import unittest
from pathlib import Path

from rag import load_chunks, collection_name

DOCS = Path(__file__).resolve().parent / "docs"


class CorpusTests(unittest.TestCase):
    def test_corpus_size(self):
        files = list(DOCS.glob("*.txt"))
        self.assertGreaterEqual(len(files), 5)
        self.assertGreaterEqual(sum(len(p.read_text().split()) for p in files), 4000)

    def test_chunks_preserve_unique_source_metadata(self):
        chunks = load_chunks(DOCS)
        self.assertEqual(len({c["id"] for c in chunks}), len(chunks))
        self.assertEqual({c["source"] for c in chunks}, {p.name for p in DOCS.glob("*.txt")})
        for chunk in chunks:
            self.assertEqual(chunk["id"], f"{chunk['source']}:{chunk['chunk_index']}")
            self.assertGreater(chunk["chunk_index"], 0)
            self.assertTrue(chunk["text"].strip())
            self.assertLessEqual(len(chunk["text"].split()), 120)

    def test_fingerprint_changes_with_content(self):
        chunks = load_chunks(DOCS)
        changed = [dict(c) for c in chunks]
        changed[0]["text"] += " Additional note."
        self.assertNotEqual(collection_name(chunks), collection_name(changed))


if __name__ == "__main__":
    unittest.main(verbosity=2)

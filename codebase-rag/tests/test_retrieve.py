import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from app.retrieve import search


class SearchTests(unittest.TestCase):
    def test_dense_mode_falls_back_to_bm25_when_embeddings_are_unavailable(self):
        index = SimpleNamespace(
            bm25=SimpleNamespace(get_scores=Mock(return_value=np.array([1.0]))),
            emb=None,
            tokens=[["needle", "answer"]],
            chunks=[{"path": "src/example.py", "text": "needle answer"}],
        )

        with patch.dict(os.environ, {"RERANK": "0"}):
            hits, confident = search(index, "needle", mode="dense")

        self.assertEqual(len(hits), 1)
        self.assertTrue(confident)


if __name__ == "__main__":
    unittest.main()

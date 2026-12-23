import unittest

from app.chunker import _chunk_python


class ChunkPythonTests(unittest.TestCase):
    def test_indexes_module_level_code_after_first_window(self):
        lines = [f"SETTING_{i} = {i}" for i in range(130)]
        chunks = _chunk_python("config.py", "\n".join(lines), lines)

        self.assertTrue(any("SETTING_129" in chunk["text"] for chunk in chunks))


if __name__ == "__main__":
    unittest.main()

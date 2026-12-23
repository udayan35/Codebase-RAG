import json
import os
import tempfile
import unittest

from app.index import Index, build_project_overview


class ProjectOverviewTests(unittest.TestCase):
    def test_overview_includes_readme_structure_and_symbols_without_environment_files(self):
        with tempfile.TemporaryDirectory() as root:
            with open(os.path.join(root, "README.md"), "w", encoding="utf-8") as readme:
                readme.write("# Sample project\nA small API.")
            chunks = [
                {"path": "README.md", "symbol": "", "text": "readme"},
                {"path": "app/main.py", "symbol": "create_app", "text": "def create_app(): pass"},
                {"path": "app/main.py", "symbol": "main", "text": "def main(): pass"},
                {"path": ".env", "symbol": "", "text": "SECRET=value"},
            ]

            overview = build_project_overview(root, chunks)

            self.assertIn("A small API.", overview)
            self.assertIn("app/: 1 indexed files", overview)
            self.assertIn("create_app, main", overview)
            self.assertNotIn("SECRET", overview)

    def test_old_saved_index_gets_an_overview_when_loaded(self):
        with tempfile.TemporaryDirectory() as root:
            chunks = [{"path": "src/app.py", "symbol": "run", "text": "def run(): pass"}]
            with open(os.path.join(root, "chunks.json"), "w", encoding="utf-8") as chunks_file:
                json.dump(chunks, chunks_file)

            loaded = Index.load(root)

            self.assertIn("src/app.py", loaded.overview)
            self.assertTrue(os.path.exists(os.path.join(root, "overview.txt")))


if __name__ == "__main__":
    unittest.main()

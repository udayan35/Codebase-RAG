import unittest

from app.llm import CONTEXT_CHAR_LIMIT, _build_context


class LlmContextTests(unittest.TestCase):
    def test_overview_context_stays_below_groq_request_budget(self):
        overview = "\n".join([
            "Repository file map:",
            "- src/: 20 indexed files",
            "Project documentation (README.md):",
            "Project summary. " * 1000,
            "Indexed source files and symbols:",
            "- src/main.py - symbols: main, create_app",
            "Project configuration:",
            "- requirements.txt",
        ])
        hits = [{"text": f"def function_{i}():\n" + ("    return 'source context'\n" * 1000)} for i in range(10)]

        context = _build_context(hits, overview)

        self.assertLessEqual(len(context), CONTEXT_CHAR_LIMIT)
        self.assertIn("Project summary.", context)
        self.assertIn("src/main.py", context)
        self.assertIn("[10]", context)
        self.assertIn("excerpt shortened", context)


if __name__ == "__main__":
    unittest.main()

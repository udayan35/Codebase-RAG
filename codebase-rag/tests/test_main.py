import os
import unittest
from unittest.mock import patch

os.environ["EMBED_MODEL"] = "none"

from app import main
from app.main import AskReq


class AskTests(unittest.TestCase):
    def test_health_endpoint_reports_ok(self):
        response = main.health()
        self.assertEqual(response, {"status": "ok"})

    def test_request_flow_questions_use_static_trace_tool(self):
        hits = [{
            "path": "app.py", "start": 1, "end": 3,
            "symbol": "endpoint", "text": "return service()",
        }]
        with patch("app.main._load", return_value=type("IndexStub", (), {"overview": ""})()), \
                patch("app.main.explain_request_flow", return_value=(hits, True)) as trace, \
                patch("app.main.llm.answer", return_value="Endpoint calls service.") as answer:
            result = main.ask(AskReq(
                repo="example",
                question="Trace the request flow for POST /run",
            ))

        trace.assert_called_once()
        self.assertTrue(answer.call_args.kwargs["flow"])
        self.assertEqual(result["citations"][0]["symbol"], "endpoint")

    def test_low_confidence_hits_are_still_sent_to_groq(self):
        hits = [{"path": "src/example.py", "start": 1, "end": 1, "symbol": "example", "text": "context"}]
        with patch("app.main._load"), \
                patch("app.main.retrieve_context", return_value=(hits, False, False)), \
                patch("app.main.llm.answer", return_value="Answer from retrieved context.") as answer:
            result = main.ask(AskReq(repo="example", question="question"))

        answer.assert_called_once()
        self.assertEqual(result["answer"], "Answer from retrieved context.")
        self.assertFalse(result["confident"])

    def test_auto_scope_detects_project_overview_questions(self):
        self.assertTrue(main._is_overview_question("Explain the architecture of this project"))
        self.assertTrue(main._is_overview_question("What are the main components?"))
        self.assertTrue(main._is_overview_question("What are the major functionalities?"))
        self.assertFalse(main._is_overview_question("Where is the retry count configured?"))

    def test_overview_scope_includes_project_map_and_diverse_citations(self):
        hits = [
            {"path": "app/main.py", "start": 1, "end": 4, "symbol": "ask", "text": "API flow"},
            {"path": "app/llm.py", "start": 1, "end": 4, "symbol": "answer", "text": "LLM flow"},
            {"path": "app/main.py", "start": 5, "end": 8, "symbol": "index", "text": "Index flow"},
        ]
        with patch("app.main._load", return_value=type("IndexStub", (), {"overview": "Project map"})()), \
                patch("app.main.retrieve_context", return_value=(hits, True, True)), \
                patch("app.main.llm.answer", return_value="Overview answer.") as answer:
            result = main.ask(AskReq(repo="example", question="Explain it", scope="overview"))

        self.assertEqual(answer.call_args.kwargs["overview"], "Project map")
        paths = [citation["path"] for citation in result["citations"]]
        self.assertEqual(paths[:2], ["app/main.py", "app/llm.py"])
        self.assertTrue(result["overview"])

    def test_overview_falls_back_to_representative_chunks_if_search_has_no_hits(self):
        index = type("IndexStub", (), {
            "overview": "Project map",
            "chunks": [
                {"path": "app/main.py", "symbol": "ask", "start": 10, "end": 20, "text": "API"},
                {"path": "README.md", "symbol": "", "start": 1, "end": 5, "text": "Project"},
            ],
        })()
        with patch("app.main._load", return_value=index), \
                patch("app.main.retrieve_context", return_value=([index.chunks[1], index.chunks[0]], False, True)), \
                patch("app.main.llm.answer", return_value="Overview answer."):
            result = main.ask(AskReq(repo="example", question="Explain it", scope="overview"))

        self.assertEqual(result["citations"][0]["path"], "README.md")
        self.assertEqual(len(result["citations"]), 2)


if __name__ == "__main__":
    unittest.main()

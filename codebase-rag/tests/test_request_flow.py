import unittest

from app.index import Index
from app.request_flow import _is_entrypoint, explain_request_flow, is_request_flow_question


class RequestFlowTests(unittest.TestCase):
    def test_detects_request_flow_questions(self):
        self.assertTrue(is_request_flow_question("Explain the request flow"))
        self.assertTrue(is_request_flow_question("Trace a request from endpoint to response"))
        self.assertFalse(is_request_flow_question("Where is the retry count configured?"))

    def test_route_detection_ignores_route_text_inside_strings(self):
        source_example = {
            "lang": "python",
            "text": '# example.py:1-1 module\nROUTE = \'@app.post("/fake")\'',
        }
        real_route = {
            "lang": "python",
            "text": '# app.py:1-3 endpoint\n@app.post("/run")\ndef endpoint():\n    return service()',
        }

        self.assertFalse(_is_entrypoint(source_example))
        self.assertTrue(_is_entrypoint(real_route))

    def test_traces_python_calls_from_route_to_callees(self):
        chunks = [
            {
                "path": "app.py", "lang": "python", "start": 1, "end": 3,
                "symbol": "endpoint",
                "text": '# app.py:1-3 endpoint\n@app.post("/run")\ndef endpoint():\n    return service()',
            },
            {
                "path": "service.py", "lang": "python", "start": 1, "end": 2,
                "symbol": "service",
                "text": "# service.py:1-2 service\ndef service():\n    return load_data()",
            },
            {
                "path": "storage.py", "lang": "python", "start": 1, "end": 2,
                "symbol": "load_data",
                "text": "# storage.py:1-2 load_data\ndef load_data():\n    return {'ok': True}",
            },
            {
                "path": "unused.py", "lang": "python", "start": 1, "end": 2,
                "symbol": "unrelated",
                "text": "# unused.py:1-2 unrelated\ndef unrelated():\n    return 0",
            },
        ]
        index = Index(chunks)

        hits, _ = explain_request_flow(index, "Trace request flow for POST /run", "bm25")

        self.assertEqual([hit["symbol"] for hit in hits[:3]], ["endpoint", "service", "load_data"])
        self.assertEqual([hit["path"] for hit in hits[:3]], ["app.py", "service.py", "storage.py"])


if __name__ == "__main__":
    unittest.main()

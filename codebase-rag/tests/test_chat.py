import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.chat_graph import _is_followup, build_chat_graph
from app.chat_store import ConversationStore
from fastapi.testclient import TestClient

os.environ["EMBED_MODEL"] = "none"

from app import main


class ConversationStoreTests(unittest.TestCase):
    def test_conversations_and_citations_persist_across_store_instances(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "conversations.sqlite3")
            store = ConversationStore(path)
            conversation = store.create("owner__repo")
            store.add_message(conversation["id"], "user", "Where are retries configured?")
            citation = {"path": "src/retry.py", "start": 2, "end": 5, "text": "retry"}
            store.add_message(
                conversation["id"], "assistant", "In the retry module.",
                citations=[citation], confident=True,
            )

            restored = ConversationStore(path)

            self.assertEqual(restored.get(conversation["id"])["repo"], "owner__repo")
            self.assertEqual(restored.messages(conversation["id"])[1]["citations"], [citation])
            self.assertEqual(restored.list("owner__repo")[0]["title"], "Where are retries configured?")


class ChatGraphTests(unittest.TestCase):
    def test_request_flow_uses_trace_tool_and_flow_prompt(self):
        with tempfile.TemporaryDirectory() as root:
            store = ConversationStore(os.path.join(root, "chats.sqlite3"))
            conversation = store.create("owner__repo")
            store.add_message(conversation["id"], "user", "Trace the request flow for POST /run")
            graph = build_chat_graph(
                lambda repo: SimpleNamespace(overview="", chunks=[]),
                None,
                store,
            )
            hit = {
                "path": "app.py", "start": 1, "end": 3,
                "symbol": "endpoint", "text": "return service()",
            }
            with patch("app.chat_graph.explain_request_flow", return_value=([hit], True)) as trace, \
                    patch("app.chat_graph.llm.answer", return_value="Endpoint calls service.") as answer:
                graph.invoke({
                    "conversation_id": conversation["id"],
                    "question": "Trace the request flow for POST /run",
                    "mode": "hybrid",
                    "scope": "auto",
                })

            trace.assert_called_once()
            self.assertTrue(answer.call_args.kwargs["flow"])

    def test_followup_is_rewritten_retrieved_answered_and_saved(self):
        self.assertTrue(_is_followup("What happens if they all fail?"))
        self.assertTrue(_is_followup("What does this do?"))
        self.assertFalse(_is_followup("What does this project do?"))
        with tempfile.TemporaryDirectory() as root:
            store = ConversationStore(os.path.join(root, "chats.sqlite3"))
            conversation = store.create("owner__repo")
            store.add_message(conversation["id"], "user", "Where are retries configured?")
            store.add_message(conversation["id"], "assistant", "They are configured on the adapter.")
            store.add_message(conversation["id"], "user", "What happens if they all fail?")
            graph = build_chat_graph(
                lambda repo: SimpleNamespace(overview="", chunks=[]),
                None,
                store,
            )
            hit = {
                "path": "src/retry.py", "start": 1, "end": 4,
                "symbol": "send", "text": "Retries are exhausted.",
            }
            with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}), \
                    patch("app.chat_graph.llm.rewrite_followup", return_value="what happens when configured retries are exhausted") as rewrite, \
                    patch("app.chat_graph.retrieve_context", return_value=([hit], True, False)) as retrieve, \
                    patch("app.chat_graph.llm.answer", return_value="The request fails.") as answer:
                result = graph.invoke({
                    "conversation_id": conversation["id"],
                    "question": "What happens if they all fail?",
                    "mode": "hybrid",
                    "scope": "auto",
                })

            rewrite.assert_called_once()
            self.assertIn("configured retries are exhausted", retrieve.call_args.args[1])
            self.assertEqual(answer.call_args.kwargs["history"][-1]["role"], "assistant")
            self.assertEqual(result["answer"], "The request fails.")
            messages = store.messages(conversation["id"])
            self.assertEqual(messages[-1]["role"], "assistant")
            self.assertEqual(messages[-1]["content"], "The request fails.")

    def test_followup_without_groq_uses_previous_user_question_for_search(self):
        with tempfile.TemporaryDirectory() as root:
            store = ConversationStore(os.path.join(root, "chats.sqlite3"))
            conversation = store.create("owner__repo")
            store.add_message(conversation["id"], "user", "Where are retries configured?")
            store.add_message(conversation["id"], "assistant", "On the HTTP adapter.")
            store.add_message(conversation["id"], "user", "What happens if they fail?")
            graph = build_chat_graph(
                lambda repo: SimpleNamespace(overview="", chunks=[]),
                None,
                store,
            )
            hit = {
                "path": "src/retry.py", "start": 1, "end": 4,
                "symbol": "send", "text": "Retries are exhausted.",
            }
            with patch.dict(os.environ, {"GROQ_API_KEY": ""}), \
                    patch("app.chat_graph.retrieve_context", return_value=([hit], True, False)) as retrieve, \
                    patch("app.chat_graph.llm.answer", return_value="Retrieved source only."):
                graph.invoke({
                    "conversation_id": conversation["id"],
                    "question": "What happens if they fail?",
                    "mode": "hybrid",
                    "scope": "auto",
                })

            self.assertIn("Where are retries configured?", retrieve.call_args.args[1])
            self.assertIn("What happens if they fail?", retrieve.call_args.args[1])


class ChatApiTests(unittest.TestCase):
    def test_chat_endpoints_create_list_send_and_restore_conversation(self):
        with tempfile.TemporaryDirectory() as root:
            store = ConversationStore(os.path.join(root, "conversations.sqlite3"))
            response_data = {
                "answer": "The retries end in an error. [1]",
                "citations": [{"path": "src/retry.py", "start": 2, "end": 4, "symbol": "send", "text": "raise"}],
                "confident": True,
                "overview_mode": False,
            }
            with patch.object(main, "chat_store", store), \
                    patch.object(main, "_load", return_value=SimpleNamespace()), \
                    patch.object(main.chat_graph, "invoke", return_value=response_data):
                client = TestClient(main.app)
                created = client.post("/api/conversations", json={"repo": "owner__repo"})
                self.assertEqual(created.status_code, 200)
                conversation_id = created.json()["id"]

                sent = client.post(
                    f"/api/conversations/{conversation_id}/messages",
                    json={"question": "What happens if they fail?"},
                )
                restored = client.get(f"/api/conversations/{conversation_id}")
                listed = client.get("/api/conversations", params={"repo": "owner__repo"})

            self.assertEqual(sent.status_code, 200)
            self.assertEqual(sent.json()["answer"], response_data["answer"])
            self.assertEqual(restored.json()["messages"][0]["content"], "What happens if they fail?")
            self.assertEqual(listed.json()[0]["title"], "What happens if they fail?")


if __name__ == "__main__":
    unittest.main()

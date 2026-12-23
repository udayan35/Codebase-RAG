import os
import re
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from . import llm
from .qa import retrieve_context
from .request_flow import explain_request_flow, is_request_flow_question


class ChatState(TypedDict, total=False):
    conversation_id: str
    question: str
    mode: str
    scope: str
    repo: str
    history: list
    search_query: str
    overview: str
    hits: list
    confident: bool
    overview_mode: bool
    flow_requested: bool
    answer: str
    citations: list


FOLLOWUP_PATTERN = re.compile(
    r"\b(it|its|they|them|their|that|those|there|then|same|former|latter)\b"
    r"|\bthis\s+(?:one|case|approach|function|method|class|file|component|error)\b"
    r"|\bwhat does this do\b|what about|how about|tell me more|explain more|why is that"
    r"|\band\s+(?:what|how|why)\b",
    re.IGNORECASE,
)


def _is_followup(question):
    return bool(FOLLOWUP_PATTERN.search(question))


def build_chat_graph(index_loader, embedder, store):
    def load_history(state):
        conversation = store.get(state["conversation_id"])
        if not conversation:
            raise ValueError("Conversation no longer exists.")
        messages = store.messages(state["conversation_id"], limit=9)
        if messages and messages[-1]["role"] == "user" and messages[-1]["content"] == state["question"]:
            messages = messages[:-1]
        return {
            "repo": conversation["repo"],
            "history": messages[-8:],
        }

    def resolve_followup(state):
        question = state["question"]
        history = state.get("history", [])
        if not history or not _is_followup(question):
            return {"search_query": question}
        if os.getenv("GROQ_API_KEY"):
            query = llm.rewrite_followup(question, history)
        else:
            previous_user = next(
                (message["content"] for message in reversed(history) if message["role"] == "user"),
                "",
            )
            query = f"{previous_user}\n{question}".strip()
        return {"search_query": query}

    def retrieve(state):
        idx = index_loader(state["repo"])
        hits, confident, overview_mode = retrieve_context(
            idx, state["search_query"], state.get("mode", "hybrid"), embedder,
            scope=state.get("scope", "auto"),
        )
        return {
            "hits": hits,
            "confident": confident,
            "overview_mode": overview_mode,
            "overview": idx.overview if overview_mode else "",
        }

    def trace_request_flow(state):
        idx = index_loader(state["repo"])
        hits, confident = explain_request_flow(
            idx, state["search_query"], state.get("mode", "hybrid"), embedder,
        )
        return {
            "hits": hits,
            "confident": confident,
            "overview_mode": False,
            "overview": "",
            "flow_requested": True,
        }

    def route_question(state):
        return "trace_request_flow" if is_request_flow_question(state["question"]) else "retrieve"

    def generate_answer(state):
        hits = state.get("hits", [])
        cites = [{key: hit[key] for key in ("path", "start", "end", "symbol", "text")} for hit in hits]
        if not hits:
            return {
                "answer": "Not found in the indexed code.",
                "citations": cites,
            }
        text = llm.answer(
            state["question"], hits,
            overview=state.get("overview", ""),
            history=state.get("history", []),
            flow=state.get("flow_requested", False),
        )
        return {
            "answer": text or "(No GROQ_API_KEY set: showing retrieved code only.)",
            "citations": cites,
        }

    def save_answer(state):
        store.add_message(
            state["conversation_id"], "assistant", state["answer"],
            state.get("citations", []), state.get("confident", False),
        )
        return {}

    graph = StateGraph(ChatState)
    graph.add_node("load_history", load_history)
    graph.add_node("resolve_followup", resolve_followup)
    graph.add_node("retrieve", retrieve)
    graph.add_node("trace_request_flow", trace_request_flow)
    graph.add_node("generate_answer", generate_answer)
    graph.add_node("save_answer", save_answer)
    graph.add_edge(START, "load_history")
    graph.add_edge("load_history", "resolve_followup")
    graph.add_conditional_edges(
        "resolve_followup",
        route_question,
        {"trace_request_flow": "trace_request_flow", "retrieve": "retrieve"},
    )
    graph.add_edge("trace_request_flow", "generate_answer")
    graph.add_edge("retrieve", "generate_answer")
    graph.add_edge("generate_answer", "save_answer")
    graph.add_edge("save_answer", END)
    return graph.compile()

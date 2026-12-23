import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Literal

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import llm
from .chat_graph import build_chat_graph
from .chat_store import ConversationStore
from .index import Index, get_embedder
from .qa import is_overview_question as _is_overview_question, retrieve_context
from .request_flow import explain_request_flow, is_request_flow_question

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

DATA = os.getenv("DATA_DIR", "data")
GH = re.compile(r"^https://github\.com/([\w.-]+)/([\w.-]+?)(?:\.git)?/?$")
app = FastAPI(title="Codebase RAG")
os.makedirs(os.path.join(DATA, "repos"), exist_ok=True)
os.makedirs(os.path.join(DATA, "indexes"), exist_ok=True)
embedder = get_embedder()
chat_store = ConversationStore(os.path.join(DATA, "conversations.sqlite3"))
_cache = {}


class IndexReq(BaseModel):
    url: str


class AskReq(BaseModel):
    repo: str
    question: str
    k: int = 6
    mode: str = "hybrid"
    scope: Literal["auto", "overview", "focused"] = "auto"


class ConversationReq(BaseModel):
    repo: str


class ChatMessageReq(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    mode: Literal["hybrid", "bm25", "dense"] = "hybrid"
    scope: Literal["auto", "overview", "focused"] = "auto"


def _load(name):
    d = os.path.join(DATA, "indexes", name)
    if not re.fullmatch(r"[\w.-]+", name) or not os.path.isdir(d):
        raise HTTPException(404, "Repo not indexed.")
    if name not in _cache:
        _cache[name] = Index.load(d, os.path.join(DATA, "repos", name))
    return _cache[name]


chat_graph = build_chat_graph(_load, embedder, chat_store)


@app.get("/")
def home():
    return FileResponse(os.path.join(os.path.dirname(__file__), "..", "static", "index.html"))


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/repos")
def repos():
    d = os.path.join(DATA, "indexes")
    return sorted(os.listdir(d)) if os.path.isdir(d) else []


@app.post("/api/index")
def index_repo(req: IndexReq):
    m = GH.match(req.url.strip())
    if not m:
        raise HTTPException(400, "Use a public URL like https://github.com/owner/repo")
    name = f"{m[1]}__{m[2]}"
    dest = os.path.join(DATA, "repos", name)
    shutil.rmtree(dest, ignore_errors=True)
    r = subprocess.run(["git", "clone", "--depth", "1", req.url.strip(), dest], capture_output=True, text=True, timeout=120)
    if r.returncode:
        raise HTTPException(400, "Clone failed: " + r.stderr[-200:])
    try:
        idx = Index.build(dest, embedder)
    except ValueError as e:
        raise HTTPException(400, str(e))
    idx.save(os.path.join(DATA, "indexes", name))
    _cache[name] = idx
    return {"repo": name, "chunks": len(idx.chunks), "dense": idx.emb is not None,
            "overview": bool(idx.overview)}


@app.post("/api/ask")
def ask(req: AskReq):
    idx = _load(req.repo)
    flow = is_request_flow_question(req.question)
    if flow:
        hits, confident = explain_request_flow(idx, req.question, req.mode, embedder)
        overview_mode = False
    else:
        hits, confident, overview_mode = retrieve_context(
            idx, req.question, req.mode, embedder, req.k, req.scope,
        )
    cites = [{k: h[k] for k in ("path", "start", "end", "symbol", "text")} for h in hits]
    if not hits and not (overview_mode and idx.overview):
        return {"answer": "Not found in the indexed code.", "confident": False, "citations": cites}
    try:
        text = llm.answer(
            req.question, hits,
            overview=idx.overview if overview_mode else "",
            flow=flow,
        )
    except httpx.HTTPStatusError as e:
        detail = e.response.text[:500]
        raise HTTPException(502, f"Groq API returned HTTP {e.response.status_code}: {detail}") from e
    except httpx.RequestError as e:
        raise HTTPException(502, f"Could not reach Groq API: {e}") from e
    return {"answer": text or "(No GROQ_API_KEY set: showing retrieved code only.)",
            "confident": confident, "overview": overview_mode, "citations": cites}


@app.post("/api/conversations")
def create_conversation(req: ConversationReq):
    _load(req.repo)
    return chat_store.create(req.repo)


@app.get("/api/conversations")
def list_conversations(repo: str):
    _load(repo)
    return chat_store.list(repo)


@app.get("/api/conversations/{conversation_id}")
def get_conversation(conversation_id: str):
    conversation = chat_store.get(conversation_id)
    if not conversation:
        raise HTTPException(404, "Conversation not found.")
    conversation["messages"] = chat_store.messages(conversation_id)
    return conversation


@app.post("/api/conversations/{conversation_id}/messages")
def send_message(conversation_id: str, req: ChatMessageReq):
    conversation = chat_store.get(conversation_id)
    if not conversation:
        raise HTTPException(404, "Conversation not found.")
    chat_store.add_message(conversation_id, "user", req.question)
    try:
        result = chat_graph.invoke({
            "conversation_id": conversation_id,
            "question": req.question,
            "mode": req.mode,
            "scope": req.scope,
        })
    except httpx.HTTPStatusError as e:
        detail = e.response.text[:500]
        raise HTTPException(502, f"Groq API returned HTTP {e.response.status_code}: {detail}") from e
    except httpx.RequestError as e:
        raise HTTPException(502, f"Could not reach Groq API: {e}") from e
    return {
        "conversation_id": conversation_id,
        "repo": conversation["repo"],
        "answer": result["answer"],
        "citations": result.get("citations", []),
        "confident": result.get("confident", False),
        "overview": result.get("overview_mode", False),
    }

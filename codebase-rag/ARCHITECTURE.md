# Codebase RAG: Architecture and Improvement Guide

This guide covers repository indexing, local retrieval, Groq answer generation,
conversational chat, request-flow tracing, and the project's limitations. The diagrams
show the main components and the detailed path of a chat request.

## What the application does

The app is a retrieval-augmented question-answering tool for public source
repositories. It supports both one-shot questions and persistent conversations:

1. Clone and index a public GitHub repository.
2. Retrieve code chunks locally with BM25 and optional dense embeddings.
3. For request-flow questions, start at a likely route and follow a bounded set of
   statically discovered Python calls.
4. Generate a cited answer with Groq when configured; without a key, return retrieved
   evidence instead.
5. Save conversational turns and citations in SQLite.

Standalone questions normally use one Groq call. Follow-ups may use a short query
rewrite call before retrieval and answer generation. Chat is a fixed LangGraph workflow,
not an open-ended agent loop. A focused question with no retrieved chunks returns a
not-found response; overview mode can fall back to representative chunks from the index.

## High-level architecture

```mermaid
flowchart LR
    User[User] --> Browser[Browser UI]
    Browser --> API[FastAPI app]

    GitHub[Public GitHub repository] -->|POST /api/index| Clone[Shallow clone]
    Clone --> Chunker[Code-aware chunking]
    Chunker --> Build[Index builder]
    Build --> Chunks[Chunks with path and line metadata]
    Build --> Dense[Optional local embeddings]
    Build --> Map[Deterministic project map]
    Chunks --> SavedIndex[(chunks.json, overview.txt, optional emb.npy)]
    Dense --> SavedIndex
    Map --> SavedIndex
    SavedIndex --> Cache[Load chunks and build in-memory BM25 index]

    API -->|POST /api/ask| OneShot[One-shot question handler]
    API -->|Conversation endpoints| Graph[Bounded LangGraph chat]
    OneShot --> Route{Question intent}
    Graph --> Route
    Route -->|Request-flow question| FlowTool[Read-only flow tracer]
    Route -->|Other question| Retrieve[Focused or overview retrieval]
    FlowTool --> Search[BM25 and optional dense search]
    Search --> Retrieved[Ranked source chunks]
    Retrieved --> Expand[Follow bounded Python call links]
    Expand --> Context[Cited answer context]
    Retrieve --> Context
    Cache --> Search
    Cache --> Retrieve

    Context --> Key{Groq API key configured?}
    Key -->|Yes| Groq[Groq Chat Completions]
    Key -->|No| Local[Retrieval-only response]
    Groq --> Response[Answer and citations]
    Local --> Response
    Response --> Browser

    Graph <--> Chats[(SQLite conversation store)]
```

The one-shot `/api/ask` endpoint does not use LangGraph or save chat history. Chat
requests use LangGraph and persist messages in SQLite. Both paths share the repository
index and request-flow/retrieval behavior. Embeddings and reranking, when enabled, run
locally; Groq is used only for follow-up rewriting and answer generation.

## Detailed chat request

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant UI as Browser UI
    participant API as FastAPI
    participant DB as SQLite chat store
    participant LG as LangGraph workflow
    participant IDX as Cached repository index
    participant G as Groq API

    User->>UI: Ask question in conversation
    UI->>API: POST /api/conversations/{id}/messages
    API->>DB: Load conversation and save user message
    API->>LG: Invoke with conversation ID, question, mode, scope
    LG->>DB: Load recent prior messages

    alt Follow-up and Groq key configured
        LG->>G: Rewrite follow-up as standalone search query
        G-->>LG: Search query
    else Follow-up without Groq key
        LG->>LG: Combine previous user question with follow-up
    else Standalone question
        LG->>LG: Use question as search query
    end

    alt Request-flow question
        LG->>IDX: Search for relevant route/code chunks
        IDX-->>LG: Ranked candidate chunks
        LG->>LG: Follow bounded Python call links
    else Other question
        LG->>IDX: Retrieve focused or overview context
        IDX-->>LG: Ranked chunks and confidence heuristic
    end

    alt No source chunks found
        LG->>LG: Build not-found response
    else Groq key configured
        LG->>G: Generate answer from numbered context
        G-->>LG: Markdown answer with citations
    else Groq key not configured
        LG->>LG: Build retrieval-only response
    end

    LG->>DB: Save assistant answer, citations, confidence
    LG-->>API: Answer and citations
    API-->>UI: JSON response
    UI-->>User: Render answer and expandable sources
```

For `POST /api/ask`, FastAPI calls retrieval or the flow tracer directly, then returns
the answer; it skips the chat-history and SQLite-message steps shown above.

## Main components

| File | Responsibility |
| --- | --- |
| `app/main.py` | FastAPI application, `.env` loading, repository indexing and question endpoints |
| `app/chunker.py` | File selection, language-aware chunking, and identifier-aware tokenization |
| `app/index.py` | Project-map creation plus BM25 and optional embedding index construction, persistence, and loading |
| `app/retrieve.py` | BM25/dense retrieval, reciprocal-rank fusion, optional reranking, and confidence heuristic |
| `app/qa.py` | Overview-question detection and shared focused/overview retrieval |
| `app/request_flow.py` | Bounded request-flow detection and static Python call-chain expansion |
| `app/llm.py` | Groq Chat Completions request and context-only answer prompt |
| `app/chat_graph.py` | LangGraph nodes for history, follow-up resolution, retrieval or flow tracing, answer generation, and saving |
| `app/chat_store.py` | SQLite persistence for conversations and messages |
| `static/index.html` | Browser interface, safe Markdown answer rendering, and expandable source citations |
| `eval.py` | Recall-at-k evaluation for a labelled question set |
| `examples/eval_requests.json` | Example questions with expected relevant file paths |
| `tests/` | Focused regression tests for chunking, overview generation, and retrieval behavior |

## Request and data flow

### 1. Application startup

`app/main.py` loads the project-root `.env` file using `python-dotenv`. Existing
environment variables take precedence over values in `.env`. The application then:

- Reads `DATA_DIR`, defaulting to `data`.
- Attempts to initialize the local embedding model, by default
  `BAAI/bge-small-en-v1.5`.
- Creates a FastAPI app and an in-memory cache for indexes loaded by the current
  process.

If `sentence-transformers` is not installed or the embedding model cannot be loaded,
the app can run in BM25-only mode. The index endpoint reports whether dense vectors
were created.

### 2. Indexing a repository

The browser sends `POST /api/index` with a public GitHub URL. The endpoint validates
the URL, shallow-clones it, and saves the clone under:

```text
<DATA_DIR>/repos/<owner>__<repository>/
```

The indexer walks the repository and keeps recognized file extensions up to 200 KB.
It skips generated or dependency directories such as `.git`, `node_modules`, `venv`,
`.venv`, `dist`, and `build`.

Python files are parsed with the standard-library `ast` module. Functions and classes
are generally represented as chunks; oversized definitions are split into line
windows. Uncovered module-level code is also split into windows. Other supported
source, configuration, and documentation files are split into 60-line windows with
10 lines of overlap.

Each chunk records its relative path, language, start and end line, symbol (when
available), and text. Alongside chunks, indexing creates a bounded project map
deterministically from the README, indexed paths, chunk symbols, and selected
configuration files. The map is capped at 18,000 characters and does not call Groq.
The resulting index is saved under:

```text
<DATA_DIR>/indexes/<owner>__<repository>/
```

It contains `chunks.json`, a deterministic `overview.txt` project map, and, when dense
embeddings are enabled, `emb.npy`. The overview includes README content, a compact
directory/file inventory, discovered chunk symbols, and selected project configuration
files. It is generated locally without extra LLM calls. Older saved indexes get an
overview generated from their clone and stored chunks when loaded.

### 3. Retrieving context

`POST /api/ask` loads the saved index and retrieves up to `k` chunks (default 6):

- **BM25** ranks chunks using query terms and identifier-aware tokens. Names such as
  `verifyJWT` and `verify_jwt` are split into searchable parts.
- **Dense retrieval** compares locally generated normalized embeddings. It can find
  semantically related text even when the question and code use different words.
- **Hybrid retrieval** combines BM25 and dense rankings using reciprocal-rank fusion.
- **Optional reranking** can be enabled with `RERANK=1`; it uses a local
  `sentence-transformers` cross-encoder.

Dense embeddings and reranking do not call a paid embedding API. The models run
locally, although model files may need to be downloaded. If dense retrieval is
unavailable, the app uses BM25 rather than returning an empty result for dense mode.

The returned chunks are also converted into citation metadata: file path, line range,
symbol, and text. A confidence heuristic checks query-term coverage and, when
available, dense similarity. It is only a heuristic, not a calibrated probability.
When chunks exist but confidence is low, the app still asks Groq to answer from those
chunks and marks the result as low confidence. If focused retrieval returns no chunks,
the API returns “Not found in the indexed code.” Overview mode instead uses the
representative-chunk fallback described below when possible.

Question scope can be `auto`, `overview`, or `focused`. Auto detects common
architecture/project-level phrasing such as questions about the architecture, purpose,
features, components, or functionality. Overview mode searches with additional
project-structure terms, retrieves a larger candidate pool, then selects up to ten
chunks from diverse files. If search finds no chunks, it falls back to README and
representative module chunks. It supplies the saved project map to Groq alongside
numbered source chunks. Focused mode keeps the default six-chunk code-search context.
The UI exposes these choices as Auto, Overview, and Code detail.

Example request for a broad answer:

```json
{
  "repo": "owner__repository",
  "question": "Explain the architecture and major functionalities",
  "scope": "overview"
}
```

Omit `scope` or set it to `auto` to let the server choose. Set it to `focused` to
override broad-question detection. The response includes an `overview` flag,
`confident` heuristic, answer text, and citations. Confidence is not a guarantee of
correctness; check the cited source.

### 4. Answer generation with Groq

`app/llm.py` sends one request to Groq's OpenAI-compatible Chat Completions endpoint.
It includes:

- A system prompt requiring answers to use only retrieved chunks.
- Numbered context chunks.
- The user's question.

For project-overview questions, a separate prompt instructs the model to explain
purpose, components, responsibilities, and how they fit together. The project map is
for orientation; numbered source chunks are the evidence that should support claims.
The model is asked to cite chunks inline (for example, `[1]`) and mention file paths.
Both prompts request concise Markdown with a direct answer, appropriate headings or
lists, and inline code formatting for identifiers and paths.
To reduce Groq TPM-limit errors, the map excerpt is capped at 5,200 characters and the
combined map/source context at 12,000 characters; long source chunks are shortened in
the prompt when needed. The API still returns the complete retrieved chunk text in its
citation data.
The default model is `openai/gpt-oss-20b`; set `GROQ_MODEL` to another model enabled
for your Groq account if needed. No Anthropic or OpenAI answer-generation API is used.
Groq availability, usage limits, and pricing depend on the account and can change.

If `GROQ_API_KEY` is absent, the app skips generation and returns retrieved code only.
Groq HTTP and connection failures are returned as HTTP 502 errors instead of being
silently treated as successful answers.

The browser renders common Markdown elements—headings, paragraphs, lists, blockquotes,
inline and fenced code, and HTTP(S) links—using DOM text nodes rather than interpreting
the answer as raw HTML. Inline citations such as `[1]` link to the matching expandable
source chunk below the answer. Full source text remains available there even when the
prompt used a shortened excerpt.

## API endpoints

| Method and path | Purpose |
| --- | --- |
| `GET /` | Serve the browser interface |
| `GET /api/repos` | List indexed repository names |
| `POST /api/index` | Clone and index a public GitHub repository |
| `POST /api/ask` | Retrieve context and generate an answer |
| `POST /api/conversations` | Create a conversation associated with an indexed repository |
| `GET /api/conversations?repo=<name>` | List recent conversations for a repository |
| `GET /api/conversations/{id}` | Load a conversation and its messages |
| `POST /api/conversations/{id}/messages` | Add a user question and run the LangGraph workflow |

`POST /api/ask` accepts `repo`, `question`, optional `k` and `mode`, and optional
`scope` (`auto`, `overview`, or `focused`). `k` defaults to 6 for focused search;
overview mode selects up to 10 citations across files. The browser uses Auto by default
and provides suggestion prompts for architecture, components, and request-flow
questions.

Conversation messages use the same `mode` and `scope` fields. A conversation is bound
to the repository selected when it is created. Messages and citations are stored in
`<DATA_DIR>/conversations.sqlite3`; the latest eight prior messages are used for
follow-up interpretation and answer context. When a follow-up is detected, a short
Groq rewrite call turns it into a standalone retrieval query. Without a Groq key, the
search query combines the latest prior user question with the follow-up, and answers
remain retrieval-only.

### Request-flow tool

Questions such as “Explain the request flow” or “Trace a request from endpoint to
response” take a bounded path through `app/request_flow.py`. It searches the index for
likely entry points, prioritizes route handlers, and follows direct Python function
calls found in indexed chunks. The trace is capped at eight chunks and three call
levels; those ordered chunks become the answer context and citations. The same tool
serves both chat and the legacy `POST /api/ask` endpoint.

This is static, best-effort analysis: it does not execute repository code, resolve
dynamic dispatch, or guarantee runtime behavior. For non-Python code it returns
retrieval results without call-graph expansion. The answer prompt is instructed to
cite each step and disclose gaps rather than assume missing hops.

The app currently has no authentication or rate limiting. Conversation IDs are not an
authorization mechanism. Keep the app local or add user authentication and access
controls before exposing chat history or a paid API key publicly.

## Configuration and running

Copy `.env.example` to `.env`, then set the Groq key. Keep `.env` private; it is
excluded from Git and Docker build context.

```env
GROQ_API_KEY=your-groq-api-key
GROQ_MODEL=openai/gpt-oss-20b
```

Install the base dependencies and start the app:

```powershell
pip install -r requirements.txt
uvicorn app.main:app --reload
```

To enable semantic hybrid retrieval, install the optional local model dependency,
restart the app, then re-index repositories:

```powershell
pip install sentence-transformers
```

Without it, the app reports BM25-only indexing. Docker can read the key from the host
`.env` file:

```powershell
docker build -t codebase-rag .
docker run --env-file .env -p 8000:8000 codebase-rag
```

`DATA_DIR` changes the location used for both cloned repositories and saved indexes.
With the default `data` directory, previous data can be cleared by stopping the server
and removing `data\repos`, `data\indexes`, and `data\conversations.sqlite3`.

## Render deployment

`render.yaml` is stored under `codebase-rag/` in the repository. The Blueprint sets
the service root directory to `codebase-rag`, so Render finds the Dockerfile and app
files there. It checks `/api/health` and sets `DATA_DIR=/tmp/codebase-rag`. The Docker
startup command and container health check both use Render's `PORT` environment
variable; the server binds to `0.0.0.0`.

The Blueprint uses Render's Free compute plan. Its filesystem is ephemeral, so cloned
repositories, generated indexes, and the SQLite conversation database are lost when
the service spins down, restarts, or redeploys. This means a repository must be
re-indexed after those events. Free instances also have limited CPU and memory, so
dense embeddings and reranking are disabled and large repositories may not fit.

For persistent local data, use a paid Render web-service plan with a disk mounted at
`/data` and set `DATA_DIR=/data`. Render only preserves files written under the disk's
mount path; a disk-backed service is limited to one instance.

## Evaluation

Run the bundled evaluation against a local checkout:

```powershell
git clone --depth 1 https://github.com/psf/requests .\requests-eval
python eval.py .\requests-eval examples\eval_requests.json 5
```

The metric is **recall@k**: for each question, it checks whether at least one expected
file appears among the top `k` retrieved chunks. Paths are normalized across Windows
and POSIX separators. This measures file retrieval, not whether the generated answer
is factually correct or cites every claim. Add representative questions for your own
repositories before relying on the result.

In the BM25-only environment used during the recent changes, the bundled Requests
examples retrieved an expected file for 7 of 8 questions at `k=5` (recall@5 = 0.88).
This is a small benchmark and should not be read as a general accuracy guarantee.

Focused regression tests can be run with:

```powershell
python -m unittest discover -s tests
```

## Improvements made during development

1. **Groq-only answer generation and configuration**
   - Configured the app to load `GROQ_API_KEY` and `GROQ_MODEL` from `.env`.
   - Added an `.env.example` without credentials and ignore rules for `.env` and
     sensitive build context.
   - Set a Groq model default and updated the docs and no-key message to use Groq
     terminology.
   - Surfaced provider HTTP and network failures as explicit API errors.

2. **More complete indexing**
   - Expanded recognized extensions to include additional languages and configuration
     formats, such as C#, PHP, Ruby, Kotlin, HTML, CSS, JSON, YAML, TOML, and SQL.
   - Fixed Python chunking so module-level code after the first window is indexed too.

3. **More resilient retrieval and answer handling**
   - Added BM25 fallback when dense mode is selected but embeddings are unavailable.
   - Changed low-confidence handling so retrieved context can still be passed to Groq;
     the response remains marked as low confidence for the UI.

4. **More trustworthy validation**
   - Normalized file paths in the evaluator so Windows separators do not create false
     misses.
   - Added regression tests for late module-level code, low-confidence answer
     generation, and dense-mode fallback.

5. **Repository-wide understanding and refreshed UI**
   - Added a local project map with README, file structure, symbols, and selected
     configuration files; older indexes are upgraded when loaded.
   - Added automatic broad-question detection and explicit overview/focused modes.
     Overview answers retrieve more diverse source files and use a tailored Groq
     prompt while keeping normal code answers focused.
   - Reworked the browser page with repository setup, question suggestions, scope
     controls, loading/error states, responsive layout, formatted Markdown answers,
     and expandable source citations linked from inline references.
   - Added Markdown-oriented answer prompts and safely render common Markdown without
     interpreting model output as HTML.
6. **Conversational RAG**
   - Added a bounded LangGraph workflow that loads recent conversation history,
     rewrites contextual follow-ups when useful, retrieves repository evidence,
     generates cited answers, and persists each turn.
   - Added SQLite-backed conversations, per-repository chat history, and a transcript
     UI with new-chat and history selection controls.
   - Added a read-only request-flow tool that starts from likely route handlers and
     follows bounded Python call relationships for cited explanations.
   - Documented the broad-question workflow in the README and this guide.
   - Added tests for overview creation, saved-index migration, broad question routing,
     and source diversity in overview answers.

## Current limitations

- The default installation may be BM25-only; semantic retrieval requires the optional
  `sentence-transformers` package and re-indexing.
- Confidence is heuristic. A low-confidence answer may still be useful, but should be
  checked against its citations.
- Supported extensions and the 200 KB per-file limit determine what is indexed.
- Documentation, tests, and changelogs share the search index with source code and
  can outrank implementation files.
- Cloning and indexing happen synchronously, so large repositories can take time.
- Index cache is in memory per app process; running multiple workers may duplicate it.
- Conversations are stored locally without user authentication or per-user access
  controls; do not expose them on a shared/public deployment as-is.
- Follow-up query rewriting adds a Groq request and therefore uses additional quota.
- The bundled evaluation is small and checks relevant file retrieval, not answer
  correctness.

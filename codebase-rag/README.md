# Codebase RAG

Ask questions about any public GitHub repo and get answers with file and line citations.
Retrieval-grounded chat orchestrated by a bounded LangGraph workflow.

For an in-depth explanation of the architecture, request flow, configuration, limitations,
and improvements made to the project, see the [Architecture and improvement guide](./ARCHITECTURE.md).

## Pipeline
clone (shallow) → code-aware chunking (Python by function/class via `ast`, other languages by line windows)
→ BM25 (identifier-aware tokens) + dense embeddings (optional, bge-small) → reciprocal rank fusion
→ optional cross-encoder rerank → focused code context or a repository-wide project map
→ Groq answer with `[n]` source citations.

## Run
```bash
pip install -r requirements.txt
pip install sentence-transformers          # optional, local semantic embeddings for hybrid retrieval
uvicorn app.main:app --reload              # open http://localhost:8000
```

The index also stores a lightweight project map (README, indexed file layout, and
symbols) to support architecture and project-overview questions. Creating this map is
local and does not make additional Groq calls. The UI offers **Auto**, **Overview**,
and **Code detail** question modes.

## Use the app

1. Start the server and open http://localhost:8000.
2. Paste a public GitHub URL and select **Index repository**, or select a repository
   that is already indexed.
3. Ask a question. **Auto** detects broad questions about architecture, purpose,
   components, features, or functionality. Choose **Overview** to explicitly request a
   project-wide explanation, or **Code detail** to focus on specific implementation
   details. Request-flow questions such as “Trace a request from endpoint to response”
   automatically use the flow tracer.
4. Read the formatted answer. Select an inline `[n]` citation to jump to its source, or
   expand the source list to inspect the retrieved files and line ranges.
5. Ask a follow-up in the same chat; recent turns are used to resolve references.
   Select **New chat** to start a separate conversation. Chats are saved locally in
   `data/conversations.sqlite3`.

Overview mode gives Groq the project map plus source chunks chosen across different
files. The map is created during indexing; older indexes are upgraded when loaded, so
you do not need to delete them. Groq still generates the answer when a key is set;
without a key, the app only displays retrieved code. The request context is size-limited
to stay within Groq request quotas; expandable citations still show the full retrieved
chunks. Answers render Markdown headings, paragraphs, lists, code, and links without
inserting model output as raw HTML.

LangGraph runs a fixed sequence: load chat history, resolve a follow-up when needed,
retrieve repository context, generate an answer, and persist the turn. Request-flow
questions use a bounded, read-only trace tool that starts at a likely route and follows
known Python function calls (up to 3 levels and 8 chunks), then gives the source chunks
to Groq for a cited explanation. This is static, best-effort analysis; it does not
execute repository code or resolve dynamic dispatch. Other languages use relevant
retrieved chunks without call-graph expansion. Standalone questions use one Groq call;
a detected follow-up uses an additional short query rewrite call before answer
generation. It does not run an open-ended agent loop.

## API

- `GET /api/repos` — list indexed repository names.
- `POST /api/index` — clone and index a public GitHub repository.
- `POST /api/ask` — answer a one-shot question without creating chat history.
- `POST /api/conversations` and `POST /api/conversations/{id}/messages` — create a
  persistent chat and send a question.
- `GET /api/conversations?repo=<name>` and `GET /api/conversations/{id}` — list and
  restore chats for a repository.

The [architecture guide](./ARCHITECTURE.md) includes high-level and detailed Mermaid
diagrams for indexing and chat request flow.

Dense embeddings run locally (no separate paid embedding API). After installing
`sentence-transformers`, restart the app and re-index repositories to create dense
vectors. Without it, search uses BM25 only. Python is chunked by function/class and
module-level blocks; other supported source, config, and documentation files are
chunked by line windows.

Create `.env` from `.env.example` and set your Groq API key there. The app uses Groq for
answer generation; without a key, it returns retrieved code only. `GROQ_MODEL` defaults
to `openai/gpt-oss-20b`; available models and account limits can change, so choose a
model enabled for your Groq account. `EMBED_MODEL` (`none` disables dense retrieval),
`RERANK=1`, and `DATA_DIR` are also supported.

On Windows PowerShell:
```powershell
Copy-Item .env.example .env
# Add your key to .env, then:
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Docker:
```bash
docker build -t codebase-rag .
docker run --env-file .env -p 8000:8000 codebase-rag
```

## Deploy on Render

The repository includes `render.yaml`, a Docker runtime, persistent data configuration,
and `/api/health` for Render health checks.

1. Push the project to GitHub. Keep `.env` and API keys out of Git.
2. Create a Groq API key at <https://console.groq.com/> and verify that `openai/gpt-oss-20b`
   is available to the account, or choose another Groq model.
3. In Render, select **New > Blueprint**, connect the GitHub repository, and choose
   this repository. Render reads `render.yaml` and creates a Docker web service.
4. When Render asks for environment variables, enter the Groq key for `GROQ_API_KEY`.
   The blueprint also sets:
   - `DATA_DIR=/data`
   - `EMBED_MODEL=none`
   - `RERANK=0`
   - `GROQ_MODEL=openai/gpt-oss-20b`
5. Approve the starter plan and 1 GB persistent disk. The blueprint mounts this disk at
   `/data`, preserving SQLite conversations, cloned repositories, and indexes across deploys.
6. Deploy and wait for the health check. Open the generated `https://<service>.onrender.com`
   URL, then paste a public GitHub repository URL and select **Index repository**.

### Render configuration

- The Docker startup command reads Render's `PORT` environment variable automatically.
- Dense retrieval is disabled in `render.yaml` to keep the starter deployment small.
  To enable it, set `EMBED_MODEL=BAAI/bge-small-en-v1.5` and install
  `sentence-transformers` plus its optional dependencies.
- Set `RERANK=1` only after enabling Sentence Transformers and allocating enough memory.
- Without `GROQ_API_KEY`, the app remains usable for BM25 retrieval but does not generate
  Groq answers.
- The blueprint uses a paid starter plan because Render persistent disks require an
  appropriate paid plan. Free web services can be deployed manually, but local data may
  be lost whenever the instance restarts or redeploys.
- This demo has no authentication or rate limiting. Add both before exposing it publicly
  to untrusted users.

## Evaluate
```bash
git clone --depth 1 https://github.com/psf/requests /tmp/requests
python eval.py /tmp/requests examples/eval_requests.json 5
```
Prints recall@k for bm25 / dense / hybrid. Add your own labelled questions to measure chunking or retrieval changes.

## Known limits
- Refusal is a heuristic (query-term coverage or dense similarity), not a calibrated threshold.
- Docs, tests and changelogs compete with source files; consider filtering by path.
- Indexing is synchronous; very large repos need a background job.
- No auth or rate limiting. Add both before exposing a public demo with an API key.

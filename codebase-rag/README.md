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

The repository includes a Render Blueprint (`render.yaml`) for a free Docker web
service. It uses the Dockerfile, sets `/api/health` as the health check, and disables
dense embeddings and reranking to reduce resource use.

1. Push this project to a GitHub, GitLab, or Bitbucket repository. Keep `.env` and
   API keys out of Git.
2. In Render, choose **New > Blueprint** and connect the repository. Set **Blueprint
   Path** to `codebase-rag/render.yaml` (the file is in a subdirectory of this
   repository, not at its root). The Blueprint sets the service's **Root Directory**
   to `codebase-rag`, where the Dockerfile and app files are located.
3. When prompted, provide `GROQ_API_KEY` if you want generated answers. Render stores
   this `sync: false` value as a secret. Without it, the app still retrieves code but
   does not generate Groq answers.
4. Apply the Blueprint and wait for the service to become live. Open its
   `https://<service>.onrender.com` URL, then index a public GitHub repository.
   Verify the service by opening `https://<service>.onrender.com/api/health`.

### Free service limitations

- The Blueprint uses Render's Free compute plan (512 MB RAM). The service spins down
  after 15 minutes without traffic and can take about a minute to start again. Free
  services also have monthly instance-hour, bandwidth, and build-pipeline limits; see
  [Render's free-instance limits](https://render.com/docs/free).
- This app stores cloned repositories, indexes, and chat history on the local
  filesystem. The Blueprint puts them under `/tmp/codebase-rag`; **Render deletes
  this data when the free service spins down, restarts, or redeploys.** Re-index
  repositories after those events, and expect chat history to be lost. Keep indexed
  repositories small because free instances have limited memory and CPU.
- Dense retrieval and reranking are disabled. The app has no authentication or rate
  limiting; do not expose it to untrusted users without adding access controls.

### Keep data with a paid disk

Render persistent disks require a paid web service. To retain data across restarts,
upgrade the service to a paid compute plan, attach a disk mounted at `/data`, and set
`DATA_DIR=/data` in the service's environment variables. Only files written under
`/data` will persist. Check [Render's pricing](https://render.com/pricing) before
upgrading; the Free Blueprint intentionally does not create a paid service or disk.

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

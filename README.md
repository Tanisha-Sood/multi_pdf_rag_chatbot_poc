# Multi-PDF RAG Chatbot

[![CI](https://github.com/Tanisha-Sood/multi_pdf_rag_chatbot_poc/actions/workflows/ci.yml/badge.svg)](https://github.com/Tanisha-Sood/multi_pdf_rag_chatbot_poc/actions/workflows/ci.yml)

Upload PDFs, then **chat** with them (answers cite file and page), **summarize** them, or **compare** two of them side by side.
Each user has their own account, private document library and saved chat history; follow-up
questions ("what about its cost?") are understood in the context of the conversation.

Built with OpenAI (`gpt-5-mini`, `text-embedding-3-small`), LangGraph, PostgreSQL + pgvector, FastAPI and Streamlit.

## Project structure

```
pdf_rag/                 Python package (all backend logic)
├── core/                config (.env via pydantic-settings), logging, OpenAI clients
├── ingestion/           PDF text extraction and chunking
├── db/                  SQLAlchemy models, Alembic migrations
├── retrieval/           search over pgvector
├── agent/               LangGraph agent: router, grader, query rewriter
├── services/            auth, documents, chat sessions, summarizer, comparator
├── api/                 FastAPI app, routes (auth, documents, chat), JWT dependency
├── mcp_server.py        MCP tools for Claude Desktop / Cursor
├── prompts.py
└── utils.py             safe filename handling
ui/                      Streamlit front end + HTTP client for the API
scripts/                 check_openai.py, import_pdfs.py
tests/                   pytest suite (no API calls)
data/uploads/            uploaded PDFs (git-ignored)
logs/                    application.log, error.log
```

## Quick start with Docker

```bash
cp .env.example .env          # add OPENAI_API_KEY and JWT_SECRET
docker compose up --build     # db -> migrate -> api -> ui
```

- UI: http://localhost:8501 (create an account, upload PDFs)
- API docs: http://localhost:8000/docs

Services: `db` (Postgres 16 + pgvector), `migrate` (runs Alembic once), `api` (FastAPI, includes Tesseract),
`ui` (Streamlit, a small image that only talks to the API). Uploaded files live in `./data`,
logs in `./logs`, the database in the `pgdata` volume.

## Setup (without Docker)

Dependencies are declared once, in `pyproject.toml` (`uv.lock` pins exact versions).
`requirements.txt` only points pip at that file, so both tools install the same thing.

**With uv (recommended)**

```bash
uv sync                                # creates .venv and installs everything
cp .env.example .env                   # then put your OPENAI_API_KEY in .env
docker compose up -d db                # Postgres + pgvector on localhost:5432
uv run python -m pdf_rag.db.migrate    # create / upgrade the tables
uv run python scripts/check_openai.py  # confirms the key works
```

**With pip**

```bash
python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
docker compose up -d db
python -m pdf_rag.db.migrate
python scripts/check_openai.py
```

## Run

Prefix each command with `uv run` when using uv, or activate `.venv` first when using pip.

The UI talks to the API, so start both (two terminals):

```bash
uvicorn pdf_rag.api.main:app --reload        # API docs at http://localhost:8000/docs
streamlit run ui/streamlit_app.py            # UI at http://localhost:8501 (create an account there)
pytest                                       # tests (needs the db container)
```

Set `JWT_SECRET` in `.env` to a long random string (`python -c "import secrets; print(secrets.token_urlsafe(48))"`).

To bulk-import PDFs from disk into an account: `python scripts/import_pdfs.py --email you@example.com path/to/*.pdf`.

Logs are written to `logs/<YYYY-MM-DD>/application.log` and `error.log`.

Uploaded files live in `data/uploads/<user-id>/`. If a user's PDFs are on disk but not in the
database, click **Index missing PDFs** in the sidebar (or call `POST /documents/reindex`).

## How the chat agent works

The chat is a LangGraph agent rather than a fixed pipeline:

```
contextualize -> route --search----> retrieve -> grade --relevant--> generate
                      |                  ^          |
                      |                  +-rewrite<-+  (nothing relevant: retry once)
                      +--summarize--> map-reduce summary of one PDF
                      +--compare----> side-by-side comparison of two PDFs
                      +--general----> greetings / "which PDFs do I have?"
```

- **contextualize** rewrites follow-ups into standalone questions using the chat history.
- **route** picks an action with structured output and resolves the PDF names it mentions.
- **grade** drops retrieved excerpts that do not help answer the question; if none are left,
  **rewrite** reformulates the query and searches again.
- Routing, grading and rewriting run with `reasoning_effort="minimal"` to keep cost and latency low;
  only the final answer uses more reasoning. Every decision is returned as `agent_steps`
  and shown in the UI under **Agent steps**.
- Answers stream token by token (`/chat/stream`), and agent steps appear live while it works.

## Scanned PDFs (OCR)

Pages with almost no extractable text are rendered with `pypdfium2` and read with
[Tesseract](https://github.com/tesseract-ocr/tesseract), a free local OCR engine, so there is no API cost.
Normal text pages skip OCR. The document list shows how many pages needed OCR.

- Docker image: Tesseract is preinstalled.
- Local: `brew install tesseract` (macOS) or `apt install tesseract-ocr` (Debian/Ubuntu).
  Without it, text PDFs work normally and scanned PDFs are rejected with a clear message.
- Other languages: install the language pack and set e.g. `OCR_LANGUAGES=eng+hin`.

## Evaluation (RAGAS)

`evaluation/dataset.json` holds questions with reference answers written from the sample PDFs.
`evaluation/run_eval.py` runs them through the real agent and scores the results with
[RAGAS](https://docs.ragas.io), using `gpt-5-mini` as the judge (about $0.01 per run):

```bash
uv sync --extra eval                     # or: pip install -e .[eval]
uv run python evaluation/run_eval.py --email demo@example.com
```

Latest run ([report](evaluation/results/)), hybrid retrieval + FlashRank, `top_k=4`:

| Metric | Score |
|---|---|
| Faithfulness (answer supported by context) | 0.814 |
| Answer relevancy | 0.787 |
| Context precision | 0.979 |
| Context recall | 1.000 |

The first run scored 0.46 faithfulness and 0.63 recall: it showed that the router was sending
conceptual questions ("LangChain vs LangGraph?") to the no-retrieval *general* route. Tightening the
router prompt fixed it, which is exactly what the evaluation is for.

## MCP server

`pdf-rag-mcp` exposes one account's PDF library as [Model Context Protocol](https://modelcontextprotocol.io)
tools, so Claude Desktop, Cursor or any MCP client can search and cite your PDFs:

| Tool | What it does |
|---|---|
| `list_documents` | Your PDFs with page / chunk counts |
| `search_documents(query, filename?, k?)` | Hybrid search + rerank; excerpts with filename and page |
| `ask(question, filename?)` | The app's agent: answer, sources, agent steps |
| `summarize_document(filename)` | Whole-PDF summary |
| `compare_documents(filename_1, filename_2)` | Side-by-side comparison |

Claude Desktop (`claude_desktop_config.json`), with the database running:

```json
{
  "mcpServers": {
    "pdf-rag": {
      "command": "/absolute/path/to/project/.venv/bin/pdf-rag-mcp",
      "env": { "PDF_RAG_USER_EMAIL": "you@example.com" }
    }
  }
}
```

For HTTP clients: `PDF_RAG_USER_EMAIL=you@example.com pdf-rag-mcp --http` serves `http://127.0.0.1:8765/mcp`.

## Observability and cost control

- **Token and cost tracking**: every OpenAI call (chat and embeddings) is stored in `usage_events`
  with user, feature, model, tokens, estimated USD cost and latency. See it in the UI's **Usage** tab
  or `GET /usage/me`. A typical agentic question costs about $0.0008 with `gpt-5-mini`.
- **Budget guard**: set `BUDGET_USD` and the app refuses new OpenAI work (HTTP 402) once this
  month's estimated spend reaches it.
- **Request logs**: each API request gets an `X-Request-ID` and is logged with status and latency.
- **Prometheus metrics**: request counts and latency histograms at `/metrics`.
- **LLM tracing (optional)**: set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` to send
  LangGraph/LangChain traces to LangSmith; no code changes needed.

## How retrieval works

1. **Vector search**: pgvector cosine similarity over OpenAI embeddings (HNSW index).
2. **Keyword search**: Postgres full-text search on a generated `tsvector` column (GIN index),
   so exact terms such as names, acronyms and codes are not missed.
3. **Fusion**: the two ranked lists are merged with Reciprocal Rank Fusion.
4. **Reranking**: a local FlashRank cross-encoder (`ms-marco-MiniLM-L-12-v2`, ~22 MB, CPU only,
   no API cost) rescores the top candidates and keeps the best `TOP_K`.

## CI/CD

GitHub Actions (`.github/workflows/`):

- **CI** on every push and pull request: Ruff lint, the full pytest suite against a real
  Postgres + pgvector service with Tesseract installed, and Docker builds of both images.
- **Publish** after CI passes on `main`: builds and pushes `ghcr.io/tanisha-sood/multi_pdf_rag_chatbot_poc-api`
  and `-ui` (tags `latest` and the commit SHA) to GitHub Container Registry.

Run the same checks locally with `uv run ruff check .` and `uv run pytest`.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Health check |
| POST | `/auth/register` | Create an account `{"email", "password"}` |
| POST | `/auth/token` | OAuth2 password login, returns a JWT |
| GET | `/auth/me` | Current user |
| GET | `/documents` | List your PDFs and whether each is indexed |
| POST | `/documents/reindex` | Index your PDFs that are on disk but not in the DB |
| POST | `/documents` | Upload and index a PDF (multipart `file`) |
| DELETE | `/documents/{filename}` | Delete a PDF and its vectors |

All routes except `/health` and `/auth/register|token` need `Authorization: Bearer <token>`.
| POST | `/chat` | `{"question", "filename"?, "session_id"?}`; omit `session_id` to start a new chat |
| POST | `/chat/stream` | Same body as `/chat`; Server-Sent Events: `session`, live `step` and `token` events, then `done` |
| GET | `/chat/sessions` | Your saved chats |
| GET | `/usage/me?days=30` | Your token usage, cost per feature/day, monthly budget status |
| GET | `/chat/sessions/{id}/messages` | Messages of one chat |
| DELETE | `/chat/sessions/{id}` | Delete a chat |
| POST | `/summarize` | `{"filenames": ["a.pdf"]}` |
| POST | `/compare` | `{"filenames": ["a.pdf", "b.pdf"]}` |

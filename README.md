# Multi-PDF RAG Chatbot

Upload PDFs, then **chat** with them (answers cite file and page), **summarize** them, or **compare** two of them side by side.

Built with OpenAI (`gpt-5-mini`, `text-embedding-3-small`), LangGraph, PostgreSQL + pgvector, FastAPI and Streamlit.

## Project structure

```
pdf_rag/                 Python package (all backend logic)
├── core/                config (.env via pydantic-settings), logging, OpenAI clients
├── ingestion/           PDF text extraction and chunking
├── db/                  SQLAlchemy models, Alembic migrations
├── retrieval/           search over pgvector
├── services/            documents, chat (LangGraph), summarizer, comparator
├── api/                 FastAPI app and request/response schemas
├── prompts.py
└── utils.py             safe filename handling
ui/streamlit_app.py      Streamlit front end
scripts/                 check_openai.py, reindex.py
tests/                   pytest suite (no API calls)
data/uploads/            uploaded PDFs (git-ignored)
logs/                    application.log, error.log
```

## Setup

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

```bash
streamlit run ui/streamlit_app.py            # UI at http://localhost:8501
uvicorn pdf_rag.api.main:app --reload        # API docs at http://localhost:8000/docs
pytest                                       # tests (needs the db container)
```

Logs are written to `logs/<YYYY-MM-DD>/application.log` and `error.log`.

If PDFs exist in `data/uploads/` but are not in the database (for example after changing
the embedding model), run `python scripts/reindex.py` or click **Index missing PDFs** in the sidebar.

## How retrieval works

1. **Vector search**: pgvector cosine similarity over OpenAI embeddings (HNSW index).
2. **Keyword search**: Postgres full-text search on a generated `tsvector` column (GIN index),
   so exact terms such as names, acronyms and codes are not missed.
3. **Fusion**: the two ranked lists are merged with Reciprocal Rank Fusion.
4. **Reranking**: a local FlashRank cross-encoder (`ms-marco-MiniLM-L-12-v2`, ~22 MB, CPU only,
   no API cost) rescores the top candidates and keeps the best `TOP_K`.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Health check |
| GET | `/documents` | List PDFs and whether each is indexed |
| POST | `/documents` | Upload and index a PDF (multipart `file`) |
| DELETE | `/documents/{filename}` | Delete a PDF and its vectors |
| POST | `/chat` | `{"question": "...", "filename": null}` |
| POST | `/summarize` | `{"filenames": ["a.pdf"]}` |
| POST | `/compare` | `{"filenames": ["a.pdf", "b.pdf"]}` |

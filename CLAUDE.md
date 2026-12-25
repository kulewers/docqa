# DocQA

Document Q&A app: upload PDFs or Markdown, ask questions, get answers that cite their source passages,
and an honest "I don't know". The roadmap is the checklist in `README.md`.

## Architecture decisions

- **Style:** object-oriented. An abstract class per dependency, implementations chosen by configuration,
  connected in `container.py`, injected through FastAPI `Depends`.
- **Retrieval is our own SQL and Python.** LangChain and LlamaIndex are the last roadmap item, as
  alternatives selected by configuration. Do not add them earlier.
- **LLM hosting:** `self_hosted`, `tunnel` and `hosted` are all supported. They differ in how they treat
  failure.
- **Stack:** Python 3.12 with uv, FastAPI, SQLAlchemy (async) with asyncpg, Alembic, PostgreSQL 17 with
  pgvector, Celery with Redis, structlog. Planned: React with TypeScript, Traefik, the Grafana stack,
  GitHub Actions, one VPS or EC2 instance with Docker Compose.
- **Accounts:** documents are private to their owner. Every repository method that serves a user takes
  `owner_id`. Logins are revocable tokens in an HttpOnly cookie, not JWTs.
- **Embeddings:** `bge-small-en-v1.5` (English only, 384 dimensions) on ONNX Runtime.
- **Answers:** the model names its evidence before the text, so the verdict is final before anything is
  shown. Answers are based on passages only; history is used only to rewrite a follow-up.
- **Search is exact, without an HNSW index.** The reason is in `retrieval/search.py`.

## Code map (`backend/src/docqa`)

- `main.py`: app factories. `create_app` is the real app; `build_app(container)` is for tests.
- `container.py`: composition root for the API (`open_container`) and the worker (`open_processor`).
- `config.py`: one settings class per concern, all from `DOCQA_*` variables.
- `api/`: routes under `/api`, except `/healthz` and `/readyz`. `api/dependencies.py` has the `Depends`.
- `llm/`: `LLMClient.generate(messages, output_model)` returns a validated Pydantic object.
  `stream(messages, head)` returns a validated `head` first, then text in pieces (`streaming.py`).
- `answering/`: `service.py` turns a question into events, checks the citations and stores the turn.
  `prompts.py` has the prompts and the shape of the replies.
- `embeddings/`, `retrieval/`, `ingestion/`, `auth/`, `db/`: each has its abstract class next to its
  implementation. `retrieval/search.py` holds the SQL.
- `worker.py`: the Celery task. `reindex.py`: queues documents with outdated vectors.
- `backend/tests/fakes.py`: in-memory versions of every dependency.

## Commands

Start the stack from the repository root: `docker compose up -d --build --wait`

Run the checks in `backend`:

```sh
uv run ruff check . && uv run ruff format --check . && uv run mypy
uv run pytest                  # unit tests
uv run pytest -m integration   # throwaway PostgreSQL container, needs Docker
uv run pytest -m model         # needs the downloaded embedding model, see README
uv run pytest -m live          # needs the LLM server
uv run pytest -m stack         # needs the running compose stack and the LLM server
```

These do not depend on each other, so run them in parallel. For `stack`, rebuild the stack first.
A change is done when all of them pass.

## Rules that are easy to break

- A model change needs a hand-written migration. An integration test compares the two.
- Jobs can be delivered twice, so everything the worker does must be safe to repeat.
- Processing uploaded text must take linear time. Watch out for regular expressions that backtrack.
- Uploaded text is untrusted. In prompts, keep it apart from the instructions.
- Close an LLM stream that is not read to the end (`contextlib.aclosing`), or the model keeps writing and
  `tunnel` loses a slot.
- Never commit `.env`. When a setting is added, update `.env.example`, and `compose.yaml` if the value
  differs inside Docker.
- Check the installed version of a library instead of guessing its API, and do not silence mypy to get
  past it.
- The Celery worker runs in Docker, because its process pool does not work on Windows.

## Known gaps

- `tunnel` and `hosted` have only been tested with simulated servers.
- FastAPI reads a whole upload before it checks the login. Traefik needs a request size limit, and rate
  limits for login and registration.
- With Redis down, an upload takes about 12 seconds to return 503.
- Files are stored on a local volume. `FileStorage` is ready for an S3 version.
- Scanned PDFs are refused (no OCR), and email addresses are not verified.
- Citations are copies, so conversations still quote a document after it is deleted.
- Rarely, the local test model answers in another language than the question. No temperature is sent.
- A valid citation proves that the passage was supplied, not that it supports the answer.
- `worker.py` is covered only by the stack tests.

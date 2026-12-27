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
  pgvector and pg_textsearch (image in `database/`), Celery with Redis, structlog. Interface: React with
  TypeScript, Vite, Tailwind CSS, shadcn/ui and TanStack Query. Production:
  Traefik and nginx. Monitoring: OpenTelemetry with Prometheus, Loki, Tempo and Grafana. Tests in
  a browser: Playwright. CI: GitHub Actions, images on GHCR. Planned: one VPS or EC2 instance with Docker
  Compose.
- **One address:** the browser reaches the interface and `/api` on the same origin. Vite forwards `/api`
  in development, and Traefik in production. There are no CORS rules, on purpose.
- **Two stacks:** `compose.yaml` for development, `compose.prod.yaml` for production, each with its own data.
  Traefik reads its routes from `deploy/traefik/routes.yaml` and never gets the Docker socket.
- **Monitoring is optional:** `compose.monitoring.yaml` is added to a stack when needed, and in production
  together with `compose.prod.monitoring.yaml`. Every process pushes its data directly (OTLP), without a
  collector and without the Docker socket. Pushing also avoids merging the metrics of the worker's processes.
- **CI needs no secret and no language model.** The end-to-end tests run the production images with
  `compose.e2e.yaml`, where `backend/tests/simulated_model.py` knows a few fixed questions. Tests with a real
  model run only on a PC.
- **Accounts:** documents are private to their owner. Every repository method that serves a user takes
  `owner_id`. Logins are revocable tokens in an HttpOnly cookie, not JWTs.
- **Embeddings:** `bge-small-en-v1.5` (English only, 384 dimensions) on ONNX Runtime.
- **Answers:** the model names its evidence before the text, so the verdict is final before anything is
  shown. Answers are based on passages only; history is used only to rewrite a follow-up.
- **Search is hybrid:** vectors and BM25 keywords, merged by `HybridRetriever` with
  reciprocal rank fusion.
- **Searching is a loop of our own** (`AgenticSearch`), without an agent framework. Code sets the limits
  and the owner; the model only chooses the words. `SingleSearch` stays available by configuration.
- **Vector search is exact, without an HNSW index.** The reason is in `retrieval/search.py`.
- **"I don't know":** every citation needs an exact quote that `answering/quotes.py` finds in
  the passage.

## Code map (`backend/src/docqa`)

- `main.py`: app factories. `create_app` is the real app; `build_app(container)` is for tests.
- `container.py`: composition root for the API (`open_container`) and the worker (`open_processor`).
- `config.py`: one settings class per concern, all from `DOCQA_*` variables.
- `api/`: routes under `/api`, except `/healthz` and `/readyz`. `api/dependencies.py` has the `Depends`.
- `api/limits.py`: refuses large request bodies. Traefik could do this only by buffering, which breaks the
  answer stream.
- `api/observer.py`: request ID and log entry. FastAPI itself traces and measures requests.
- `telemetry.py`: every metric, the `span` helper and the start of sending. `logging.py` hands each log entry
  to OpenTelemetry too. Without an address in `TelemetrySettings`, all of it does nothing.
- `llm/`: `LLMClient.generate(messages, output_model)` returns a validated Pydantic object.
  `stream(messages, head)` returns a validated `head` first, then text in pieces (`streaming.py`).
- `answering/`: `strategies.py` decides which searches to run. `service.py` turns a
  question into events, checks the citations and stores the turn.
  `prompts.py` has the prompts and the shape of the replies.
- `embeddings/`, `retrieval/`, `ingestion/`, `auth/`, `db/`: each has its abstract class next to its
  implementation. `retrieval/search.py` holds the SQL.
- `worker.py`: the Celery task. `reindex.py`: queues documents with outdated vectors.
- `backend/evaluation/`: measures search and answers with `questions.toml`. Not part of the image.
- `backend/tests/fakes.py`: in-memory versions of every dependency. `recorder.py` does it for telemetry.
- `backend/tests/simulated_model.py`: the model for `compose.e2e.yaml`. A question that it does not know gets
  "I don't know", so a new test with a new question needs an entry there.
- `docker-bake.hcl`: builds and tags the three images, for CI.
- `deploy/monitoring/`: settings of Prometheus, Loki, Tempo and Grafana, and the dashboard.

## Code map (`frontend/src`)

- `App.tsx`: cache settings, login gate, layout and routes. `pages/` has one file per page.
- `api/`: `client.ts` sends requests, `queries.ts` has every query and mutation, `stream.ts` reads the
  answer events. `schema.d.ts` is generated, so never edit it by hand.
- `chat/answers.ts`: `AnswerStore` keeps running answers outside the pages, so changing the page does not
  stop them. `chat/highlight.ts` marks quotes with the same tolerance as `answering/quotes.py`.
- `chat/session.ts`: `switchUser` removes everything of the previous user.
- `components/ui/`: added by `npx shadcn@latest add <name>`.
- `test/api.ts`: the simulated API for tests.
- `../e2e/`: the browser tests. `fixtures.ts` logs in, and fails every test in which the browser reports an
  error.

## Commands

Start the stack from the repository root: `docker compose up -d --build --wait`

Run the checks in `backend`:

```sh
uv run ruff check . && uv run ruff format --check . && uv run mypy
uv run pytest                  # unit tests
uv run pytest -m integration   # throwaway PostgreSQL container, needs Docker
uv run pytest -m model         # needs the downloaded embedding model, see README
uv run pytest -m evaluation    # search quality, needs Docker and the embedding model
uv run pytest -m live          # needs the LLM server
uv run pytest -m stack         # needs the running compose stack and the LLM server
uv run pytest -m monitoring    # needs the stack with compose.monitoring.yaml and the LLM server
uv run pytest -m production    # needs the production stack and DOCQA_STACK_URL=https://localhost
```

And in `frontend`: `npm run check`, `npm test` and `npm run build`. Start it with `npm run dev`.
`npm run e2e` needs the stack of `compose.e2e.yaml`; the commands are in `README.md`.

These do not depend on each other, so run them in parallel. For `stack`, rebuild the stack first.
A change is done when all of them pass.

## Rules that are easy to break

- A model change needs a hand-written migration. An integration test compares the two.
- Jobs can be delivered twice, so everything the worker does must be safe to repeat.
- Processing uploaded text must take linear time. Watch out for regular expressions that backtrack.
- Uploaded text is untrusted. In prompts, keep it apart from the instructions.
- Close an LLM stream that is not read to the end (`contextlib.aclosing`), or the model keeps writing and
  `tunnel` loses a slot.
- After a change to chunking, search or prompts, run `uv run python -m evaluation` for `search` and
  `answers`. Choose settings with `--split tune` only, and use `--split check` once at the end.
- After a change to the API, run `npm run api:types` in `frontend` with the stack running. The events of
  the answer stream are not part of OpenAPI: change `frontend/src/api/types.ts` by hand.
- After a change to `answering/quotes.py`, change `frontend/src/chat/highlight.ts` too.
- Show uploaded text and answers as plain text, never as HTML.
- A new route that is expensive or can be abused needs a limit in `deploy/traefik/routes.yaml`. A route
  outside `/api` is not public in production.
- Traces and metrics must not contain text of users or error messages, because those can quote it. Use `span`
  and `mark_failed` from `telemetry.py`, which record only the type of an error.
- Every value of a metric label is stored separately. Never use an ID as a label.
- In an async generator, do not hold `span` open across a `yield`. Use `tracer.start_span` there.
- Start telemetry after the fork of a process pool, as in `worker.py`.
- The dashboard is changed in `docqa.json`, not in Grafana. A renamed metric must be renamed there too.
- The production tests use up the login limit. Restart Traefik before other tests use the same stack.
- The prompts and `simulated_model.py` belong together: it reads the question and the passages from them.
- CI has no `backend/.env`. A setting without a default must be set in `ci.yaml` too, or the tests pass only
  on your PC.
- GitHub Actions are pinned to a commit. Keep the version in the comment behind it correct.
- Never commit `.env` or `.env.production`. When a setting is added, update both example files, and both
  Compose files if the value differs inside Docker.
- Check the installed version of a library instead of guessing its API, and do not silence mypy to get
  past it.
- The Celery worker runs in Docker, because its process pool does not work on Windows.

## Known gaps

- PostgreSQL, Redis and the main process of the worker send nothing to the monitoring. Their logs are only
  in `docker compose logs`. There are no alerts yet, and the browser is not part of a trace.
- A process that is killed loses its last seconds of telemetry.
- `created-timestamp-zero-ingestion` is an experimental feature of Prometheus. Without it, `increase()` misses
  what a process counted before its first sample.
- Certificates from Let's Encrypt are configured but not tested, because that needs a public domain.
- Rate limits count per address, so people behind one shared address share them. Docker Desktop hides the
  real addresses: there, all visitors count as one.
- TypeScript stays at 6.0 until typescript-eslint supports 7.
- The browser tests cover the main paths. Only one of them also runs in Firefox and WebKit.
- Vulnerabilities in packages and images are not scanned, and nothing updates them automatically.
- `tunnel` and `hosted` have only been tested with simulated servers.
- FastAPI reads a whole upload before it checks the login. The size limit keeps this harmless.
- With Redis down, an upload takes about 12 seconds to return 503.
- Files are stored on a local volume. `FileStorage` is ready for an S3 version.
- Scanned PDFs are refused (no OCR), and email addresses are not verified.
- After a document is deleted, its quotes are gone from conversations, but the answers remain.
- BM25 counts how rare a word is over the chunks of all users, so they slightly influence each other's
  ranking. The BM25 score itself is never sent to a client.
- Keyword search is English only, like the embedding model.
- Rarely, the local test model answers in another language than the question. A low temperature was
  measured and did not improve the answers.
- Agentic search takes almost three times as long as a single search (4.6 s instead of 1.7 s), also for
  easy questions, because the model reviews the passages first.
- When a question has several parts, an answer sometimes cites a source for only one of them. Code checks
  the quotes that are there, not whether one is missing.
- An answer can contain a wrong side remark without a citation, for example the wrong climate zone next to
  the right value.
- The evaluation set is small, in English, and scored with fixed facts. Each question has only four
  documents to search in.
- A valid quote proves that the words are in the document, not that they support the answer.
- `worker.py` is covered only by the stack and browser tests.

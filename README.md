# DocQA

Upload PDF or Markdown files, ask questions, and get answers that cite their source passages.
When the documents do not contain the answer, it says so.

Retrieval is written by hand on PostgreSQL with pgvector and BM25, without LangChain or LlamaIndex.

## Status

- [x] 1. Backend skeleton, configuration, logging, LLM client
- [x] 2. PostgreSQL + pgvector in Docker, schema, migrations, integration tests
- [x] 3. User accounts, upload, PDF/Markdown parsing, chunking in a Celery worker
- [x] 4. Embeddings and vector search
- [x] 5. Cited answers with streaming
- [x] 6. Hybrid search (keywords + vectors) and "I don't know"
- [x] 7. Retrieval and answer evaluation
- [x] 8. React interface
- [x] 9. Agentic retrieval: the model plans and repeats its own searches
- [x] 10. Production stack with Traefik: HTTPS, request size limits, login rate limits
- [x] 11. Metrics, logs and traces with the Grafana stack
- [x] 12. End-to-end tests and GitHub Actions CI/CD
- [ ] 13. Deployment to a VPS or EC2, backups, hardening
- [ ] 14. LangChain and LlamaIndex as alternatives, chosen by configuration and compared

## Run the backend

Needs Docker and a server that speaks the OpenAI chat API.

```sh
cp .env.example backend/.env
docker compose up -d --build --wait
```

Containers reach a model on this PC as `host.docker.internal`. Basalt refuses unknown host names, so
add `"allowed-host": ["host.docker.internal"]` to the `server` part of its configuration.

Open <http://localhost:8000/docs> for the API, or <http://localhost:8000/readyz> to check the LLM.

## Run the interface

Needs [Node.js](https://nodejs.org) 24.15 or newer, and the running backend.

```sh
cd frontend
npm ci
npm run dev
```

Open <http://localhost:5173>, create an account and upload a document. The development server forwards
`/api` to the backend, so the browser sees a single address and the login cookie simply works. If the
backend is elsewhere, set `DOCQA_API_URL`.

The interface uses React, TypeScript, Tailwind CSS and [shadcn/ui](https://ui.shadcn.com).

## Production

`compose.prod.yaml` is a separate stack with its own data. Traefik is the only part that is reachable from
outside:

| Address | Goes to |
|---|---|
| `http://...` | Redirect to HTTPS |
| `/api/...` | The API |
| Everything else | The built interface, served by nginx |

```sh
cp .env.production.example .env.production     # then fill in the password and the language model
docker compose --env-file .env.production -f compose.prod.yaml up -d --build --wait
```

Open <https://localhost>. The certificate is self-signed there, so the browser shows a warning. On a server
with a domain, set `DOCQA_DOMAIN` and `DOCQA_ACME_EMAIL`, and Traefik gets a real certificate from Let's
Encrypt.

Limits for each visitor:

| What | Limit | Checked by |
|---|---|---|
| Login | 10 per minute | Traefik |
| Registration | 20 per hour, at most 10 at once | Traefik |
| Questions | 20 per minute, at most 10 at once | Traefik |
| Other API requests | 20 per second, at most 60 at once | Traefik |
| Uploaded file | 25 MB (`DOCQA_STORAGE_MAX_UPLOAD_BYTES`) | API |
| Any other request | 64 KB | API |

The database, Redis and the worker are in a network without internet access. The API documentation and the
health checks are not public.

## Monitoring

Metrics, logs and traces are in an extra Compose file, for when you need them:

```sh
docker compose -f compose.yaml -f compose.monitoring.yaml up -d --build --wait
```

Open <http://localhost:3000> for the dashboard. To go back, run `docker compose up -d --remove-orphans`.

| Part | Keeps | Example |
|---|---|---|
| Prometheus | Metrics: numbers over time | How long do people wait for an answer? |
| Loki | Logs: single events | Which document failed, and why? |
| Tempo | Traces: the path of one request | Why did this question take 8 seconds? |
| Grafana | Shows all three, and links them | |

The API, the worker and Traefik send their data directly with OpenTelemetry's protocol, so no collector and
no access to Docker is needed. If the monitoring is down, the app works as usual and that data is lost.
Everything is kept for 14 days. The four containers use about 400 MB of memory.

A trace shows every search, database query and call to the model with its tokens. An upload continues in the
worker. Traces and metrics never contain questions, answers, file names or document text. An error in the
log can contain a stack trace.

In production, set `GRAFANA_PASSWORD` in `.env.production`, and use three files:

```sh
docker compose --env-file .env.production \
  -f compose.prod.yaml -f compose.monitoring.yaml -f compose.prod.monitoring.yaml up -d --build --wait
```

Grafana is then open only to the server itself. From your own computer, run
`ssh -L 3000:127.0.0.1:3000 <server>` and open <http://localhost:3000>. Traefik adds its access log, which
contains the addresses of visitors.

## How an upload is processed

1. The API checks the file, stores it, adds a `pending` document and puts a job in Redis.
2. A Celery worker reads the text, cuts it into chunks, computes a vector for each and stores them.
   The document is now `ready`, or `failed` with a reason.
3. If a worker dies, the job is delivered again. After three failed attempts the document is given up.

## Search

`POST /api/search` searches in two ways and merges the results:

- **By meaning:** the question becomes a vector, compared with every chunk by cosine similarity. "How
  heavy is it?" finds "The pump weighs 14 kg".
- **By keywords:** BM25 from [pg_textsearch](https://github.com/timescale/pg_textsearch) (PostgreSQL
  license) ranks chunks that share words with the question. "E-42" finds exactly that code.

Reciprocal rank fusion merges the two lists by position, because their scores cannot be compared. The
database image in `database/` adds the extension to the official pgvector image.

The embedding model is [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) (English,
MIT license). It runs on the CPU inside our own containers and is built into the image.

The vector search compares every chunk of the user, without an approximate index. On a development PC
this took 23 ms for 50,000 chunks.

After an upgrade that changes the embedding model, or from a version without vectors, run
`docker compose exec api python -m docqa.reindex`.

## Questions and answers

`POST /api/conversations` starts a conversation, and `POST /api/conversations/{id}/questions` asks in
it. The answer arrives as server-sent events:

| Event | Content |
|---|---|
| `searching` | What the model searches for next. Often there is none. |
| `start` | Whether the documents answer the question, and the cited passages. This is final. |
| `text` | The next piece of the answer |
| `done` | The complete answer, which is now stored |
| `error` | The answer broke off, and nothing was stored |

1. A follow-up such as "And how heavy is it?" is first rewritten into a question that stands alone.
2. Search finds the first passages. The model reads them and may search again for what is missing: at most
   two more rounds, with up to three searches each. It only chooses the words, never whose documents are
   searched.
3. The model must name its evidence before it writes the answer.
4. Every citation needs an exact quote, and code checks that a supplied passage contains it. If no citation
   is left, the model's text is never shown, and the user reads that the documents have no answer.

Deleting a document also removes its quotes from conversations. The answers, the file name and the page
stay.

Closing the connection stops the model, also while it has not written anything yet.

If the LLM fails before the first event, the response is a normal HTTP error (502, 503 or 504). Search
works without the LLM.

## Quality

`backend/evaluation` asks 76 questions about four public documents: 56 with an answer and 20 without one.
Code does the scoring, without a second model. An answer is correct only if it cites passages with all of
the evidence and contains the expected facts. A question without an answer must be refused.

Is a passage with the answer among the best 6? (34 questions that need one passage, without
follow-ups)

| Search | Same words | Other words | Codes and numbers | All |
|---|---|---|---|---|
| Vectors | 7/8 | 12/14 | 10/12 | 29/34 |
| Keywords | 8/8 | 8/14 | 12/12 | 28/34 |
| Hybrid | 8/8 | 13/14 | 12/12 | 33/34 |

Does it help when the model may search again? Answers with a local 35B model, to the 38 questions that were
not used to choose settings, three times each:

| `DOCQA_ANSWERING_SEARCH` | One passage | Several passages | No answer | All | Typical time |
|---|---|---|---|---|---|
| `single` | 57/60 | 11/24 | 30/30 | 98/114 | 1.7 s |
| `agentic` (default) | 59/60 | 18/24 | 30/30 | 107/114 | 4.6 s |

The gain comes from four of the 38 questions; none became worse. With so few questions, the true rates can
differ by many percentage points.

```sh
uv run python -m evaluation search                 # needs Docker and the embedding model
uv run python -m evaluation answers --repeat 3     # also needs the LLM
uv run python -m evaluation answers --search single
```

Half of the questions (`--split tune`) are for choosing settings. The other half (`--split check`) shows
whether a choice also works on questions it was not chosen with.

## Where the model runs

`DOCQA_LLM__PROVIDER` picks the class that talks to the model. `.env.example` has a block for each.

| Provider | Use it for | How it treats failure |
|---|---|---|
| `self_hosted` | This PC, or your own GPU server | Reports it at once |
| `tunnel` | A home PC behind an encrypted tunnel | Limits concurrency; stops calling for 30 s when the PC is off |
| `hosted` | A commercial API | Retries rate limits and brief errors with growing waits |

## Test

Needs [uv](https://docs.astral.sh/uv/). Run these in `backend` after `uv sync`.

```sh
uv run pytest                  # fast, no network
uv run pytest -m integration   # real PostgreSQL in a throwaway container
uv run python src/docqa/embeddings/download.py data/models/bge-small-en-v1.5
uv run pytest -m model         # the real embedding model
uv run pytest -m stack         # the running compose stack; questions also need the LLM
uv run pytest -m production    # the production stack; set DOCQA_STACK_URL=https://localhost
uv run pytest -m monitoring    # the stack with compose.monitoring.yaml; also needs the LLM
uv run pytest -m evaluation    # search quality, needs Docker and the embedding model
uv run pytest -m live          # calls the real LLM
uv run ruff check . && uv run ruff format --check . && uv run mypy
```

And these in `frontend` after `npm ci`:

```sh
npm test                       # fast, with a simulated API
npm run check                  # types, lint and formatting
npm run build
```

### In a real browser

[Playwright](https://playwright.dev) uses the interface like a person: it creates an account, uploads a file,
asks and checks the marked source. The tests run against the production images behind Traefik, in a stack of
its own with throwaway data. A small program with fixed answers (`backend/tests/simulated_model.py`) takes
the place of the language model, so no GPU is needed. It uses ports 80 and 443, so stop the production stack
first.

```sh
docker compose --env-file deploy/e2e/e2e.env -f compose.prod.yaml -f compose.e2e.yaml up -d --build --wait
cd frontend
npx playwright install chromium firefox webkit     # once
npm run e2e
cd ..
docker compose --env-file deploy/e2e/e2e.env -f compose.prod.yaml -f compose.e2e.yaml down --volumes
```

If a test fails, `npx playwright show-trace <trace.zip>` shows every step with pictures.

## Continuous integration

GitHub Actions checks every pull request and every commit on `main` (`.github/workflows/ci.yaml`):

| Job | Checks |
|---|---|
| `backend` | Lint, types and unit tests |
| `retrieval` | A real database, the real embedding model, and search quality |
| `frontend` | Types, lint, tests and build |
| `end-to-end` | The production images in a real browser, with the simulated model |
| `publish` | Only on `main`, when all others pass: publishes the images |

The images are `ghcr.io/kulewers/docqa-backend`, `docqa-frontend` and `docqa-database`, tagged `latest` and
with the commit. The quality of answers is not checked there, because that needs a real language model.

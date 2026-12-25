# DocQA

Upload PDF or Markdown files, ask questions, and get answers that cite their source passages.
When the documents do not contain the answer, it says so.

Retrieval is written by hand on PostgreSQL and pgvector, without LangChain or LlamaIndex.

## Status

- [x] 1. Backend skeleton, configuration, logging, LLM client
- [x] 2. PostgreSQL + pgvector in Docker, schema, migrations, integration tests
- [x] 3. User accounts, upload, PDF/Markdown parsing, chunking in a Celery worker
- [x] 4. Embeddings and vector search
- [ ] 5. Cited answers with streaming
- [ ] 6. Hybrid search (keywords + vectors) and "I don't know"
- [ ] 7. Retrieval and answer evaluation
- [ ] 8. React interface
- [ ] 9. Agentic retrieval: the model plans and repeats its own searches
- [ ] 10. Production stack with Traefik: HTTPS, request size limits, login rate limits
- [ ] 11. Metrics, logs and traces with the Grafana stack
- [ ] 12. End-to-end tests and GitHub Actions CI/CD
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

## How an upload is processed

1. The API checks the file, stores it, adds a `pending` document and puts a job in Redis.
2. A Celery worker reads the text, cuts it into chunks, computes a vector for each and stores them.
   The document is now `ready`, or `failed` with a reason.
3. If a worker dies, the job is delivered again. After three failed attempts the document is given up.

## Search

`POST /api/search` turns the question into a vector and returns the closest chunks by cosine
similarity. The model is [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) (English,
MIT license). It runs on the CPU inside our own containers and is built into the image.

Search compares every chunk of the user, without an approximate index. On a development PC this took
23 ms for 50,000 chunks.

After an upgrade that changes the embedding model, or from a version without vectors, run
`docker compose exec api python -m docqa.reindex`.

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
uv run pytest -m stack         # upload through the running compose stack
uv run pytest -m live          # calls the real LLM
uv run ruff check . && uv run ruff format --check . && uv run mypy
```

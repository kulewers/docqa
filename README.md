# DocQA

Upload PDF or Markdown files, ask questions, and get answers that cite their source passages.
When the documents do not contain the answer, it says so.

Retrieval is written by hand on PostgreSQL and pgvector, without LangChain or LlamaIndex.

## Status

- [x] 1. Backend skeleton, configuration, logging, LLM client
- [x] 2. PostgreSQL + pgvector in Docker, schema, migrations, integration tests
- [ ] 3. Upload, PDF/Markdown parsing, chunking
- [ ] 4. Embeddings and vector search
- [ ] 5. Cited answers with streaming
- [ ] 6. Hybrid search (keywords + vectors) and "I don't know"
- [ ] 7. Retrieval and answer evaluation
- [ ] 8. React interface
- [ ] 9. Agentic retrieval: the model plans and repeats its own searches
- [ ] 10. Production Docker images and Traefik
- [ ] 11. Metrics, logs and traces with the Grafana stack
- [ ] 12. End-to-end tests and GitHub Actions CI/CD
- [ ] 13. Deployment to a VPS or EC2, backups, hardening
- [ ] 14. Comparison with a LangChain or LlamaIndex version

## Run the backend

Needs [uv](https://docs.astral.sh/uv/), Docker, and a server that speaks the OpenAI chat API.

```sh
cd backend
cp ../.env.example .env
uv sync
docker compose -f ../compose.yaml up -d --wait
uv run alembic upgrade head
uv run uvicorn docqa.main:create_app --factory --port 8000
```

Open <http://localhost:8000/docs> for the API, or <http://localhost:8000/readyz> to check the LLM.

## Where the model runs

`DOCQA_LLM__PROVIDER` picks the class that talks to the model. `.env.example` has a block for each.

| Provider | Use it for | How it treats failure |
|---|---|---|
| `self_hosted` | This PC, or your own GPU server | Reports it at once |
| `tunnel` | A home PC behind an encrypted tunnel | Limits concurrency; stops calling for 30 s when the PC is off |
| `hosted` | A commercial API | Retries rate limits and brief errors with growing waits |

## Test

```sh
uv run pytest                  # fast, no network
uv run pytest -m integration   # real PostgreSQL in a throwaway container
uv run pytest -m live          # calls the real LLM
uv run ruff check . && uv run ruff format --check . && uv run mypy
```

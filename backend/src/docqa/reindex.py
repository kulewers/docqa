"""Queues documents whose vectors are missing or come from another embedding model.

Run with: python -m docqa.reindex
Safe to run again if it is interrupted.
"""

import asyncio

from docqa.config import DatabaseSettings, QueueSettings
from docqa.db.database import Database
from docqa.db.repositories import PostgresDocumentRepository
from docqa.embeddings.onnx import MODEL
from docqa.ingestion.jobs import CeleryJobQueue, create_celery


async def main() -> None:
    jobs = CeleryJobQueue(create_celery(QueueSettings()))
    database = Database(DatabaseSettings())
    try:
        document_ids = await PostgresDocumentRepository(database).reset_outdated(MODEL)
        for document_id in document_ids:
            await jobs.process_document(document_id)
    finally:
        await database.aclose()
    print(f"Queued {len(document_ids)} documents")


if __name__ == "__main__":
    asyncio.run(main())

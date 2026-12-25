import uuid
from datetime import datetime

from fastapi import APIRouter, HTTPException, Response, UploadFile
from pydantic import BaseModel, ConfigDict

from docqa.api.dependencies import CurrentUser, DocumentsDep, DocumentServiceDep
from docqa.db.models import DocumentStatus
from docqa.ingestion.jobs import QueueUnavailableError
from docqa.ingestion.parsing import UnsupportedFileError
from docqa.ingestion.service import FileTooLargeError

router = APIRouter(prefix="/documents", tags=["documents"])


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    filename: str
    media_type: str
    status: DocumentStatus
    error: str | None
    created_at: datetime


class ChunkOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    ordinal: int
    content: str
    page_number: int | None
    heading: str | None


@router.post("", status_code=202, responses={200: {"description": "You already have this file"}})
async def upload_document(
    file: UploadFile, response: Response, user: CurrentUser, service: DocumentServiceDep
) -> DocumentOut:
    """Accept a file for processing. Poll the document until its status is ready or failed."""
    try:
        document, is_new = await service.upload(
            user.id, file.filename or "untitled", await file.read()
        )
    except FileTooLargeError:
        raise HTTPException(413, "The file is too large") from None
    except UnsupportedFileError:
        raise HTTPException(415, "Only PDF and Markdown files are supported") from None
    except QueueUnavailableError:
        raise HTTPException(503, "Uploads are unavailable right now, please try again") from None
    if not is_new:
        response.status_code = 200
    return DocumentOut.model_validate(document)


@router.get("")
async def list_documents(user: CurrentUser, documents: DocumentsDep) -> list[DocumentOut]:
    return [DocumentOut.model_validate(document) for document in await documents.list_all(user.id)]


@router.get("/{document_id}")
async def get_document(
    document_id: uuid.UUID, user: CurrentUser, documents: DocumentsDep
) -> DocumentOut:
    # Someone else's document gives the same 404 as a missing one, so its existence stays private.
    document = await documents.get(document_id, user.id)
    if document is None:
        raise HTTPException(404, "Document not found")
    return DocumentOut.model_validate(document)


@router.get("/{document_id}/chunks")
async def list_chunks(
    document_id: uuid.UUID, user: CurrentUser, documents: DocumentsDep
) -> list[ChunkOut]:
    if await documents.get(document_id, user.id) is None:
        raise HTTPException(404, "Document not found")
    chunks = await documents.list_chunks(document_id, user.id)
    return [ChunkOut.model_validate(chunk) for chunk in chunks]


@router.delete("/{document_id}", status_code=204)
async def delete_document(
    document_id: uuid.UUID, user: CurrentUser, service: DocumentServiceDep
) -> None:
    if not await service.delete(document_id, user.id):
        raise HTTPException(404, "Document not found")

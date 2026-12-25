import uuid
from datetime import datetime

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict

from docqa.api.dependencies import DocumentsDep
from docqa.db.models import DocumentStatus

router = APIRouter(prefix="/documents", tags=["documents"])


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    filename: str
    media_type: str
    status: DocumentStatus
    error: str | None
    created_at: datetime


@router.get("")
async def list_documents(documents: DocumentsDep) -> list[DocumentOut]:
    return [DocumentOut.model_validate(document) for document in await documents.list_all()]


@router.get("/{document_id}")
async def get_document(document_id: uuid.UUID, documents: DocumentsDep) -> DocumentOut:
    document = await documents.get(document_id)
    if document is None:
        raise HTTPException(404, "Document not found")
    return DocumentOut.model_validate(document)


@router.delete("/{document_id}", status_code=204)
async def delete_document(document_id: uuid.UUID, documents: DocumentsDep) -> None:
    if not await documents.delete(document_id):
        raise HTTPException(404, "Document not found")

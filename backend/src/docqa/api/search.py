import uuid

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field

from docqa.api.dependencies import CurrentUser, RetrieverDep

router = APIRouter(prefix="/search", tags=["search"])


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    limit: int = Field(default=5, ge=1, le=50)


class SearchResult(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    content: str
    page_number: int | None
    heading: str | None
    # Only orders the results of one search. It does not say how good a match is.
    score: float


@router.post("")
async def search(
    body: SearchRequest, user: CurrentUser, retriever: RetrieverDep
) -> list[SearchResult]:
    """Find passages without asking the LLM. Shows what an answer would be based on."""
    hits = await retriever.retrieve(user.id, body.query, body.limit)
    return [SearchResult.model_validate(hit) for hit in hits]

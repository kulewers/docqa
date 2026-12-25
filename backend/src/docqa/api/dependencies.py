"""Hands the container's objects to route functions through FastAPI's Depends."""

from typing import Annotated

from fastapi import Cookie, Depends, HTTPException, Request

from docqa.answering.service import AnswerService
from docqa.auth.service import AuthService
from docqa.config import AuthSettings
from docqa.container import Container, HealthProbe
from docqa.db.models import User
from docqa.db.repositories import ConversationRepository, DocumentRepository
from docqa.ingestion.service import DocumentService
from docqa.llm.base import LLMClient
from docqa.retrieval.retriever import Retriever

SESSION_COOKIE = "docqa_session"


def get_container(request: Request) -> Container:
    container: Container = request.app.state.container
    return container


ContainerDep = Annotated[Container, Depends(get_container)]


def get_llm(container: ContainerDep) -> LLMClient:
    return container.llm


def get_database(container: ContainerDep) -> HealthProbe:
    return container.database


def get_documents(container: ContainerDep) -> DocumentRepository:
    return container.documents


def get_document_service(container: ContainerDep) -> DocumentService:
    return container.document_service


def get_retriever(container: ContainerDep) -> Retriever:
    return container.retriever


def get_conversations(container: ContainerDep) -> ConversationRepository:
    return container.conversations


def get_answers(container: ContainerDep) -> AnswerService:
    return container.answers


def get_auth(container: ContainerDep) -> AuthService:
    return container.auth


def get_auth_settings(container: ContainerDep) -> AuthSettings:
    return container.auth_settings


LLMDep = Annotated[LLMClient, Depends(get_llm)]
DatabaseDep = Annotated[HealthProbe, Depends(get_database)]
DocumentsDep = Annotated[DocumentRepository, Depends(get_documents)]
DocumentServiceDep = Annotated[DocumentService, Depends(get_document_service)]
RetrieverDep = Annotated[Retriever, Depends(get_retriever)]
ConversationsDep = Annotated[ConversationRepository, Depends(get_conversations)]
AnswersDep = Annotated[AnswerService, Depends(get_answers)]
AuthDep = Annotated[AuthService, Depends(get_auth)]
AuthSettingsDep = Annotated[AuthSettings, Depends(get_auth_settings)]
SessionToken = Annotated[str | None, Cookie(alias=SESSION_COOKIE)]


async def get_current_user(auth: AuthDep, token: SessionToken = None) -> User:
    user = await auth.authenticate(token) if token else None
    if user is None:
        raise HTTPException(401, "Please log in")
    return user


CurrentUser = Annotated[User, Depends(get_current_user)]

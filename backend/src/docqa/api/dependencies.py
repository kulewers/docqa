"""Hands the container's objects to route functions through FastAPI's Depends."""

from typing import Annotated

from fastapi import Depends, Request

from docqa.container import Container, HealthProbe
from docqa.db.repositories import DocumentRepository
from docqa.llm.base import LLMClient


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


LLMDep = Annotated[LLMClient, Depends(get_llm)]
DatabaseDep = Annotated[HealthProbe, Depends(get_database)]
DocumentsDep = Annotated[DocumentRepository, Depends(get_documents)]

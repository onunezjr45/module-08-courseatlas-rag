"""Validated API contracts for a local course-note RAG service."""
from typing import Literal
from pydantic import BaseModel, Field, field_validator
from config import settings


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000, examples=["Which Python library validates request body fields in FastAPI?"])
    n_results: int = Field(default=settings.MAX_RESULTS, ge=1, le=10)
    max_distance: float = Field(default=settings.CONFIDENCE_THRESHOLD, gt=0, le=2, allow_inf_nan=False)

    @field_validator("question", mode="before")
    @classmethod
    def trim_question(cls, value):
        return value.strip() if isinstance(value, str) else value


class Source(BaseModel):
    label: str
    source_file: str
    chunk_index: int
    text: str
    distance: float


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    confidence: Literal["high", "medium", "low"]
    chunks_retrieved: int
    model: str
    warnings: list[str] = Field(default_factory=list)


class StatsResponse(BaseModel):
    document_count: int
    chunk_count: int
    embedding_model: str
    model: str


class IngestResponse(StatsResponse):
    status: Literal["indexed"] = "indexed"


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    chromadb: Literal["up", "down"]
    ollama: Literal["connected", "down"]
    model: str
    details: list[str] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    detail: str


class RootResponse(BaseModel):
    message: str
    status: Literal["running"] = "running"
    docs: str = "/docs"

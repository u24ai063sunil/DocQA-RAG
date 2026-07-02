"""
Pydantic schemas for API request/response validation.

Design notes:
- Keeping schemas separate from route handlers (main.py) and from internal
  dataclasses (rag/chain.py's Citation/RAGResponse) is a deliberate layering
  choice: internal domain objects can evolve independently of the public
  API contract. main.py is responsible for converting between the two
  (e.g. RAGResponse -> QueryResponse) rather than leaking internal types
  directly onto the wire.
- Every response model has explicit field descriptions so FastAPI's
  auto-generated OpenAPI docs (/docs) are actually useful, not just a
  bare field list.
"""

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


# --- Enums ---


class IngestionStatus(str, Enum):
    """Lifecycle states for an uploaded document moving through async ingestion."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


# --- Auth ---


class UserCreate(BaseModel):
    username: str = Field(..., min_length=3, max_length=50)
    password: str = Field(..., min_length=8)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in_minutes: int


# --- Document upload / ingestion ---


class UploadResponse(BaseModel):
    doc_id: str = Field(..., description="Unique identifier assigned to the uploaded document")
    filename: str
    status: IngestionStatus = Field(
        default=IngestionStatus.PENDING,
        description="Ingestion begins asynchronously; poll /documents/{doc_id}/status for progress",
    )


class DocumentStatusResponse(BaseModel):
    doc_id: str
    filename: str
    status: IngestionStatus
    chunk_count: int | None = Field(
        default=None, description="Number of chunks created once ingestion completes"
    )
    error_message: str | None = Field(
        default=None, description="Populated only if status == FAILED"
    )
    updated_at: datetime


# --- Query / RAG ---


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=20,
        description="Number of chunks to retrieve; falls back to server default if omitted",
    )


class CitationResponse(BaseModel):
    source_filename: str
    doc_id: str
    chunk_index: int
    excerpt: str


class QueryResponse(BaseModel):
    answer: str
    citations: list[CitationResponse]
    cached: bool = Field(
        default=False, description="True if this response was served from cache"
    )
"""
FastAPI application entrypoint.

Design notes:
- Routes stay thin: they parse/validate input (via Pydantic schemas),
  delegate to the appropriate module (auth, ingestion, rag, caching), and
  shape the response. Business logic lives in those modules, not here —
  keeps main.py readable as the number of endpoints grows.
- Document ingestion is async: /documents/upload returns immediately with
  status=PENDING and does the actual load->chunk->embed work in a
  FastAPI BackgroundTask, so a large PDF doesn't block the request thread
  for the duration of embedding. Status is polled via a separate endpoint.
  (Note: BackgroundTasks run in-process; a Celery/RQ worker queue is the
  natural next step for true horizontal scaling of ingestion — called out
  as a stretch goal in the README.)
- Document status is tracked in an in-memory dict here for simplicity.
  In production this would be a real table (e.g. Postgres) so status
  survives a process restart — same "swap the store, keep the interface"
  pattern used in auth.py's user store.
"""

import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, UploadFile, status
from fastapi.security import OAuth2PasswordRequestForm

from auth import TokenData, authenticate_user, create_access_token, create_user, get_current_user
from caching import get_cache_manager
from config import get_settings
from ingestion import chunk_documents, load_document
from ingestion.loader import UnsupportedFileTypeError
from models.schemas import (
    CitationResponse,
    DocumentStatusResponse,
    IngestionStatus,
    QueryRequest,
    QueryResponse,
    TokenResponse,
    UploadResponse,
    UserCreate,
)
from rag.chain import get_rag_chain
from rate_limiter import enforce_rate_limit
from vectorstore import get_vector_store_manager

app = FastAPI(
    title="DocQA-RAG",
    description="RAG-based document Q&A backend built with LangChain + FastAPI",
    version="0.1.0",
)

# In-memory document status tracking. Key: doc_id.
# Swap for a real DB table in production — see module docstring.
_DOCUMENT_STATUS: dict[str, DocumentStatusResponse] = {}

UPLOAD_DIR = Path("./uploaded_files")
UPLOAD_DIR.mkdir(exist_ok=True)


# --- Health ---


@app.get("/health", tags=["health"])
async def health_check():
    return {"status": "ok", "app": get_settings().app_name}


# --- Auth ---


@app.post("/auth/register", status_code=status.HTTP_201_CREATED, tags=["auth"])
async def register(user: UserCreate):
    try:
        create_user(user.username, user.password)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e))
    return {"message": f"User '{user.username}' created successfully"}


@app.post("/auth/token", response_model=TokenResponse, tags=["auth"])
async def login(form_data: OAuth2PasswordRequestForm = Depends()):
    """
    OAuth2 password flow: exchange username/password for a JWT access token.
    Uses the standard form-encoded OAuth2PasswordRequestForm (not JSON) so
    it's compatible with FastAPI's auto-generated /docs "Authorize" button.
    """
    if not authenticate_user(form_data.username, form_data.password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    settings = get_settings()
    token = create_access_token(form_data.username)
    return TokenResponse(
        access_token=token,
        expires_in_minutes=settings.access_token_expire_minutes,
    )


# --- Document ingestion ---


def _run_ingestion(doc_id: str, file_path: str, filename: str) -> None:
    """
    The actual ingestion work, run as a background task: load -> chunk ->
    embed -> store. Any failure here is caught and reflected in
    _DOCUMENT_STATUS rather than raised, since there's no request context
    left to raise an HTTPException into by the time a background task runs.
    """
    try:
        _DOCUMENT_STATUS[doc_id].status = IngestionStatus.PROCESSING

        documents = load_document(file_path, doc_id)
        chunks = chunk_documents(documents)

        vector_store = get_vector_store_manager()
        vector_store.add_documents(chunks)

        _DOCUMENT_STATUS[doc_id] = DocumentStatusResponse(
            doc_id=doc_id,
            filename=filename,
            status=IngestionStatus.COMPLETED,
            chunk_count=len(chunks),
            updated_at=datetime.now(timezone.utc),
        )
    except Exception as e:  # noqa: BLE001 — deliberately broad: any failure must update status
        _DOCUMENT_STATUS[doc_id] = DocumentStatusResponse(
            doc_id=doc_id,
            filename=filename,
            status=IngestionStatus.FAILED,
            error_message=str(e),
            updated_at=datetime.now(timezone.utc),
        )


@app.post(
    "/documents/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["documents"],
)
async def upload_document(
    file: UploadFile,
    background_tasks: BackgroundTasks,
    user: TokenData = Depends(get_current_user),
):
    settings = get_settings()
    extension = Path(file.filename).suffix.lower()
    if extension not in settings.allowed_extensions:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type '{extension}'. Allowed: {settings.allowed_extensions}",
        )

    doc_id = str(uuid.uuid4())
    dest_path = UPLOAD_DIR / f"{doc_id}{extension}"

    # Read + write in one pass; size check happens before we commit to disk
    # to avoid partially writing an oversized file.
    contents = await file.read()
    size_mb = len(contents) / (1024 * 1024)
    if size_mb > settings.max_upload_size_mb:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds max size of {settings.max_upload_size_mb}MB",
        )
    dest_path.write_bytes(contents)

    _DOCUMENT_STATUS[doc_id] = DocumentStatusResponse(
        doc_id=doc_id,
        filename=file.filename,
        status=IngestionStatus.PENDING,
        updated_at=datetime.now(timezone.utc),
    )

    try:
        background_tasks.add_task(_run_ingestion, doc_id, str(dest_path), file.filename)
    except UnsupportedFileTypeError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))

    return UploadResponse(doc_id=doc_id, filename=file.filename, status=IngestionStatus.PENDING)


@app.get(
    "/documents/{doc_id}/status",
    response_model=DocumentStatusResponse,
    tags=["documents"],
)
async def get_document_status(doc_id: str, user: TokenData = Depends(get_current_user)):
    status_entry = _DOCUMENT_STATUS.get(doc_id)
    if status_entry is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")
    return status_entry


# --- Query (RAG) ---


@app.post(
    "/query",
    response_model=QueryResponse,
    tags=["query"],
    dependencies=[Depends(enforce_rate_limit)],
)
async def query_documents(
    request: QueryRequest,
    user: TokenData = Depends(get_current_user),
):
    """
    Ask a question over the ingested document corpus.

    Flow: check cache -> on miss, run the RAG chain -> write result to
    cache -> return. Rate limiting is enforced via the `dependencies=`
    list, which runs BEFORE this function body executes, so a
    rate-limited request never reaches the (more expensive) cache/LLM logic.
    """
    settings = get_settings()
    top_k = request.top_k or settings.retrieval_top_k

    cache = get_cache_manager()
    cached_response = cache.get(request.question, top_k)
    if cached_response is not None:
        return QueryResponse(
            answer=cached_response.answer,
            citations=[CitationResponse(**vars(c)) for c in cached_response.citations],
            cached=True,
        )

    rag_chain = get_rag_chain()
    response = rag_chain.answer(request.question, k=top_k)
    cache.set(request.question, top_k, response)

    return QueryResponse(
        answer=response.answer,
        citations=[CitationResponse(**vars(c)) for c in response.citations],
        cached=False,
    )
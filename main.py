"""
main.py — RAG QnA Chatbot API

FastAPI application exposing the document ingestion endpoint.
Auto-generates interactive Swagger docs at: http://localhost:8000/docs
"""

import asyncio
from contextlib import asynccontextmanager
from typing import List
import os
import uuid
import logging
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

load_dotenv()  # must be before any GCP client initialization

# Configure global logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

from src.services.user_service import UserService
from src.services.ingestion_service import IngestionService
from src.services.query_service import QueryService
from src.services.validation_service import FileValidationService
from src.services.parser_router import ParserRouter
from src.services.chunker import TokenChunker
from src.domain.query_models import QueryRequest, QueryResponse
from src.infrastructure.storage.gcs_storage_provider import GCSStorageProvider
from src.infrastructure.vector_stores.bigquery_vector_store import BigQueryVectorStore
from src.infrastructure.embeddings.vertex_embedding_provider import VertexAIEmbeddingProvider
from src.infrastructure.embeddings.openai_embedding_provider import OpenAIEmbeddingProvider

# ---------------------------------------------------------------------------
# Valid LLM model identifiers accepted in the upload request
# ---------------------------------------------------------------------------
VALID_PROVIDERS = {"openai", "anthropic", "google"}


# ---------------------------------------------------------------------------
# Lifespan — initialise shared services once at startup
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialises all shared service instances once when the server starts."""
    vector_store = BigQueryVectorStore()

    # Both providers are initialised at startup and reused across requests
    app.state.google_embedding_provider = VertexAIEmbeddingProvider()
    app.state.openai_embedding_provider  = OpenAIEmbeddingProvider()

    app.state.user_service = UserService()
    app.state.ingestion_service = IngestionService(
        validation_service=FileValidationService(),
        parser_router=ParserRouter(),
        chunker=TokenChunker(),
        storage_provider=GCSStorageProvider(),
        vector_store=vector_store,
    )
    app.state.query_service = QueryService(
        vector_store=vector_store,
    )
    yield
    # Shutdown — nothing to clean up for now


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(
    title="RAG QnA Chatbot API",
    description=(
        "REST API for uploading documents and asking questions using "
        "Retrieval-Augmented Generation (RAG).\n\n"
        "**Authorization:** Upload requests must include a pre-registered `user_id` and `email`.\n\n"
        "**Supported file types:** PDF, DOCX, TXT\n\n"
        "**Supported LLM service providers:** `openai`, `anthropic`, `google`"
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Embedding provider routing helper
# ---------------------------------------------------------------------------
def _resolve_embedding_provider(service_provider: str, state):
    """
    Maps service_provider → (provider_instance, provider_name, embedding_version).

      google            → VertexAIEmbeddingProvider  (v1, 768 dims)
      openai/anthropic  → OpenAIEmbeddingProvider    (v2, 1536 dims)
    """
    if service_provider == "google":
        return (
            state.google_embedding_provider,
            "google",
            os.getenv("VERTEX_EMBEDDING_VERSION", "v1"),
        )
    else:  # openai or anthropic
        return (
            state.openai_embedding_provider,
            "openai",
            os.getenv("OPENAI_EMBEDDING_VERSION", "v2"),
        )
# ---------------------------------------------------------------------------
# GET /session_id — Generate a Session ID automatically for the client
# ---------------------------------------------------------------------------
@app.get("/session_id",tags=["Session-Id"],)
async def generate_session_id():
    """
    Generates and returns a fresh, unique session_id string for client session tracking.
    """
    return {
        "session_id": str(uuid.uuid4())
    }

# ---------------------------------------------------------------------------
# POST /upload — Upload one or more documents
# ---------------------------------------------------------------------------
@app.post(
    "/upload",
    summary="Upload documents for indexing",
    description=(
        "Uploads one or more documents. All files are processed **in parallel** "
        "(validate → parse → chunk → embed → store).\n\n"
        "Processing is **synchronous** — the response is returned only after all "
        "files have been fully indexed. This means chunk counts and embedding costs "
        "are available in the response immediately.\n\n"
        "**Authorization:** Both `user_id` and `email` must match a pre-registered entry."
    ),
    tags=["Document Ingestion"],
    responses={
        200: {"description": "All or some files processed successfully"},
        400: {"description": "Invalid model or missing fields"},
        403: {"description": "Unauthorized user"},
    },
    openapi_extra={
        "requestBody": {
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "properties": {
                            "user_id": {
                                "type": "string",
                                "description": "Pre-registered user ID (e.g. usr_001)"
                            },
                            "session_id": {
                                "type": "string",
                                "description": "The session boundary ID for this upload"
                            },
                            "email": {
                                "type": "string",
                                "description": "Email linked to this user ID"
                            },
                            "service_provider": {
                                "type": "string",
                                "description": "LLM service provider preference: 'openai', 'anthropic', or 'google'",
                                "enum": ["openai", "anthropic", "google"]
                            },
                            "files": {
                                "type": "array",
                                "items": {
                                    "type": "string",
                                    "format": "binary"
                                },
                                "description": "One or more files to upload (PDF, DOCX, TXT)"
                            }
                        },
                        "required": ["user_id", "session_id", "email", "service_provider", "files"]
                    }
                }
            },
            "required": True
        }
    },
)
async def upload_documents(
    user_id: str = Form(..., description="Pre-registered user ID (e.g. usr_001)"),
    session_id: str = Form(..., description="The session boundary ID for this upload"),
    email: str = Form(..., description="Email linked to this user ID"),
    service_provider: str = Form(..., description="LLM service provider preference: 'openai', 'anthropic', or 'google'"),
    files: List[UploadFile] = File(..., description="One or more files to upload (PDF, DOCX, TXT)"),
):
    user_service: UserService = app.state.user_service
    ingestion_service: IngestionService = app.state.ingestion_service

    # ── 1. User Validation ────────────────────────────────────────────────
    if not user_service.validate(user_id, email):
        raise HTTPException(
            status_code=403,
            detail={
                "success": False,
                "error_code": "UNAUTHORIZED_USER",
                "message": (
                    f"User '{user_id}' is not authorized or the email does not match. "
                    "Contact your administrator to be added to the allowlist."
                ),
            },
        )

    # ── 2. Service Provider Validation ───────────────────────────────────────
    if service_provider not in VALID_PROVIDERS:
        raise HTTPException(
            status_code=400,
            detail={
                "success": False,
                "error_code": "INVALID_SERVICE_PROVIDER",
                "message": (
                    f"Service provider '{service_provider}' is not supported. "
                    f"Choose from: {', '.join(sorted(VALID_PROVIDERS))}"
                ),
            },
        )

    # ── 3. Read All File Bytes (async) ────────────────────────────────────
    file_data: List[tuple] = []
    for upload_file in files:
        raw_bytes = await upload_file.read()
        file_data.append((upload_file.filename or "unknown_file", raw_bytes))

    # ── 4. Resolve Embedding Provider ────────────────────────────────
    embedding_provider, embedding_provider_name, _ = _resolve_embedding_provider(
        service_provider, app.state
    )

    # ── 5. Process All Files in Parallel (blocking — run in thread) ───────
    #    asyncio.to_thread() runs process_files_parallel in a thread pool so
    #    the FastAPI event loop is never blocked while files are being processed.
    results = await asyncio.to_thread(
        ingestion_service.process_files_parallel,
        user_id,
        session_id,
        service_provider,
        embedding_provider_name,
        embedding_provider,
        file_data,
    )

    # ── 6. Build Response ─────────────────────────────────────────────────
    per_file = results["per_file"]
    successful = {
        fname: data
        for fname, data in per_file.items()
        if "error" not in data
    }
    failed = {
        fname: data["error"]
        for fname, data in per_file.items()
        if "error" in data
    }

    return {
        "success": len(successful) > 0,
        "message": (
            f"{len(successful)} file(s) processed and indexed successfully."
            + (f" {len(failed)} file(s) failed." if failed else "")
        ),
        "user_id": user_id,
        "files_uploaded": len(successful),
        "results": {
            fname: {
                "document_id": data["document_id"],
                "chunks":      data["chunks"],
                "cost_usd":  data["cost_usd"],
            }
            for fname, data in successful.items()
        },
        "total_cost_usd": results["total_cost_usd"],
        "errors": failed,
    }


# ---------------------------------------------------------------------------
# GET /status/{session_id} — Poll ingestion status
# ---------------------------------------------------------------------------
@app.get(
    "/status/{session_id}",
    summary="Get session ingestion status",
    description="Returns the aggregated processing status of all uploaded documents in a session.",
    tags=["Document Ingestion"],
)
def get_status(session_id: str):
    ingestion_service: IngestionService = app.state.ingestion_service
    return ingestion_service.get_job_status(session_id)


# ---------------------------------------------------------------------------
# GET /health — Health check
# ---------------------------------------------------------------------------
@app.get(
    "/health",
    summary="Health check",
    tags=["System"],
)
def health():
    return {"status": "healthy", "version": "1.0.0"}


# ---------------------------------------------------------------------------
# POST /query — Retrieve top-k relevant chunks for a user query
# ---------------------------------------------------------------------------
@app.post(
    "/query",
    response_model=QueryResponse,
    summary="Query documents for relevant chunks",
    description=(
        "Embeds the user query and retrieves the top-k most similar chunks "
        "from BigQuery using vector search across **all uploaded documents**.\n\n"
        "**Similarity threshold:** Chunks scoring ≥ 0.7 are returned as high-confidence. "
        "If none meet the threshold, all top-k chunks are returned with "
        "`low_confidence: true`.\n\n"
        "**Authorization:** Both `user_id` and `email` must match a pre-registered entry.\n\n"
        "**thread_id:** Must be a valid `document_id` from a completed upload."
    ),
    tags=["Query"],
    responses={
        200: {"description": "Retrieved chunks returned successfully"},
        400: {"description": "Invalid request (empty query, bad top_k, document not ready)"},
        403: {"description": "Unauthorized user"},
        404: {"description": "thread_id not found"},
    },
)
async def query_documents(request: QueryRequest):
    user_service:  UserService         = app.state.user_service
    query_service: QueryService        = app.state.query_service
    vector_store:  BigQueryVectorStore = app.state.ingestion_service.vector_store

    # ── 1. User Validation ─────────────────────────────────────────────
    if not user_service.validate(request.user_id, request.email):
        raise HTTPException(
            status_code=403,
            detail={
                "success": False,
                "error_code": "UNAUTHORIZED_USER",
                "message": (
                    f"User '{request.user_id}' is not authorized or the email does not match. "
                    "Contact your administrator to be added to the allowlist."
                ),
            },
        )

    # ── 2. top_k Validation ─────────────────────────────────────────
    if not (1 <= request.top_k <= 20):
        raise HTTPException(
            status_code=400,
            detail={
                "success": False,
                "error_code": "INVALID_TOP_K",
                "message": "top_k must be between 1 and 20.",
            },
        )

    # ── 3. Query Text Validation ─────────────────────────────────────
    if not request.query.strip():
        raise HTTPException(
            status_code=400,
            detail={
                "success": False,
                "error_code": "EMPTY_QUERY",
                "message": "Query text must not be empty.",
            },
        )

    # ── 4. session_id Validation ───────────────────────────────────────
    job = vector_store.get_job(request.session_id)
    if not job:
        raise HTTPException(
            status_code=404,
            detail={
                "success": False,
                "error_code": "DOCUMENT_NOT_FOUND",
                "message": f"No session mapping found with session_id '{request.session_id}'.",
            },
        )
    if job["status"] != "completed":
        raise HTTPException(
            status_code=400,
            detail={
                "success": False,
                "error_code": "DOCUMENT_NOT_READY",
                "message": (
                    f"Session '{request.session_id}' is not ready for querying. "
                    f"Current status: '{job['status']}'. Wait for status = 'completed'."
                ),
            },
        )

    # ── 5. Resolve Embedding Provider for This Document ──────────────────
    #    Use the embedding_provider stored at ingest time so query vectors
    #    always live in the same space as the indexed document chunks.
    doc_embedding_provider_name = job.get("embedding_provider") or "google"
    embedding_provider, _, embedding_version = _resolve_embedding_provider(
        doc_embedding_provider_name, app.state
    )

    # ── 6. Run Retrieval Pipeline ────────────────────────────────────────
    result = await asyncio.to_thread(
        query_service.query,
        request.session_id,
        request.query,
        request.top_k,
        embedding_provider,
        embedding_version,
        request.service_provider,
        request.model_name
    )

    # ── 6. Build Response ─────────────────────────────────────────────
    return QueryResponse(
        query=request.query,
        session_id=request.session_id,
        answer=result["answer"],
        cost_usd=result["cost_usd"]
    )


# ---------------------------------------------------------------------------
# GET /session/{session_id}/history — Chat History
# ---------------------------------------------------------------------------
@app.get("/session/{session_id}/history")
async def get_session_history(session_id: str):
    """
    Returns the conversation history and total cost for a session thread.
    """
    vector_store = app.state.ingestion_service.vector_store
    
    # Run BigQuery fetch in parallel thread
    history_arr = await asyncio.to_thread(
        vector_store.get_session_history,
        session_id,
        100 # Maximum to fetch
    )
    
    total_cost = sum([row.get("cost_usd", 0.0) for row in history_arr])
    
    return {
        "session_id": session_id,
        "total_cost_usd": total_cost,
        "history": history_arr
    }



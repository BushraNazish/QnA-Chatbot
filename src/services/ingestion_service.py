import uuid
import io
import os
import threading
import concurrent.futures
from typing import BinaryIO, List, Tuple, Dict, Any

from src.services.validation_service import FileValidationService
from src.services.parser_router import ParserRouter
from src.services.chunker import TokenChunker
from src.services.deduplicator import ChunkDeduplicator
from src.interfaces.storage import StorageProvider
from src.interfaces.vector_store import VectorStoreProvider
from src.interfaces.embedding import EmbeddingProvider

# Vertex AI text-embedding-004 pricing: $0.000025 per 1,000 characters
# Approximation: 1 token ≈ 4 characters
_VERTEX_COST_PER_1K_CHARS = float(os.getenv("VERTEX_EMBEDDING_COST_PER_1K_CHARS", "0.000025"))

# OpenAI text-embedding-3-small pricing: $0.00002 per 1,000 tokens
_OPENAI_COST_PER_1K_TOKENS = float(os.getenv("OPENAI_EMBEDDING_COST_PER_1K_TOKENS", "0.00002"))

_MAX_CONCURRENT_EMBEDDING_CALLS = int(os.getenv("MAX_CONCURRENT_EMBEDDING_CALLS", "3"))


class IngestionService:
    def __init__(
        self,
        validation_service: FileValidationService,
        parser_router: ParserRouter,
        chunker: TokenChunker,
        storage_provider: StorageProvider,
        vector_store: VectorStoreProvider,
    ):
        self.validation_service = validation_service
        self.parser_router = parser_router
        self.chunker = chunker
        self.storage_provider = storage_provider
        self.vector_store = vector_store
        self.deduplicator = ChunkDeduplicator()

        # Thread pool — used for parallel file processing
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=5)

        # Semaphore — limits how many files can call the embedding API simultaneously
        # Prevents hitting rate limits when processing multiple files at once
        self._embedding_semaphore = threading.Semaphore(_MAX_CONCURRENT_EMBEDDING_CALLS)

    # ------------------------------------------------------------------
    # Status query — used by GET /status/{session_id} endpoint
    # ------------------------------------------------------------------
    def get_job_status(self, session_id: str) -> dict:
        """Returns the current aggregated ingestion status for a given session_id."""
        status = self.vector_store.get_job_status(session_id)
        return {"session_id": session_id, "status": status}

    # ------------------------------------------------------------------
    # Multi-file parallel upload (POST /upload)
    # ------------------------------------------------------------------
    def process_files_parallel(
        self,
        user_id: str,
        session_id: str,
        model: str,
        embedding_provider_name: str,
        embedding_provider: EmbeddingProvider,
        files: List[Tuple[str, bytes]],
    ) -> Dict[str, Any]:
        """
        Processes all uploaded files in parallel using a ThreadPoolExecutor.
        Each file runs its own full pipeline (validate → parse → chunk → embed → store).
        Waits for ALL files to complete before returning — synchronous from the caller's view.

        Parallel safety:
          - Each file gets its own document_id — no shared state between threads
          - Embedding calls are rate-limited by _embedding_semaphore (default: 3 concurrent)

        Returns:
          {
            "per_file": {
              "invoice.pdf": {"thread_id": "...", "chunks": 47, "cost_usd": 0.0009},
              "contract.pdf": {"error": "Duplicate file content detected"}
            },
            "total_cost_usd": 0.0009
          }
        """
        # Submit one task per file to the thread pool
        futures: Dict[concurrent.futures.Future, str] = {}
        for file_name, raw_bytes in files:
            future = self.executor.submit(
                self._process_single_file,
                user_id, session_id, model, embedding_provider_name, embedding_provider, file_name, raw_bytes
            )
            futures[future] = file_name

        # Collect results as tasks complete
        per_file: Dict[str, Any] = {}
        total_cost = 0.0

        for future in concurrent.futures.as_completed(futures):
            fname = futures[future]
            try:
                result = future.result()
                per_file[fname] = result
                total_cost += result.get("cost_usd", 0.0)
            except Exception as exc:
                per_file[fname] = {"error": str(exc)}

        return {
            "per_file": per_file,
            "total_cost_usd": round(total_cost, 6),
        }

    # ------------------------------------------------------------------
    # Single-file pipeline (called per thread from process_files_parallel)
    # ------------------------------------------------------------------
    def _process_single_file(
        self,
        user_id: str,
        session_id: str,
        model: str,
        embedding_provider_name: str,
        embedding_provider: EmbeddingProvider,
        file_name: str,
        raw_bytes: bytes,
    ) -> Dict[str, Any]:
        """
        Full synchronous processing pipeline for a single file.
        Called by process_files_parallel in a separate thread.

        Pipeline: validate → duplicate check → store to GCS →
                  create job row → parse → chunk → deduplicate →
                  embed (semaphore) → store chunks → update status

        Returns:
          {"thread_id": document_id, "chunks": int, "cost_usd": float}

        Raises:
          ValueError on validation failure, duplicate detection, or processing errors.
        """
        document_id = str(uuid.uuid4())

        try:
            # ── 1. File Validation ────────────────────────────────────────
            file_stream = io.BytesIO(raw_bytes)
            validation_result = self.validation_service.validate_file(file_name, file_stream)
            if not validation_result.is_valid:
                raise ValueError(f"Validation failed: {validation_result.error_message}")

            # ── 2. Duplicate Detection ────────────────────────────────────
            if validation_result.file_hash and \
               self.vector_store.is_document_duplicate(validation_result.file_hash):
                raise ValueError("A file with identical content has already been uploaded.")

            # ── 3. Store Raw File to GCS ──────────────────────────────────
            gcs_path = f"{document_id}_{file_name}"
            self.storage_provider.upload_file(gcs_path, io.BytesIO(raw_bytes))

            # ── 4. Create Job Row in BigQuery (DML INSERT) ───────────────────────
            self.vector_store.store_job(
                document_id,
                session_id,
                validation_result.file_hash or "",
                user_id,
                file_name,
                model,
                embedding_provider_name,
            )

            # ── 5. Mark as Processing ─────────────────────────────────────
            self.vector_store.update_job_status(document_id, "processing")

            # ── 6. Parse Document ─────────────────────────────────────────
            extension = file_name.rsplit(".", 1)[-1].lower()
            initial_chunks = self.parser_router.extract(
                io.BytesIO(raw_bytes), extension, document_id
            )

            # ── 7. Token-Based Chunking (1024 tokens, 10% overlap) ───────────
            final_chunks = self.chunker.chunk_documents(initial_chunks)

            # ── 9. Chunk Deduplication & Session Mapping ──────────────────
            final_chunks = self.deduplicator.deduplicate(final_chunks)
            for chunk in final_chunks:
                chunk.metadata.session_id = session_id

            # ── 10. Split by Quality ──────────────────────────────────────
            high_quality = [c for c in final_chunks if not c.metadata.is_low_quality]
            low_quality  = [c for c in final_chunks if c.metadata.is_low_quality]

            # ── 11. Embed (Semaphore limits concurrent embedding API calls) ───
            with self._embedding_semaphore:
                embedded_chunks = embedding_provider.embed_chunks(high_quality)

            # ── 12. Store Chunks in BigQuery ──────────────────────────────
            self.vector_store.store_chunks(embedded_chunks + low_quality)

            # ── 13. Mark as Completed ─────────────────────────────────────
            self.vector_store.update_job_status(document_id, "completed")

            # ── 14. Calculate Embedding Cost ──────────────────────────────
            cost_usd = self._calculate_embedding_cost(high_quality, embedding_provider_name)

            return {
                "document_id": document_id,
                "chunks": len(final_chunks),
                "cost_usd": cost_usd,
            }

        except Exception as exc:
            # Best-effort: mark job as failed if it was already created
            try:
                self.vector_store.update_job_status(document_id, "failed", str(exc))
            except Exception:
                pass
            raise

    # ------------------------------------------------------------------
    # Cost calculation
    # ------------------------------------------------------------------
    @staticmethod
    def _calculate_embedding_cost(chunks: list, embedding_provider_name: str) -> float:
        """
        Estimates embedding cost from total token count.

        Google Vertex AI text-embedding-004: $0.000025 per 1,000 characters
          Approximation: 1 token ≈ 4 characters

        OpenAI text-embedding-3-small: $0.00002 per 1,000 tokens
        """
        total_tokens = sum(c.metadata.token_count for c in chunks)
        if embedding_provider_name == "google":
            estimated_chars = total_tokens * 4
            return round((estimated_chars / 1000) * _VERTEX_COST_PER_1K_CHARS, 6)
        else:  # openai / anthropic → OpenAI pricing
            return round((total_tokens / 1000) * _OPENAI_COST_PER_1K_TOKENS, 6)

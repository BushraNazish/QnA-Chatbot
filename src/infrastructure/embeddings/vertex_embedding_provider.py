import os
import math
import logging
from typing import List
from concurrent.futures import ThreadPoolExecutor, as_completed
from vertexai.language_models import TextEmbeddingModel
from vertexai import init as vertexai_init
from src.interfaces.embedding import EmbeddingProvider
from src.domain.entities import DocumentChunk

logger = logging.getLogger(__name__)

# Number of chunks to embed in parallel per batch (one API call per chunk)
_BATCH_SIZE = 50


class VertexAIEmbeddingProvider(EmbeddingProvider):
    def __init__(self):
        project_id = os.getenv("GCP_PROJECT_ID", os.getenv("DOC_AI_PROJECT_ID", ""))
        location = os.getenv("GCP_LOCATION", "asia-south1")
        self.model_name = os.getenv("VERTEX_EMBEDDING_MODEL", "text-embedding-004")
        self.embedding_version = os.getenv("VERTEX_EMBEDDING_VERSION", "v1")

        # Initialize Vertex AI SDK once at construction
        vertexai_init(project=project_id, location=location)
        self.model = TextEmbeddingModel.from_pretrained(self.model_name)

    # ------------------------------------------------------------------
    # 5.2 — L2 Normalization (applied to every vector, ingestion + query)
    # ------------------------------------------------------------------
    @staticmethod
    def _normalize(vector: List[float]) -> List[float]:
        """
        Divides each component by the L2 norm of the vector.
        Ensures cosine similarity and dot-product behave consistently.
        Returns vector unchanged if norm is zero (edge case: all-zero vector).
        """
        norm = math.sqrt(sum(x * x for x in vector))
        if norm == 0.0:
            return vector
        return [x / norm for x in vector]

    # ------------------------------------------------------------------
    # 5.1 — Batch ingestion embedding
    # ------------------------------------------------------------------
    def embed_chunks(self, chunks: List[DocumentChunk]) -> List[DocumentChunk]:
        """
        Generates L2-normalized Vertex AI embeddings for all provided chunks.

        Two-level concurrency strategy:
          - Outer loop: sequential batches of _BATCH_SIZE (default 50) chunks.
          - Inner loop: _BATCH_SIZE parallel threads, each calling get_embeddings()
            with exactly ONE chunk text (~1024 tokens per call).

        Sending one text per call keeps each request well within Vertex AI's
        20,000 token-per-request limit, regardless of how large the document is.
        Skips chunks with empty text safely.
        """
        # Safety guard — filter empty chunks
        valid_chunks = [c for c in chunks if c.chunk_text.strip()]
        total = len(valid_chunks)
        total_batches = math.ceil(total / _BATCH_SIZE) if total else 0

        logger.info(
            "[Embedding] Starting embedding for %d chunks → %d batch(es) of up to %d (model: %s, version: %s)",
            total, total_batches, _BATCH_SIZE, self.model_name, self.embedding_version
        )

        def _embed_single(chunk: DocumentChunk) -> DocumentChunk:
            """Embeds a single chunk in its own API call. Called in parallel."""
            logger.info(
                "[Embedding] Calling Vertex API → chunk_id=%s | seq_no=%s | tokens=%s",
                chunk.metadata.chunk_id, chunk.metadata.seq_no, chunk.metadata.token_count
            )
            try:
                response = self.model.get_embeddings([chunk.chunk_text])
                raw_vector = response[0].values
                chunk.embedding = self._normalize(raw_vector)
                chunk.metadata.embedding_model = self.model_name
                chunk.metadata.embedding_version = self.embedding_version
                logger.info(
                    "[Embedding] Vertex API success → chunk_id=%s | vector_dim=%d",
                    chunk.metadata.chunk_id, len(chunk.embedding)
                )
            except Exception as e:
                logger.error(
                    "[Embedding] API failed → chunk_id=%s | error=%s",
                    chunk.metadata.chunk_id, str(e)
                )
                raise
            return chunk

        for batch_num, batch_start in enumerate(range(0, total, _BATCH_SIZE), start=1):
            batch = valid_chunks[batch_start: batch_start + _BATCH_SIZE]
            logger.info(
                "[Embedding] Batch %d/%d → embedding %d chunks in parallel",
                batch_num, total_batches, len(batch)
            )

            # Fire one thread per chunk — all chunks in the batch run in parallel
            with ThreadPoolExecutor(max_workers=len(batch)) as executor:
                futures = {executor.submit(_embed_single, chunk): chunk for chunk in batch}
                for future in as_completed(futures):
                    future.result()  # Re-raises any exception from the thread

            logger.info(
                "[Embedding] Batch %d/%d complete",
                batch_num, total_batches
            )

        logger.info("[Embedding] All %d chunks embedded successfully", total)
        return valid_chunks

    # ------------------------------------------------------------------
    # 5.1 — Real-time query embedding (used by Part 6 retrieval)
    # ------------------------------------------------------------------
    def embed_query(self, query_text: str) -> List[float]:
        """
        Generates a single L2-normalized embedding for a user query.
        Uses the same active model + version as ingestion to ensure
        vectors live in the same embedding space.
        """
        logger.info(
            "[Embedding] Vertex query API call → model=%s | query_preview='%s'",
            self.model_name, query_text[:80].replace("\n", " ")
        )
        embeddings = self.model.get_embeddings([query_text])
        raw_vector = embeddings[0].values
        result = self._normalize(raw_vector)
        logger.info("[Embedding] Vertex query embedding complete → vector_dim=%d", len(result))
        return result

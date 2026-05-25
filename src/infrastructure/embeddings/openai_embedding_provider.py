import os
import math
import logging
from typing import List
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI
from src.interfaces.embedding import EmbeddingProvider
from src.domain.entities import DocumentChunk

logger = logging.getLogger(__name__)

# Number of chunks to embed in parallel per batch (one API call per chunk)
_BATCH_SIZE = 50


class OpenAIEmbeddingProvider(EmbeddingProvider):
    def __init__(self):
        self.model_name = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        self.embedding_version = os.getenv("OPENAI_EMBEDDING_VERSION", "v2")
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    # ------------------------------------------------------------------
    # L2 Normalization (same as Vertex AI provider — ensures consistent
    # cosine similarity behaviour in BigQuery VECTOR_SEARCH)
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
    # Batch ingestion embedding
    # ------------------------------------------------------------------
    def embed_chunks(self, chunks: List[DocumentChunk]) -> List[DocumentChunk]:
        """
        Generates L2-normalized OpenAI embeddings for all provided chunks.

        Two-level concurrency strategy:
          - Outer loop: sequential batches of _BATCH_SIZE (default 50) chunks.
          - Inner loop: _BATCH_SIZE parallel threads, each calling the OpenAI
            embeddings API with exactly ONE chunk text.

        OpenAI text-embedding-3-small has no per-request token limit issues
        at single-chunk level (~1024 tokens per call, limit is 8191).
        Skips chunks with empty text safely.
        """
        valid_chunks = [c for c in chunks if c.chunk_text.strip()]
        total = len(valid_chunks)
        total_batches = math.ceil(total / _BATCH_SIZE) if total else 0

        logger.info(
            "[Embedding] Starting OpenAI embedding for %d chunks → %d batch(es) of up to %d (model: %s, version: %s)",
            total, total_batches, _BATCH_SIZE, self.model_name, self.embedding_version
        )

        def _embed_single(chunk: DocumentChunk) -> DocumentChunk:
            """Embeds a single chunk in its own API call. Called in parallel."""
            logger.info(
                "[Embedding] Calling OpenAI API → chunk_id=%s | seq_no=%s | tokens=%s",
                chunk.metadata.chunk_id, chunk.metadata.seq_no, chunk.metadata.token_count
            )
            try:
                response = self.client.embeddings.create(
                    model=self.model_name,
                    input=chunk.chunk_text,
                )
                raw_vector = response.data[0].embedding
                chunk.embedding = self._normalize(raw_vector)
                chunk.metadata.embedding_model = self.model_name
                chunk.metadata.embedding_version = self.embedding_version
                logger.info(
                    "[Embedding] OpenAI API success → chunk_id=%s | vector_dim=%d",
                    chunk.metadata.chunk_id, len(chunk.embedding)
                )
            except Exception as e:
                logger.error(
                    "[Embedding] OpenAI API failed → chunk_id=%s | error=%s",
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

            logger.info("[Embedding] Batch %d/%d complete", batch_num, total_batches)

        logger.info("[Embedding] All %d chunks embedded successfully (OpenAI)", total)
        return valid_chunks

    # ------------------------------------------------------------------
    # Real-time query embedding (used by query endpoint)
    # ------------------------------------------------------------------
    def embed_query(self, query_text: str) -> List[float]:
        """
        Generates a single L2-normalized embedding for a user query.
        Uses the same model + version as ingestion to ensure vectors
        live in the same embedding space.
        """
        logger.info(
            "[Embedding] OpenAI query API call → model=%s | query_preview='%s'",
            self.model_name, query_text[:80].replace("\n", " ")
        )
        response = self.client.embeddings.create(
            model=self.model_name,
            input=query_text,
        )
        raw_vector = response.data[0].embedding
        result = self._normalize(raw_vector)
        logger.info("[Embedding] OpenAI query embedding complete → vector_dim=%d", len(result))
        return result

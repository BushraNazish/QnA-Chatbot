from abc import ABC, abstractmethod
from typing import List, Dict, Any
from src.domain.entities import DocumentChunk

class VectorStoreProvider(ABC):
    @abstractmethod
    def store_chunks(self, chunks: List[DocumentChunk]):
        """Stores a list of document chunks into the vector store.
        Low-quality chunks (is_low_quality=True) are stored with embedding=None
        for audit traceability without polluting ANN vector index."""
        pass

    @abstractmethod
    def store_job(self, document_id: str, file_hash: str, user_id: str = "", file_name: str = "", model: str = "") -> None:
        """Creates the initial ingestion_jobs row with file_hash, user_id, file_name, and model
        at upload time. Separated from update_job_status to ensure file_hash is always persisted."""
        pass

    @abstractmethod
    def update_job_status(self, document_id: str, status: str, error_message: str = None):
        """Updates status on an existing ingestion_jobs row (pending→processing→completed/failed)."""
        pass

    @abstractmethod
    def get_job_status(self, document_id: str) -> str:
        """Retrieves the current job processing status. Returns 'not_found' if no row exists."""
        pass

    @abstractmethod
    def is_document_duplicate(self, file_hash: str) -> bool:
        """Queries ingestion_jobs.file_hash to detect duplicate uploads before processing."""
        pass

    @abstractmethod
    def search_chunks(self, query_vector: List[float], top_k: int = 20) -> List[Dict[str, Any]]:
        """
        Searches document_chunks for the top_k most similar chunks to query_vector.
        Scoped to ACTIVE_EMBEDDING_VERSION to prevent cross-model vector mixing.
        Returns flat row dicts with chunk_text, chunk_id, document_id, score, and
        citation fields (section_title, chunk_type, table_json, image_index).
        Called by Part 6 retrieval runner.
        """
        pass

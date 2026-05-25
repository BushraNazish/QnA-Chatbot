from abc import ABC, abstractmethod
from typing import List
from src.domain.entities import DocumentChunk

class EmbeddingProvider(ABC):
    @abstractmethod
    def embed_chunks(self, chunks: List[DocumentChunk]) -> List[DocumentChunk]:
        """Takes a list of chunks, generates embeddings, and populates the embedding field."""
        pass

    @abstractmethod
    def embed_query(self, query_text: str) -> List[float]:
        """
        Generates a single L2-normalized embedding for a user query at retrieval time.
        Returns a flat List[float] vector ready for VECTOR_SEARCH.
        """
        pass

from abc import ABC, abstractmethod
from typing import List, BinaryIO
from src.domain.entities import DocumentChunk

class DocumentParser(ABC):
    @abstractmethod
    def extract_chunks(self, file_stream: BinaryIO, document_id: str) -> List[DocumentChunk]:
        """
        Extracts content from a file and breaks it into initial granular chunks 
        (e.g., separating pages, tables and text blocks) before semantic chunking.
        """
        pass

import re
import hashlib
from typing import List
from src.domain.entities import DocumentChunk

class ChunkDeduplicator:
    @staticmethod
    def _normalize(text: str) -> str:
        """
        Natively lowers case constraints and violently strips erratic spacing
        formatting ensuring string hashing parity.
        """
        text = text.lower()
        return re.sub(r'\s+', ' ', text).strip()

    def deduplicate(self, chunks: List[DocumentChunk]) -> List[DocumentChunk]:
        seen_hashes = set()
        unique_chunks = []
        
        for chunk in chunks:
            normalized_text = self._normalize(chunk.chunk_text)
            chunk_hash = hashlib.sha256(normalized_text.encode('utf-8')).hexdigest()
            
            if chunk_hash not in seen_hashes:
                seen_hashes.add(chunk_hash)
                unique_chunks.append(chunk)

        # Traces deduplication limits logging the amount of chunks safely collapsed
        return unique_chunks

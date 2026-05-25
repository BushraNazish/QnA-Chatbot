import chardet
from typing import List, BinaryIO
from src.interfaces.parser import DocumentParser
from src.domain.entities import DocumentChunk, ChunkMetadata

class TxtParser(DocumentParser):
    def extract_chunks(self, file_stream: BinaryIO, document_id: str) -> List[DocumentChunk]:
        raw_bytes = file_stream.read()
        
        # Intelligently Detect encoding via chardet
        detection = chardet.detect(raw_bytes)
        encoding = detection['encoding'] if detection['confidence'] > 0.5 else 'utf-8'
        
        try:
            text = raw_bytes.decode(encoding, errors='replace').strip()
        except LookupError:
            # Absolute fallback if chardet determines an unsupported/weird codec string
            text = raw_bytes.decode('utf-8', errors='replace').strip()
            
        chunks = []
        if text:
            metadata = ChunkMetadata(
                chunk_id=f"{document_id}_text1",
                document_id=document_id,
                seq_no=1,
                chunk_type="text",
                token_count=0
            )
            chunks.append(DocumentChunk(metadata=metadata, chunk_text=text))
            
        return chunks

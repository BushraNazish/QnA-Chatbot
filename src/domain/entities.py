from pydantic import BaseModel, ConfigDict
from typing import Optional, List
from datetime import datetime

class DocumentInfo(BaseModel):
    document_id: str
    document_name: str
    document_type: str
    upload_timestamp: datetime
    
class ChunkMetadata(BaseModel):
    chunk_id: str
    document_id: str
    session_id: str = ""
    page_id: List[int] = []
    seq_no: int
    image_index: Optional[int] = None
    section_title: Optional[str] = None
    subsection_title: Optional[str] = None
    chunk_type: str  # text, table, image
    token_count: int
    is_low_quality: bool = False
    embedding_model: str = "text-embedding-004"
    embedding_version: str = "v1"

class DocumentChunk(BaseModel):
    metadata: ChunkMetadata
    chunk_text: str
    embedding: Optional[List[float]] = None
    table_json: Optional[str] = None

class ValidationResult(BaseModel):
    model_config = ConfigDict(frozen=True)
    is_valid: bool
    error_message: Optional[str] = None
    warnings: List[str] = []
    file_hash: Optional[str] = None

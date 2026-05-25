from pydantic import BaseModel
from typing import List


class QueryRequest(BaseModel):
    user_id:          str
    email:            str
    session_id:       str
    query:            str
    service_provider: str
    model_name:       str
    top_k:            int = 5


class ChunkResult(BaseModel):
    rank:             int
    chunk_text:       str
    document_name:    str
    chunk_type:       str        # "text", "table", "image"
    similarity_score: float


class QueryResponse(BaseModel):
    query:          str
    session_id:     str
    answer:         str
    cost_usd:       float

import tiktoken
from typing import List
from src.domain.entities import DocumentChunk, ChunkMetadata


class TokenChunker:
    """
    Token-based sliding window chunker.

    Strategy:
    - All text-type chunks from a document are merged into one flat token stream.
    - A 1024-token window slides across the stream with 10% overlap (102 tokens).
    - Each window becomes one output DocumentChunk.
    - Table and image chunks pass through unchanged (atomic — never split).

    page_id tracking:
    - PDF: each window is tagged with the list of page numbers it spans
      (e.g. [2, 3] if the window starts on page 2 and ends on page 3).
    - DOCX / TXT: page_id = [] (no page info available in those formats).
    """

    CHUNK_SIZE: int = 1024
    OVERLAP:    int = int(CHUNK_SIZE * 0.10)   # 102 tokens
    STEP:       int = CHUNK_SIZE - OVERLAP      # 922 tokens

    def __init__(self, model: str = "cl100k_base"):
        try:
            self.tokenizer = tiktoken.get_encoding(model)
        except Exception:
            self.tokenizer = tiktoken.get_encoding("cl100k_base")

    def chunk_documents(self, documents: List[DocumentChunk]) -> List[DocumentChunk]:
        """
        Splits text chunks into 1024-token windows (10% overlap).
        Tables and images are returned unchanged at the end of the list.

        Args:
            documents: Parser output — mix of text, table, and image DocumentChunks.

        Returns:
            List of DocumentChunks ready for deduplication and embedding.
        """
        text_chunks   = [d for d in documents if d.metadata.chunk_type == "text"]
        atomic_chunks = [d for d in documents if d.metadata.chunk_type != "text"]

        if not text_chunks:
            return atomic_chunks

        document_id = text_chunks[0].metadata.document_id
        embedding_model   = text_chunks[0].metadata.embedding_model
        embedding_version = text_chunks[0].metadata.embedding_version

        # ── Build one flat token stream across ALL text chunks ──────────────────
        # Also build a parallel list: for token[i], which page_id list does it belong to?
        # PDF:  page_id = [page_num]  e.g. [2]
        # DOCX / TXT: page_id = []
        all_tokens: List[int] = []
        page_at_token: List[List[int]] = []

        for chunk in text_chunks:
            tokens = self.tokenizer.encode(chunk.chunk_text + "\n\n")
            all_tokens.extend(tokens)
            page_at_token.extend([chunk.metadata.page_id] * len(tokens))

        if not all_tokens:
            return atomic_chunks

        # ── Slide 1024-token window with 922-token step ────────────────────────
        output: List[DocumentChunk] = []
        seq = 0
        start = 0

        while start < len(all_tokens):
            end = min(start + self.CHUNK_SIZE, len(all_tokens))
            window_tokens = all_tokens[start:end]
            chunk_text = self.tokenizer.decode(window_tokens).strip()

            if chunk_text:
                # Collect unique page numbers covered by this window
                # (order-preserving deduplicate — e.g. [1, 2] not [1, 1, 2, 2])
                pages_seen: List[int] = []
                for p_list in page_at_token[start:end]:
                    for p in p_list:
                        if p not in pages_seen:
                            pages_seen.append(p)

                output.append(DocumentChunk(
                    metadata=ChunkMetadata(
                        chunk_id=f"{document_id}_chunk{seq}",
                        document_id=document_id,
                        seq_no=seq,
                        chunk_type="text",
                        page_id=pages_seen,      # [] for DOCX/TXT, [1] or [1,2] for PDF
                        token_count=len(window_tokens),
                        embedding_model=embedding_model,
                        embedding_version=embedding_version,
                    ),
                    chunk_text=chunk_text,
                ))
                seq += 1

            # Stop if the window reached the end of the token stream
            if end == len(all_tokens):
                break
            start += self.STEP

        # Atomic chunks (tables, images) appended unchanged at the end
        return output + atomic_chunks

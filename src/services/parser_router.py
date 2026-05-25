from typing import List, BinaryIO
from src.interfaces.parser import DocumentParser
from src.domain.entities import DocumentChunk
from src.infrastructure.parsers.pymupdf_parser import PyMuPDFParser
from src.infrastructure.parsers.docx_parser import DocxParser
from src.infrastructure.parsers.txt_parser import TxtParser
from src.infrastructure.parsers.document_ai_parser import DocumentAIParser

class ParserRouter:
    def __init__(self):
        self.parsers = {
            "pdf": PyMuPDFParser(),
            "docx": DocxParser(),
            "txt": TxtParser()
        }
        self.doc_ai_parser = DocumentAIParser()

    def extract(self, file_stream: BinaryIO, extension: str, document_id: str) -> List[DocumentChunk]:
        """
        Dynamically extracts and roots through standard text conversion or advanced OCR depending on native density evaluation.
        """
        ext = extension.lstrip('.').lower()
        
        if ext == 'txt' or ext == 'docx':
            if ext in self.parsers:
                return self.parsers[ext].extract_chunks(file_stream, document_id)
            raise ValueError(f"No parser available for extension: {ext}")
            
        if ext == 'pdf':
            # 1. Native pyMuPDF baseline test
            native_chunks = self.parsers["pdf"].extract_chunks(file_stream, document_id)
            
            total_chars = sum(len(chunk.chunk_text) for chunk in native_chunks)
            page_ids = {p for chunk in native_chunks for p in chunk.metadata.page_id}
            page_count = max(len(page_ids), 1)
            density = total_chars / page_count
            
            # 2. Hard Cost-Optimized Conditional routing
            if total_chars < 500 or density < 100:
                print(f"[{document_id}] PDF Text density deemed native-insufficient (Chars: {total_chars}, Density: {density:.2f}). Fallback OCR -> Document AI triggered.")
                file_stream.seek(0)
                return self.doc_ai_parser.extract_chunks(file_stream, document_id)
            else:
                return native_chunks
                
        raise ValueError(f"No parser available for extension: {ext}")

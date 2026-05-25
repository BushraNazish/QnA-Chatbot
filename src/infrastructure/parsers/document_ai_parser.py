import os
import json
import logging
from typing import List, BinaryIO
from google.cloud import documentai
from src.interfaces.parser import DocumentParser
from src.domain.entities import DocumentChunk, ChunkMetadata
from src.services.text_cleaner import TextCleaner

logger = logging.getLogger(__name__)

class DocumentAIParser(DocumentParser):
    def __init__(self):
        self.project_id = os.getenv("DOC_AI_PROJECT_ID", "")
        self.location = os.getenv("DOC_AI_LOCATION", "asia-south1")
        self.processor_id = os.getenv("DOC_AI_PROCESSOR_ID", "")
        
        # Route to exact regional endpoint
        opts = {"api_endpoint": f"{self.location}-documentai.googleapis.com"}
        self.client = documentai.DocumentProcessorServiceClient(client_options=opts)
        
    def _extract_text(self, layout, full_text):
        if not layout.text_anchor.text_segments:
            return ""
        result = ""
        for segment in layout.text_anchor.text_segments:
            start = int(segment.start_index)
            end = int(segment.end_index)
            result += full_text[start:end]
        return result.replace("\n", " ").strip()
        
    def _process_with_retry(self, request, retries=1):
        """
        Executes robust parsing natively resubmitting bytes exactly once if OCR connectivity models glitch randomly.
        """
        for attempt in range(retries + 1):
            try:
                logger.info("[DocumentAI] Calling OCR process_document API... (attempt %d/%d)", attempt + 1, retries + 1)
                result = self.client.process_document(request=request)
                logger.info("[DocumentAI] OCR process_document API success")
                return result.document
            except Exception as e:
                logger.warning("[DocumentAI] OCR process_document API failed (attempt %d/%d): %s", attempt + 1, retries + 1, e)
                if attempt == retries:
                    raise e

    def extract_chunks(self, file_stream: BinaryIO, document_id: str) -> List[DocumentChunk]:
        name = self.client.processor_path(self.project_id, self.location, self.processor_id)
        
        raw_document = documentai.RawDocument(
            content=file_stream.read(),
            mime_type="application/pdf"
        )
        
        request = documentai.ProcessRequest(
            name=name,
            raw_document=raw_document
        )
        
        # Execute exactly one retry if processing randomly faults
        document = self._process_with_retry(request, retries=1)
        
        chunks = []
        seq_no = 1
        
        for page in document.pages:
            # 1. OCR Intelligent Layout Cell Tables
            for table in page.tables:
                headers = []
                for header_row in table.header_rows:
                    for cell in header_row.cells:
                        headers.append(TextCleaner.clean(self._extract_text(cell.layout, document.text)))
                
                if not headers and table.body_rows:
                    headers = [f"Col_{i+1}" for i in range(len(table.body_rows[0].cells))]
                    
                markdown_lines = []
                markdown_lines.append("| " + " | ".join(headers) + " |")
                markdown_lines.append("|" + "|".join(["---"] * max(len(headers), 1)) + "|")
                
                json_data = []
                for row in table.body_rows:
                    row_data = []
                    row_dict = {}
                    for i, cell in enumerate(row.cells):
                        raw_cell = self._extract_text(cell.layout, document.text)
                        cell_text = TextCleaner.clean(raw_cell)
                        row_data.append(cell_text)
                        header_key = headers[i] if i < len(headers) else f"Column_{i+1}"
                        row_dict[header_key] = cell_text
                    
                    markdown_lines.append("| " + " | ".join(row_data) + " |")
                    json_data.append(row_dict)
                
                table_text = "\n".join(markdown_lines)
                metadata = ChunkMetadata(
                    chunk_id=f"{document_id}_page{page.page_number}_table{seq_no}",
                    document_id=document_id,
                    page_id=[page.page_number],
                    seq_no=seq_no,
                    chunk_type="table",
                    token_count=0
                )
                chunks.append(DocumentChunk(
                    metadata=metadata, 
                    chunk_text=table_text,
                    table_json=json.dumps(json_data)
                ))
                seq_no += 1
            
            # 2. Visual Elements (Images) Tracking
            img_index = 0
            if hasattr(page, 'visual_elements'):
                for visual_element in page.visual_elements:
                    metadata = ChunkMetadata(
                        chunk_id=f"{document_id}_page{page.page_number}_img{seq_no}",
                        document_id=document_id,
                        page_id=[page.page_number],
                        seq_no=seq_no,
                        image_index=img_index,
                        chunk_type="image",
                        token_count=0
                    )
                    chunks.append(DocumentChunk(
                        metadata=metadata, 
                        chunk_text="[Image Omitted: OCR engine detected visual geometric element natively skipped by extraction limits]"
                    ))
                    seq_no += 1
                    img_index += 1

            # 3. General bounding Blocks
            page_text = ""
            block_confidences = []
            
            if not page.blocks:
                continue
                
            for block in page.blocks:
                confidence = block.layout.confidence
                
                # Hard Reject Constraint
                if confidence < 0.5:
                    continue
                    
                block_confidences.append(confidence)
                raw_text = self._extract_text(block.layout, document.text)
                cleaned_text = TextCleaner.clean(raw_text)
                
                # Dictionary Dimension Reject
                if TextCleaner.is_valid_dimension(cleaned_text):
                    page_text += cleaned_text + "\n"
            
            page_text = page_text.strip()
            
            # Soft Quality Flag execution (Average bounds spanning page blocks)
            avg_conf = sum(block_confidences)/len(block_confidences) if block_confidences else 1.0
            
            if page_text:
                metadata = ChunkMetadata(
                    chunk_id=f"{document_id}_page{page.page_number}_ocr{seq_no}",
                    document_id=document_id,
                    page_id=[page.page_number],
                    seq_no=seq_no,
                    chunk_type="text",
                    token_count=0,
                    is_low_quality=(avg_conf < 0.8)
                )
                chunks.append(DocumentChunk(metadata=metadata, chunk_text=page_text))
                seq_no += 1
                
        return chunks

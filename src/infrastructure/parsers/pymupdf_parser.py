import fitz # PyMuPDF
import json
from typing import List, BinaryIO
from src.interfaces.parser import DocumentParser
from src.domain.entities import DocumentChunk, ChunkMetadata
from src.services.image_processor import ImageProcessor
from src.infrastructure.stubs.vision_stub import StubVisionProvider

class PyMuPDFParser(DocumentParser):
    def __init__(self, image_processor: ImageProcessor = None):
        if image_processor is None:
            self.image_processor = ImageProcessor(StubVisionProvider())
        else:
            self.image_processor = image_processor

    def extract_chunks(self, file_stream: BinaryIO, document_id: str) -> List[DocumentChunk]:
        file_bytes = file_stream.read()
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        chunks = []
        seq_no = 1
        
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            
            # 1. Native C-optimized Table Extraction
            tables = page.find_tables()
            for table in tables:
                table_data = table.extract()
                if not table_data or len(table_data) < 2:
                    continue
                
                headers = [str(x).replace("\n", " ").strip() if x else "" for x in table_data[0]]
                markdown_lines = []
                markdown_lines.append("| " + " | ".join(headers) + " |")
                markdown_lines.append("|" + "|".join(["---"] * max(len(headers), 1)) + "|")
                
                json_data = []
                for row in table_data[1:]:
                    row_data = [str(x).replace("\n", " ").strip() if x else "" for x in row]
                    markdown_lines.append("| " + " | ".join(row_data) + " |")
                    
                    row_dict = {}
                    for i, col_val in enumerate(row_data):
                        header_key = headers[i] if i < len(headers) else f"Column_{i+1}"
                        row_dict[header_key] = col_val
                    json_data.append(row_dict)
                
                table_text = "\n".join(markdown_lines)
                metadata = ChunkMetadata(
                    chunk_id=f"{document_id}_page{page_num+1}_table{seq_no}",
                    document_id=document_id,
                    page_id=[page_num + 1],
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
                
            # 2. Image Extraction and VLM Captioning
            image_list = page.get_images()
            for img_index, img in enumerate(image_list):
                xref = img[0]
                base_image = doc.extract_image(xref)
                if not base_image:
                    continue
                    
                image_bytes = base_image["image"]
                width = base_image.get("width", 0)
                height = base_image.get("height", 0)
                
                caption = self.image_processor.process_and_caption(image_bytes, width, height)
                
                if caption:
                    metadata = ChunkMetadata(
                        chunk_id=f"{document_id}_page{page_num+1}_img{seq_no}",
                        document_id=document_id,
                        page_id=[page_num + 1],
                        seq_no=seq_no,
                        image_index=img_index,
                        chunk_type="image",
                        token_count=0
                    )
                    chunks.append(DocumentChunk(
                        metadata=metadata, 
                        chunk_text=f"[Image Caption: {caption}]"
                    ))
                    seq_no += 1
                
            # 3. Standard Document Flow Text
            text = page.get_text("text").strip()
            
            if text:
                metadata = ChunkMetadata(
                    chunk_id=f"{document_id}_page{page_num+1}_{seq_no}",
                    document_id=document_id,
                    page_id=[page_num + 1],
                    seq_no=seq_no,
                    chunk_type="text",
                    token_count=0
                )
                chunks.append(DocumentChunk(metadata=metadata, chunk_text=text))
                seq_no += 1
                
        return chunks

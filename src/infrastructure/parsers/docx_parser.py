import docx
import json
from typing import List, BinaryIO
import io
from src.interfaces.parser import DocumentParser
from src.domain.entities import DocumentChunk, ChunkMetadata
from src.services.image_processor import ImageProcessor
from src.infrastructure.stubs.vision_stub import StubVisionProvider

class DocxParser(DocumentParser):
    def __init__(self, image_processor: ImageProcessor = None):
        if image_processor is None:
            self.image_processor = ImageProcessor(StubVisionProvider())
        else:
            self.image_processor = image_processor

    def extract_chunks(self, file_stream: BinaryIO, document_id: str) -> List[DocumentChunk]:
        doc = docx.Document(io.BytesIO(file_stream.read()))
        chunks = []
        seq_no = 1
        
        # Merge all paragraph text into one block.
        # DOCX has no reliable page number info — page_id stays [].
        # The TokenChunker will split this block into 1024-token windows.
        full_text = "\n\n".join(
            para.text.strip()
            for para in doc.paragraphs
            if para.text.strip()
        )
        if full_text:
            metadata = ChunkMetadata(
                chunk_id=f"{document_id}_text",
                document_id=document_id,
                seq_no=seq_no,
                page_id=[],
                chunk_type="text",
                token_count=0
            )
            chunks.append(DocumentChunk(metadata=metadata, chunk_text=full_text))
            seq_no += 1
                
        # Handle tables
        for table in doc.tables:
            if not table.rows:
                continue
                
            headers = [cell.text.replace("\n", " ").strip() for cell in table.rows[0].cells]
            
            markdown_lines = []
            markdown_lines.append("| " + " | ".join(headers) + " |")
            markdown_lines.append("|" + "|".join(["---"] * len(headers)) + "|")
            
            json_data = []
            for row in table.rows[1:]:
                row_data = [cell.text.replace("\n", " ").strip() for cell in row.cells]
                markdown_lines.append("| " + " | ".join(row_data) + " |")
                
                row_dict = {}
                for i, col_val in enumerate(row_data):
                    header_key = headers[i] if i < len(headers) else f"Column_{i+1}"
                    row_dict[header_key] = col_val
                json_data.append(row_dict)
            
            table_text = "\n".join(markdown_lines)
            if table_text.strip():
                metadata = ChunkMetadata(
                    chunk_id=f"{document_id}_table{seq_no}",
                    document_id=document_id,
                    seq_no=seq_no,
                    page_id=[],
                    chunk_type="table",
                    token_count=0
                )
                chunks.append(DocumentChunk(
                    metadata=metadata, 
                    chunk_text=table_text,
                    table_json=json.dumps(json_data)
                ))
                seq_no += 1

        # Handle Images (InlineShapes - typically wdInlineShapePicture type 3)
        img_index = 0
        for inline_shape in doc.inline_shapes:
            if inline_shape.type == 3: 
                img_index += 1
                try: 
                    width_px = int(inline_shape.width / 9525) if inline_shape.width else 0
                    height_px = int(inline_shape.height / 9525) if inline_shape.height else 0
                    
                    blob = inline_shape._inline.graphic.graphicData.pic.blipFill.blip.embed
                    image_part = doc.part.related_parts[blob]
                    image_bytes = image_part.blob
                    
                    caption = self.image_processor.process_and_caption(image_bytes, width_px, height_px)
                    
                    if caption:
                        metadata = ChunkMetadata(
                            chunk_id=f"{document_id}_img{seq_no}",
                            document_id=document_id,
                            seq_no=seq_no,
                            page_id=[],
                            image_index=img_index,
                            chunk_type="image",
                            token_count=0
                        )
                        chunks.append(DocumentChunk(
                            metadata=metadata, 
                            chunk_text=f"[Image Caption: {caption}]"
                        ))
                        seq_no += 1
                except Exception:
                    pass

        return chunks

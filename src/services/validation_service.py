import magic
import hashlib
import fitz  # PyMuPDF
import docx
import io
import zipfile
from typing import BinaryIO
from src.domain.entities import ValidationResult

class FileValidationService:
    ALLOWED_EXTENSIONS = {'.pdf', '.docx', '.txt'}
    ALLOWED_MIMES = {
        'application/pdf',
        'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
        'text/plain'
    }
    MAX_FILE_SIZE_MB = 20
    MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
    SOFT_WARNING_BYTES = 10 * 1024 * 1024

    def validate_file(self, file_name: str, file_stream: BinaryIO) -> ValidationResult:
        warnings = []
        
        # 1. Extension Check
        ext = self._get_extension(file_name)
        if ext not in self.ALLOWED_EXTENSIONS:
            return ValidationResult(is_valid=False, error_message=f"Disallowed extension: {ext}")

        # 2. File Size & Warnings
        file_stream.seek(0, 2)
        file_size = file_stream.tell()
        file_stream.seek(0)
        
        if file_size > self.MAX_FILE_SIZE_BYTES:
            return ValidationResult(is_valid=False, error_message=f"File exceeds {self.MAX_FILE_SIZE_MB}MB limit.")
        if file_size > self.SOFT_WARNING_BYTES:
            warnings.append("File exceeds 10 MB. Processing might take longer.")

        # 3. MIME type check
        magic_bytes = file_stream.read(2048)
        mime_type = magic.from_buffer(magic_bytes, mime=True)
        file_stream.seek(0)
        
        # .docx files are ZIP archives internally — python-magic correctly reports
        # them as application/zip. Accept application/zip only when the extension
        # is .docx (already validated in step 1), preventing actual ZIP uploads.
        effective_mime = mime_type
        if mime_type == "application/zip" and ext == ".docx":
            effective_mime = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

        if effective_mime not in self.ALLOWED_MIMES:
            return ValidationResult(is_valid=False, error_message=f"Invalid MIME type: {mime_type}")

        # 4. SHA-256 Hashing
        sha256_hash = hashlib.sha256(file_stream.read()).hexdigest()
        file_stream.seek(0)

        # 5. Corruption and Readability Checks
        try:
            if ext == '.pdf':
                doc = fitz.open(stream=file_stream.read(), filetype="pdf")
                # Chunk estimate warning
                if doc.page_count * 500 > 500:
                    warnings.append(f"Estimated chunks ({doc.page_count * 500}) is high. Large PDF detected.")
            elif ext == '.docx':
                try:
                    _ = docx.Document(io.BytesIO(file_stream.read()))
                except zipfile.BadZipFile:
                    return ValidationResult(is_valid=False, error_message="DOCX file is heavily corrupted or unreadable.")
            elif ext == '.txt':
                try:
                    file_stream.read().decode('utf-8')
                except UnicodeDecodeError:
                    return ValidationResult(is_valid=False, error_message="TXT file must be valid UTF-8 text.")
        except fitz.FileDataError:
            return ValidationResult(is_valid=False, error_message="PDF file is corrupted or password-protected.")
        except Exception as e:
            return ValidationResult(is_valid=False, error_message=f"Error reading file structure: {str(e)}")
        finally:
            file_stream.seek(0) # Always reset stream

        # 6. Antivirus Scan
        if not self._perform_av_scan(file_stream):
            return ValidationResult(is_valid=False, error_message="File triggered an AV alert limit.")
        file_stream.seek(0)

        return ValidationResult(is_valid=True, warnings=warnings, file_hash=sha256_hash)
        
    def _get_extension(self, file_name: str) -> str:
        idx = file_name.rfind('.')
        if idx == -1:
            return ""
        return file_name[idx:].lower()
        
    def _perform_av_scan(self, file_stream: BinaryIO) -> bool:
        """Deferred to V2 architecture."""
        return True

from abc import ABC, abstractmethod
from typing import BinaryIO

class StorageProvider(ABC):
    @abstractmethod
    def upload_file(self, file_name: str, file_stream: BinaryIO) -> str:
        """Uploads a file to remote storage and returns a reference/URI."""
        pass

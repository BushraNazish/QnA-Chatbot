from abc import ABC, abstractmethod

class VisionProvider(ABC):
    @abstractmethod
    def generate_caption(self, image_bytes: bytes, width: int, height: int) -> str:
        """
        Receives raw image bytes and executes a remote Vision Language Model
        call to extract a highly detailed paragraph describing the image's layout,
        charts, or physical elements.
        """
        pass

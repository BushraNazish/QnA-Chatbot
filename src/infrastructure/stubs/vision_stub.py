from src.interfaces.vision import VisionProvider

class StubVisionProvider(VisionProvider):
    def generate_caption(self, image_bytes: bytes, width: int, height: int) -> str:
        """
        Safely stubs the actual LLM API invocation to prevent cost accumulation
        while actively executing the ingestion and chunking mechanics natively in Step 3.
        """
        return f"This is a mocked but robustly sized caption generating dense visual information for an image specifically tracked at {width}x{height} pixels demonstrating VLM parity."

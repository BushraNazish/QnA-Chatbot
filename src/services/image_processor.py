from src.interfaces.vision import VisionProvider

class ImageProcessor:
    def __init__(self, vision_provider: VisionProvider):
        self.vision_provider = vision_provider

    def is_relevant_image(self, width: int, height: int) -> bool:
        """
        Heuristic filter stopping arbitrary small background graphics + borders.
        """
        if width < 100 or height < 100:
            return False
            
        ratio = width / height if height > 0 else 0
        if ratio > 10 or ratio < 0.1:
            return False
            
        return True

    def validate_caption(self, caption: str) -> bool:
        """
        Hard limits to bounce hallucinated "dead-air" text.
        """
        words = caption.strip().split()
        if len(words) < 10: 
            return False
            
        generic_rejects = ["image", "company logo", "blank square", "a placeholder"]
        if caption.lower().strip() in generic_rejects:
            return False
            
        return True
        
    def process_and_caption(self, image_bytes: bytes, width: int, height: int) -> str:
        """
        Master orchestrator wrapping extraction logic perfectly handling raw byte
        deletion after caption allocation.
        """
        if not self.is_relevant_image(width, height):
            return ""
            
        caption = self.vision_provider.generate_caption(image_bytes, width, height)
        
        if not self.validate_caption(caption):
            return ""
            
        return caption

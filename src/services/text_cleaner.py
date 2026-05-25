import re

class TextCleaner:
    @staticmethod
    def strip_non_printables(text: str) -> str:
        """
        Removes weird OCR glitches/control characters keeping standard ASCII, Latin, newlines and tabs explicitly.
        """
        return re.sub(r'[^\x20-\x7E\xA0-\xFF\n\t]+', '', text)
        
    @staticmethod
    def normalize_whitespace(text: str) -> str:
        """
        Converts scattered multiple spaces globally returned by block formatting into consistent spacing.
        """
        return re.sub(r'[ \t]+', ' ', text).strip()
        
    @staticmethod
    def is_valid_dimension(text: str) -> bool:
        """
        Hard constraint throwing out strings comprising less than 3 complete words.
        """
        return len(text.strip().split()) >= 3

    @classmethod
    def clean(cls, text: str) -> str:
        text = cls.strip_non_printables(text)
        text = cls.normalize_whitespace(text)
        return text

"""PDF loader wrapper around the established page-preserving extractor."""
from core.pdf_processor import extract_pages

def load_pdf(content: bytes, filename: str) -> list[dict]:
    return extract_pages(content, filename)

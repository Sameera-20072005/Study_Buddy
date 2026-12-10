"""PDF validation and page-preserving extraction."""
from io import BytesIO
from pypdf import PdfReader
from pypdf.errors import PdfReadError

def extract_pages(content: bytes, filename: str) -> list[dict]:
    try:
        reader = PdfReader(BytesIO(content), strict=False)
        if reader.is_encrypted:
            try:
                if reader.decrypt("") == 0:
                    raise ValueError("This PDF is encrypted. Upload an unlocked PDF.")
            except Exception as exc:
                raise ValueError("This PDF is encrypted. Upload an unlocked PDF.") from exc
        pages = []
        for number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append({"text": text, "page": number, "source": filename})
        if not pages:
            raise ValueError("No selectable text was found. This may be a scanned PDF; OCR is required before it can be used.")
        return pages
    except ValueError:
        raise
    except (PdfReadError, Exception) as exc:
        raise ValueError("Could not read this PDF. It may be corrupted or unsupported.") from exc

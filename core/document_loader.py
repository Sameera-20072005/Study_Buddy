"""Validated dispatcher for the supported learning-document formats."""
from pathlib import Path
from core.csv_loader import load_csv
from core.docx_loader import load_docx
from core.pdf_loader import load_pdf
from core.txt_loader import load_txt

SUPPORTED_TYPES = {".pdf": "pdf", ".txt": "txt", ".docx": "docx", ".csv": "csv"}

def load_document(filename: str, content: bytes, document_id: str) -> list[dict]:
    suffix = Path(filename.replace("\\", "/")).suffix.lower()
    if suffix not in SUPPORTED_TYPES:
        raise ValueError(f"Unsupported document type '{suffix or '(no extension)'}'. Upload PDF, TXT, DOCX, or CSV files.")
    if not isinstance(content, bytes) or not content:
        raise ValueError("The uploaded document is empty or invalid.")
    file_type = SUPPORTED_TYPES[suffix]
    if file_type == "pdf":
        if not content.startswith(b"%PDF-"):
            raise ValueError("The uploaded file does not have a valid PDF signature.")
        sections = load_pdf(content, filename)
    elif file_type == "txt":
        sections = load_txt(content, filename)
    elif file_type == "docx":
        if not content.startswith(b"PK"):
            raise ValueError("The uploaded file does not appear to be a valid DOCX document.")
        sections = load_docx(content, filename)
    else:
        sections = load_csv(content, filename)
    normalized = []
    for section in sections:
        location = section.get("source_location") or (f"Page {section['page']}" if section.get("page") is not None else "Document text")
        normalized.append({**section, "source_location": location, "document_id": document_id, "document_type": file_type, "metadata": {"filename": filename, "document_id": document_id, "document_type": file_type, "source_location": location}})
    return normalized

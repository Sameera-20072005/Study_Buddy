"""Local, atomic persistence for one active document's chunks and vectors."""
import hashlib
import json
from pathlib import Path
import numpy as np
from config.settings import settings
from core.chunking import create_chunks
from core.pdf_processor import extract_pages
from rag.embeddings import embed_texts
from utils.validation import validate_pdf

def _paths():
    return settings.processed_dir / "active_document.json", settings.embeddings_dir / "active_vectors.npy"

def ingest_pdf(filename: str, content: bytes) -> dict:
    validate_pdf(filename, content)
    digest = hashlib.sha256(content).hexdigest()
    meta_path, vector_path = _paths()
    if meta_path.exists() and vector_path.exists():
        saved = json.loads(meta_path.read_text(encoding="utf-8"))
        if saved.get("sha256") == digest:
            saved["filename"] = filename
            for chunk in saved["chunks"]:
                chunk["source"] = filename
            meta_path.write_text(json.dumps({k: v for k, v in saved.items() if k != "vectors"}, ensure_ascii=False), encoding="utf-8")
            saved["vectors"] = np.load(vector_path)
            return saved
    pages = extract_pages(content, filename)
    chunks = create_chunks(pages)
    vectors = embed_texts([c["text"] for c in chunks])
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    settings.embeddings_dir.mkdir(parents=True, exist_ok=True)
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    temp_upload = settings.uploads_dir / "active_document.tmp"
    temp_upload.write_bytes(content)
    temp_upload.replace(settings.uploads_dir / "active_document.pdf")
    temp_meta, temp_vectors = meta_path.with_suffix(".tmp"), vector_path.with_suffix(".tmp")
    temp_meta.write_text(json.dumps({"filename": filename, "sha256": digest, "pages": len(pages), "chunks": chunks}, ensure_ascii=False), encoding="utf-8")
    with temp_vectors.open("wb") as stream:
        np.save(stream, vectors)
    temp_meta.replace(meta_path)
    temp_vectors.replace(vector_path)
    return {"filename": filename, "sha256": digest, "pages": len(pages), "chunks": chunks, "vectors": vectors}

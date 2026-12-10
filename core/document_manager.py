"""Local multi-document upload, replacement, listing and deletion manager."""
import hashlib
import json
from pathlib import Path
import re
from uuid import uuid4
from config.settings import settings
from core.document_loader import load_document

class DocumentManager:
    """Manage source files and extracted text without coupling to a vector store."""
    def __init__(self, uploads_dir: Path | None = None):
        self.uploads_dir = Path(uploads_dir or settings.uploads_dir)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.uploads_dir / "documents.json"
        self._documents = self._read_manifest()
        self._sections: dict[str, list[dict]] = {}

    def _read_manifest(self) -> dict[str, dict]:
        if not self.manifest_path.exists():
            return {}
        try:
            records = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if not isinstance(records, dict):
                raise ValueError("manifest root must be an object")
            return records
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            raise RuntimeError(f"Could not read the local document catalog: {exc}") from exc

    def _save_manifest(self) -> None:
        temporary = self.manifest_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self._documents, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(self.manifest_path)

    @staticmethod
    def _safe_filename(filename: str) -> str:
        # Normalize both Windows and POSIX separators before using user-provided names.
        name = Path(filename.replace("\\", "/")).name
        return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._") or "document"

    def add_or_replace(self, filename: str, content: bytes) -> dict:
        """Add a file, ignore identical re-uploads, or replace same-name content."""
        safe_name = self._safe_filename(filename)
        if not safe_name:
            raise ValueError("A valid file name is required.")
        digest = hashlib.sha256(content).hexdigest() if isinstance(content, bytes) else ""
        existing = next((r for r in self._documents.values() if r["filename"].casefold() == safe_name.casefold()), None)
        if existing and existing["sha256"] == digest:
            return self.get_document(existing["document_id"])
        duplicate = next((r for r in self._documents.values() if r["sha256"] == digest), None)
        if duplicate and existing is None:
            return self.get_document(duplicate["document_id"])
        document_id = existing["document_id"] if existing else uuid4().hex
        sections = load_document(safe_name, content, document_id)
        storage_name = f"{document_id}_{safe_name}"
        target = self.uploads_dir / storage_name
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_bytes(content)
        temporary.replace(target)
        record = {"document_id": document_id, "filename": safe_name, "document_type": sections[0]["document_type"], "sha256": digest, "storage_name": storage_name, "section_count": len(sections)}
        old_storage = existing.get("storage_name") if existing else None
        self._documents[document_id] = record
        self._sections[document_id] = sections
        self._save_manifest()
        if old_storage and old_storage != storage_name:
            (self.uploads_dir / old_storage).unlink(missing_ok=True)
        return {**record, "sections": sections}

    def add_many(self, files) -> list[dict]:
        """Process each uploaded (filename, bytes) pair and retain per-file errors."""
        results = []
        for filename, content in files:
            try:
                record = self.add_or_replace(filename, content)
                results.append({key: value for key, value in record.items() if key != "sections"} | {"success": True})
            except (ValueError, RuntimeError, OSError) as exc:
                results.append({"filename": self._safe_filename(filename), "success": False, "error": str(exc)})
        return results

    def get_document(self, document_id: str) -> dict:
        if document_id not in self._documents:
            raise KeyError(f"No uploaded document with id '{document_id}'.")
        record = self._documents[document_id]
        if document_id not in self._sections:
            source_path = self.uploads_dir / record["storage_name"]
            try:
                content = source_path.read_bytes()
            except OSError as exc:
                raise RuntimeError(f"The stored file for {record['filename']} is missing or unreadable.") from exc
            if hashlib.sha256(content).hexdigest() != record["sha256"]:
                raise RuntimeError(f"The stored file for {record['filename']} failed its integrity check.")
            self._sections[document_id] = load_document(record["filename"], content, document_id)
        return {**record, "sections": self._sections[document_id]}

    def list_documents(self) -> list[dict]:
        return [dict(record) for record in self._documents.values()]

    def delete(self, document_id: str) -> bool:
        record = self._documents.pop(document_id, None)
        if record is None:
            return False
        self._sections.pop(document_id, None)
        (self.uploads_dir / record["storage_name"]).unlink(missing_ok=True)
        self._save_manifest()
        return True

from io import BytesIO
from pathlib import Path

import pytest
from docx import Document

from core.document_loader import load_document
from core.document_manager import DocumentManager

def test_txt_utf8_and_cp1252_loading():
    utf8 = load_document("lesson.txt", "Café notes".encode(), "doc-1")
    legacy = load_document("legacy.txt", b"Price: \x8010", "doc-2")
    assert utf8[0]["text"] == "Café notes"
    assert legacy[0]["text"] == "Price: €10"
    assert utf8[0]["document_id"] == "doc-1"
    assert utf8[0]["source_location"] == "Entire text file"

def test_docx_paragraph_and_table_extraction():
    document = Document()
    document.add_paragraph("Important paragraph")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Term"
    table.cell(0, 1).text = "Meaning"
    stream = BytesIO()
    document.save(stream)
    rows = load_document("notes.docx", stream.getvalue(), "doc-3")
    assert "Important paragraph" in rows[0]["text"]
    assert rows[0]["source_location"] == "Paragraph 1"
    assert rows[1]["text"] == "Term | Meaning"
    assert rows[1]["source_location"] == "Table 1, row 1"

def test_csv_preserves_headers_and_row_numbers():
    rows = load_document("data.csv", b"Topic,Description\nRAG,Retrieval augmented generation\n", "doc-4")
    assert rows[0]["text"] == "Row Topic: RAG; Description: Retrieval augmented generation"
    assert rows[0]["source_location"] == "Row 2"

def test_pdf_dispatch_adds_format_and_page_location(monkeypatch):
    monkeypatch.setattr("core.document_loader.load_pdf", lambda content, filename: [{"text": "page text", "page": 3, "source": filename}])
    rows = load_document("lesson.pdf", b"%PDF-fake", "doc-pdf")
    assert rows[0]["document_type"] == "pdf"
    assert rows[0]["source_location"] == "Page 3"
    assert rows[0]["metadata"]["document_id"] == "doc-pdf"

def test_unsupported_and_empty_files_rejected():
    with pytest.raises(ValueError, match="Unsupported"):
        load_document("notes.md", b"body", "doc-5")
    with pytest.raises(ValueError, match="empty"):
        load_document("notes.txt", b"  ", "doc-6")

def test_document_manager_add_duplicate_replace_delete_and_reload(tmp_path: Path):
    manager = DocumentManager(tmp_path)
    first = manager.add_or_replace("lesson.txt", b"first version")
    duplicate = manager.add_or_replace("lesson.txt", b"first version")
    assert duplicate["document_id"] == first["document_id"]
    renamed_duplicate = manager.add_or_replace("renamed-copy.txt", b"first version")
    assert renamed_duplicate["document_id"] == first["document_id"]
    assert len(manager.list_documents()) == 1

    replaced = manager.add_or_replace("lesson.txt", b"updated version")
    assert replaced["document_id"] == first["document_id"]
    assert replaced["sections"][0]["text"] == "updated version"

    reloaded = DocumentManager(tmp_path)
    assert reloaded.get_document(first["document_id"])["sections"][0]["text"] == "updated version"
    assert reloaded.delete(first["document_id"])
    assert not reloaded.list_documents()
    assert not reloaded.delete(first["document_id"])

def test_document_manager_keeps_prior_version_if_replacement_is_invalid(tmp_path: Path):
    manager = DocumentManager(tmp_path)
    original = manager.add_or_replace("lesson.txt", b"still here")
    with pytest.raises(ValueError, match="Unsupported"):
        manager.add_or_replace("lesson.exe", b"bad")
    assert manager.get_document(original["document_id"])["sections"][0]["text"] == "still here"

def test_add_many_reports_bad_file_without_dropping_valid_file(tmp_path: Path):
    manager = DocumentManager(tmp_path)
    results = manager.add_many([("good.txt", b"usable notes"), ("bad.bin", b"unsupported")])
    assert results[0]["success"] is True
    assert results[1]["success"] is False and "Unsupported" in results[1]["error"]
    assert len(manager.list_documents()) == 1

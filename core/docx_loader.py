"""DOCX loader preserving paragraph and table-row source locations."""
from io import BytesIO
from docx import Document

def load_docx(content: bytes, filename: str) -> list[dict]:
    if not content:
        raise ValueError("The DOCX document is empty.")
    try:
        document = Document(BytesIO(content))
    except Exception as exc:
        raise ValueError("Could not read the DOCX file. Confirm it is a valid, unencrypted .docx document.") from exc
    sections = []
    for index, paragraph in enumerate(document.paragraphs, start=1):
        text = paragraph.text.strip()
        if text:
            sections.append({"text": text, "page": None, "source_location": f"Paragraph {index}", "source": filename})
    for table_index, table in enumerate(document.tables, start=1):
        for row_index, row in enumerate(table.rows, start=1):
            values = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            if any(values):
                sections.append({"text": " | ".join(values), "page": None, "source_location": f"Table {table_index}, row {row_index}", "source": filename})
    if not sections:
        raise ValueError("The DOCX document contains no readable text.")
    return sections

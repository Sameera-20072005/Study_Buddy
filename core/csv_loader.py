"""CSV loader turning each record into labeled text with row references."""
from io import BytesIO
import pandas as pd

def load_csv(content: bytes, filename: str) -> list[dict]:
    if not content or not content.strip():
        raise ValueError("The CSV document is empty.")
    frame = None
    last_error = None
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            frame = pd.read_csv(BytesIO(content), encoding=encoding, dtype=str, keep_default_na=False)
            break
        except UnicodeDecodeError as exc:
            last_error = exc
        except pd.errors.EmptyDataError as exc:
            raise ValueError("The CSV document is empty or has no header row.") from exc
        except pd.errors.ParserError as exc:
            raise ValueError(f"Could not parse the CSV document: {exc}") from exc
    if frame is None:
        raise ValueError("The CSV encoding could not be read. Save it as UTF-8 and upload it again.") from last_error
    if frame.empty or len(frame.columns) == 0:
        raise ValueError("The CSV document contains headers but no data rows.")
    sections = []
    for row_number, row in enumerate(frame.itertuples(index=False, name=None), start=2):
        fields = [f"{column}: {str(value).strip()}" for column, value in zip(frame.columns, row) if str(value).strip()]
        if fields:
            sections.append({"text": "Row " + "; ".join(fields), "page": None, "source_location": f"Row {row_number}", "source": filename})
    if not sections:
        raise ValueError("The CSV document contains no non-empty data rows.")
    return sections

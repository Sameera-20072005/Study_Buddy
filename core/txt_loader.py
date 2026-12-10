"""Plain-text loader with UTF-8 and Windows-friendly fallback decoding."""

def load_txt(content: bytes, filename: str) -> list[dict]:
    if not content or not content.strip():
        raise ValueError("The TXT document is empty.")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = content.decode("cp1252")
        except UnicodeDecodeError as exc:
            raise ValueError("The TXT file encoding could not be read. Save it as UTF-8 and upload it again.") from exc
    text = text.strip()
    if not text:
        raise ValueError("The TXT document is empty.")
    return [{"text": text, "page": None, "source_location": "Entire text file", "source": filename}]

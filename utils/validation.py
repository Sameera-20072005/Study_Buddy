from pathlib import Path

def validate_pdf(filename: str, content: bytes) -> None:
    if Path(filename).suffix.lower() != ".pdf" or not content.startswith(b"%PDF-"):
        raise ValueError("Upload a valid PDF file.")
    if not content:
        raise ValueError("The uploaded file is empty.")

def validate_question(question: str) -> str:
    question = question.strip()
    if not question:
        raise ValueError("Enter a question first.")
    if len(question) > 2000:
        raise ValueError("Keep the prompt under 2,000 characters.")
    return question

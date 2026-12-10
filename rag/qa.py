"""Grounded question answering with explicit abstention and source references."""
from llm.providers import generate

def answer_question(question: str, matches: list[dict]) -> str:
    if not matches:
        return "I couldn't find that information in the uploaded document. Try asking about a topic covered in the PDF."
    context = "\n\n".join(f"[Page {m['page']}] {m['text']}" for m in matches)
    system = "Answer only from the supplied PDF excerpts. If they do not contain the answer, say it cannot be found in the uploaded document. Never guess. Cite supporting pages as (p. N)."
    return generate(f"PDF excerpts:\n{context}\n\nQuestion: {question}", system)

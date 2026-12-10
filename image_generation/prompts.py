"""Ground image prompt enhancement in retrieved document excerpts."""
from llm.providers import generate

def enhance_prompt(original: str, matches: list[dict]) -> str:
    context = "\n\n".join(f"[Page {m['page']}] {m['text']}" for m in matches)
    system = "Write one detailed visual prompt for an image model. Preserve factual concepts from the supplied PDF excerpts and do not add claims or named details unsupported by them. The user's visual intent can add style and composition. Return only the prompt."
    return generate(f"User's image idea: {original}\n\nRelevant PDF excerpts:\n{context or '(No matching PDF passages were found; do not claim PDF facts.)'}", system)

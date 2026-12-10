"""Small provider adapter with actionable setup errors."""
from config.settings import settings

def generate(prompt: str, system: str | None = None) -> str:
    if settings.llm_provider == "ollama":
        try:
            from ollama import Client
            response = Client(host=settings.ollama_base_url).chat(model=settings.ollama_model, messages=([{"role":"system", "content":system}] if system else []) + [{"role":"user", "content":prompt}])
            return response.message.content.strip()
        except Exception as exc:
            raise RuntimeError(f"Ollama is unavailable or model '{settings.ollama_model}' is missing. Start Ollama and run `ollama pull {settings.ollama_model}`. Details: {exc}") from exc
    if settings.llm_provider == "gemini":
        import os
        if not os.getenv("GEMINI_API_KEY"):
            raise RuntimeError("Set GEMINI_API_KEY in your environment to use Gemini.")
        try:
            from google import genai
            client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
            return client.models.generate_content(model=settings.gemini_model, contents=f"{system or ''}\n\n{prompt}").text.strip()
        except Exception as exc:
            raise RuntimeError(f"Gemini request failed: {exc}") from exc
    raise ValueError("LLM_PROVIDER must be 'ollama' or 'gemini'.")

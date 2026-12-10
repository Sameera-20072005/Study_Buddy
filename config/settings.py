"""Central, environment-driven Study Buddy settings."""
from dataclasses import dataclass
import os
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env")

@dataclass(frozen=True)
class Settings:
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "200"))
    top_k: int = int(os.getenv("TOP_K", "4"))
    min_similarity: float = float(os.getenv("MIN_SIMILARITY", "0.25"))
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    llm_provider: str = os.getenv("LLM_PROVIDER", "ollama").lower()
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    image_model: str = os.getenv("IMAGE_MODEL", "runwayml/stable-diffusion-v1-5")
    image_local_files_only: bool = os.getenv("IMAGE_LOCAL_FILES_ONLY", "true").lower() in {"1", "true", "yes", "on"}
    image_width: int = int(os.getenv("IMAGE_WIDTH", "512"))
    image_height: int = int(os.getenv("IMAGE_HEIGHT", "512"))
    image_steps: int = int(os.getenv("IMAGE_STEPS", "25"))
    guidance_scale: float = float(os.getenv("IMAGE_GUIDANCE_SCALE", "7.5"))
    cpu_threads: int = int(os.getenv("CPU_THREADS", "0"))
    uploads_dir: Path = ROOT_DIR / "data" / "uploads"
    processed_dir: Path = ROOT_DIR / "data" / "processed"
    embeddings_dir: Path = ROOT_DIR / "data" / "embeddings"
    metadata_dir: Path = ROOT_DIR / "data" / "metadata"
    generated_dir: Path = ROOT_DIR / "outputs" / "generated_images"
    reports_dir: Path = ROOT_DIR / "outputs" / "reports"

settings = Settings()

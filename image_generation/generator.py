"""Lazy-loaded Diffusers pipeline, reused between image requests."""
from functools import lru_cache
from pathlib import Path
from config.settings import settings

@lru_cache(maxsize=1)
def _pipeline():
    try:
        import torch
        from diffusers import StableDiffusionPipeline
    except ImportError as exc:
        raise RuntimeError("Image generation dependencies are missing. Install PyTorch and the project requirements first.") from exc
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    if device == "cpu" and settings.cpu_threads > 0:
        torch.set_num_threads(max(1, settings.cpu_threads))
    try:
        pipe = StableDiffusionPipeline.from_pretrained(
            settings.image_model,
            dtype=dtype,
            local_files_only=settings.image_local_files_only,
            safety_checker=None,
            requires_safety_checker=False,
        )
    except Exception as exc:
        if exc.__class__.__name__ in {"OutOfMemoryError", "MemoryError"}:
            raise RuntimeError("The image model does not fit in available memory. Close other applications or use a smaller/quantized image model.") from exc
        if settings.image_local_files_only:
            raise RuntimeError(
                f"The Stable Diffusion model '{settings.image_model}' was not found in the local Hugging Face cache. "
                "This app is set to work offline. To download the model once while internet is available, set "
                "IMAGE_LOCAL_FILES_ONLY=false in .env, generate an image, then set it back to true."
            ) from exc
        raise RuntimeError(f"Could not load '{settings.image_model}' from Hugging Face. Check internet access and the model ID. Details: {exc}") from exc
    pipe = pipe.to(device)
    if device == "cpu":
        pipe.vae.enable_slicing()
    return pipe

def generate_image(prompt: str, output_dir: Path | None = None):
    output_dir = output_dir or settings.generated_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        result = _pipeline()(prompt, width=settings.image_width, height=settings.image_height, num_inference_steps=settings.image_steps, guidance_scale=settings.guidance_scale).images[0]
        path = output_dir / f"study_buddy_{__import__('uuid').uuid4().hex[:12]}.png"
        result.save(path)
        return result, path
    except Exception as exc:
        if exc.__class__.__name__ in {"OutOfMemoryError", "MemoryError"}:
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
            raise RuntimeError("The image model ran out of memory. Reduce image dimensions and inference steps, close other applications, or use a machine with more memory.") from exc
        if isinstance(exc, RuntimeError):
            raise
        raise RuntimeError(f"Image generation failed: {exc}") from exc

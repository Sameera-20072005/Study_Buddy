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
    pipe = StableDiffusionPipeline.from_pretrained(settings.image_model, torch_dtype=dtype, safety_checker=None, requires_safety_checker=False)
    pipe = pipe.to(device)
    if device == "cpu":
        pipe.enable_attention_slicing()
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
        if exc.__class__.__name__ == "OutOfMemoryError":
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
            raise RuntimeError("The image model ran out of GPU memory. Reduce image dimensions or inference settings, or run on a machine with more memory.") from exc
        raise RuntimeError(f"Image generation failed: {exc}") from exc

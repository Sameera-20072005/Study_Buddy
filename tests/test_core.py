import numpy as np
import pytest
from core.pdf_processor import extract_pages
from core.chunking import create_chunks
from rag.retrieval import retrieve
from rag.qa import answer_question
from utils.validation import validate_pdf
from image_generation import prompts
from image_generation import generator

def test_extract_pages_and_page_tracking():
    from pypdf import PdfWriter
    from io import BytesIO
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    # A generated blank PDF exercises the empty/scanned detection path.
    stream = BytesIO(); writer.write(stream)
    with pytest.raises(ValueError, match="scanned PDF"):
        extract_pages(stream.getvalue(), "blank.pdf")

def test_page_by_page_extraction_preserves_page_numbers(monkeypatch):
    class Page:
        def __init__(self, text): self.text = text
        def extract_text(self): return self.text
    class Reader:
        is_encrypted = False
        pages = [Page("first"), Page("  "), Page("third")]
        def __init__(self, *args, **kwargs): pass
    monkeypatch.setattr("core.pdf_processor.PdfReader", Reader)
    result = extract_pages(b"pdf", "lesson.pdf")
    assert result == [{"text": "first", "page": 1, "source": "lesson.pdf"}, {"text": "third", "page": 3, "source": "lesson.pdf"}]

def test_invalid_pdf():
    with pytest.raises(ValueError):
        validate_pdf("notes.txt", b"not a PDF")

def test_chunks_keep_page_metadata():
    chunks = create_chunks([{"text": "study text " * 200, "page": 3, "source": "book.pdf"}])
    assert chunks and all(c["page"] == 3 and c["source"] == "book.pdf" for c in chunks)

def test_chunks_keep_multi_format_document_metadata():
    chunks = create_chunks([{"text": "CSV row content " * 100, "page": None, "source": "data.csv", "document_id": "doc-9", "document_type": "csv", "source_location": "Row 4"}])
    assert chunks and all(c["document_id"] == "doc-9" and c["source_location"] == "Row 4" for c in chunks)

def test_similarity_top_k_and_threshold():
    chunks = [{"text": "a", "page": 1}, {"text": "b", "page": 2}]
    vectors = np.array([[1., 0.], [0., 1.]], dtype=np.float32)
    import rag.retrieval as retrieval
    retrieval.embed_texts = lambda texts: np.array([[1., 0.]], dtype=np.float32)
    result = retrieve("a", chunks, vectors, top_k=2, min_similarity=0.5)
    assert len(result) == 1 and result[0]["page"] == 1

def test_rag_abstains_without_matches():
    assert "couldn't find" in answer_question("unknown", [])

def test_rag_passes_page_context_and_returns_cited_answer(monkeypatch):
    seen = {}
    def fake_generate(prompt, system=None):
        seen["prompt"], seen["system"] = prompt, system
        return "The result is 42 (p. 7)."
    monkeypatch.setattr("llm.providers.generate", fake_generate)
    # qa imports generate directly, so patch its module binding.
    monkeypatch.setattr("rag.qa.generate", fake_generate)
    result = answer_question("What is the result?", [{"text": "The result is 42.", "page": 7}])
    assert "(p. 7)" in result and "[Page 7]" in seen["prompt"]

def test_image_prompt_enhancement_uses_retrieved_pages(monkeypatch):
    seen = {}
    def fake_generate(prompt, system=None):
        seen["prompt"] = prompt
        return "A careful visual of the documented concept."
    monkeypatch.setattr(prompts, "generate", fake_generate)
    result = prompts.enhance_prompt("Draw it", [{"text": "A documented fact", "page": 2}])
    assert "documented concept" in result and "[Page 2]" in seen["prompt"]

def test_image_generation_saves_image_once(monkeypatch, tmp_path):
    from PIL import Image
    class FakePipeline:
        def __call__(self, *args, **kwargs):
            class Result:
                images = [Image.new("RGB", (8, 8), "white")]
            return Result()
    monkeypatch.setattr(generator, "_pipeline", lambda: FakePipeline())
    image, path = generator.generate_image("test prompt", tmp_path)
    assert image.size == (8, 8) and path.exists()

def test_diffusion_pipeline_loads_cached_model_without_network(monkeypatch):
    import sys
    from types import ModuleType, SimpleNamespace
    fake_torch = ModuleType("torch")
    fake_torch.cuda = SimpleNamespace(is_available=lambda: False)
    fake_torch.float16, fake_torch.float32 = "fp16", "fp32"
    fake_torch.set_num_threads = lambda count: None
    calls = {}
    class FakePipeline:
        def __init__(self):
            self.vae = SimpleNamespace(enable_slicing=lambda: calls.update(vae_slicing=True))
        @classmethod
        def from_pretrained(cls, model, **kwargs):
            calls["model"], calls["kwargs"] = model, kwargs
            return cls()
        def to(self, device):
            calls["device"] = device
            return self
        def enable_attention_slicing(self): calls["attention_slicing"] = True
    fake_diffusers = ModuleType("diffusers")
    fake_diffusers.StableDiffusionPipeline = FakePipeline
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)
    monkeypatch.setattr(generator, "settings", SimpleNamespace(image_local_files_only=True, image_model="runwayml/stable-diffusion-v1-5", cpu_threads=0))
    generator._pipeline.cache_clear()
    try:
        generator._pipeline()
    finally:
        generator._pipeline.cache_clear()
    assert calls["model"] == generator.settings.image_model
    assert calls["kwargs"]["local_files_only"] is True
    assert calls["kwargs"]["dtype"] == "fp32"
    assert calls["device"] == "cpu" and calls["vae_slicing"]

def test_missing_offline_model_has_actionable_message(monkeypatch):
    import sys
    from types import ModuleType, SimpleNamespace
    fake_torch = ModuleType("torch")
    fake_torch.cuda = SimpleNamespace(is_available=lambda: False)
    fake_torch.float16, fake_torch.float32 = "fp16", "fp32"
    fake_torch.set_num_threads = lambda count: None
    class MissingPipeline:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            raise OSError("not cached")
    fake_diffusers = ModuleType("diffusers")
    fake_diffusers.StableDiffusionPipeline = MissingPipeline
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)
    monkeypatch.setattr(generator, "settings", SimpleNamespace(image_local_files_only=True, image_model="runwayml/stable-diffusion-v1-5", cpu_threads=0))
    generator._pipeline.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="IMAGE_LOCAL_FILES_ONLY=false"):
            generator._pipeline()
    finally:
        generator._pipeline.cache_clear()

def test_missing_ollama_reports_setup_command(monkeypatch):
    import llm.providers as provider
    class BadClient:
        def __init__(self, **kwargs): pass
        def chat(self, **kwargs): raise ConnectionError("offline")
    monkeypatch.setattr("ollama.Client", BadClient)
    with pytest.raises(RuntimeError, match="ollama pull"):
        provider.generate("hello")

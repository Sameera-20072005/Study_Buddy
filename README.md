# Study Buddy

Study Buddy is a local-first PDF learning assistant. It indexes selectable PDF text once, uses semantic retrieval to answer questions with page citations, and can turn a prompt grounded in the same PDF into an illustration with Stable Diffusion.

## Features

- Page-preserving PDF extraction with clear rejection of encrypted, unreadable, empty, and scanned/image-only documents (OCR is not built in).
- 1,000-character recursive chunks with 200-character overlap; `all-MiniLM-L6-v2` embeddings are normalized and cached on disk.
- Cosine retrieval with configurable top-K and minimum similarity.
- RAG responses instruct the LLM to cite retrieved pages and abstain when evidence is missing.
- PDF-grounded prompt enhancement and lazy-loaded Diffusers pipeline, using CUDA when available or CPU otherwise.
- Ollama/Qwen 2.5 3B as the default provider; optional Gemini via an environment key.

## Architecture

```text
app/streamlit_app.py       Streamlit UI and session state
config/settings.py         Environment-backed settings
core/                      PDF extraction and page-aware chunking
rag/                       Embeddings, local document store, retrieval, QA
llm/providers.py            Ollama and Gemini adapters
image_generation/          Prompt enhancement and cached Diffusers model
utils/                     Validation and logging helpers
data/                      Local active document and vector cache
outputs/                    Generated images and reports
utils/                      Input validation and retrieval analytics
tests/                      Unit tests
main.py                     Streamlit launcher
```

## Prerequisites and installation

Python 3.11 or 3.12 is recommended for broad ML wheel compatibility. PyTorch installation depends on your operating system and CUDA version; install the CPU or matching CUDA build using the [official PyTorch selector](https://pytorch.org/get-started/locally/). For CPU-only systems:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch
python -m pip install -r requirements.txt
```

On macOS/Linux, use `python3.12 -m venv .venv`, activate with `source .venv/bin/activate`, then install PyTorch and requirements. The configured Stable Diffusion model is `runwayml/stable-diffusion-v1-5`. The app uses the local Hugging Face cache by default (`IMAGE_LOCAL_FILES_ONLY=true`) so it works without Hub/DNS access when the weights are already cached. On a connected machine, set `IMAGE_LOCAL_FILES_ONLY=false` to download the model once; CPU image generation can be slow and requires substantial memory and disk space.

## Ollama setup

Install Ollama for your platform, start its local service, then download the default model:

```powershell
ollama pull qwen2.5:3b
ollama list
```

The app connects to `http://localhost:11434`. Set `OLLAMA_BASE_URL` if your service uses another address.

## Environment

Copy `.env.example` to `.env` and edit values as needed. `.env` is ignored by Git. To use Gemini, set `LLM_PROVIDER=gemini` and `GEMINI_API_KEY` in the process environment (or your local environment manager). Ollama remains the default and requires no API key.

Settings include `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K`, `MIN_SIMILARITY`, `EMBEDDING_MODEL`, `OLLAMA_MODEL`, `IMAGE_MODEL`, `IMAGE_LOCAL_FILES_ONLY`, `IMAGE_WIDTH`, `IMAGE_HEIGHT`, `IMAGE_STEPS`, `IMAGE_GUIDANCE_SCALE`, and `CPU_THREADS` (`0` keeps PyTorch's default thread count).

## Run

```powershell
python main.py
```

Or run `streamlit run app/streamlit_app.py`. Upload a selectable-text PDF in the sidebar, then use **Ask Your PDF** or **Generate Images**. Re-uploading a different PDF rebuilds the active index; re-uploading the same content reuses its local vectors. Use the sidebar reset control before selecting a replacement. Generated PNG files are stored in `outputs/generated_images/`.

## How the pipelines work

1. PyPDF extracts each page; the recursive splitter creates chunks without losing their source page.
2. Sentence Transformers encodes the chunks. NumPy stores vectors and JSON stores chunk text/metadata; content hashes prevent needless re-embedding.
3. A question or image idea is embedded with the same model. Scikit-learn cosine similarity ranks chunks and the configured threshold filters weak matches.
4. For Q&A, retrieved excerpts and page labels go to the chosen provider with instructions to answer only from evidence and cite pages.
5. For images, the provider rewrites the idea using retrieved PDF context, then Diffusers generates and saves an image. The UI shows source pages, prompt, preview, and download.

The Q&A passage panel includes a similarity chart. `utils.evaluation.save_retrieval_report()` can export a CSV and PNG chart for a retrieval result list to `outputs/reports/`.

## Tests

Run `python -m pytest`. The suite covers PDF validation and extraction errors, chunk/page metadata, retrieval ranking and thresholding, and the RAG abstention path. Model-backed tests should mock provider/model calls if extending the suite so CI does not need model downloads.

## Troubleshooting

- **Ollama connection/model error:** start Ollama and run `ollama pull qwen2.5:3b`; check the configured base URL.
- **Scanned PDF message:** run OCR separately to create a text-searchable PDF, then upload it again.
- **First upload is slow:** the sentence-transformer weights download once; later queries reuse vectors.
- **Image generation is slow or runs out of memory:** use CUDA with a compatible PyTorch build, or lower image dimensions and steps. CPU is supported but slow.
- **Model download/authentication issue:** check network access and the Hugging Face model availability; gated models require Hugging Face authentication.
- **Gemini configuration:** select `LLM_PROVIDER=gemini` and provide `GEMINI_API_KEY`; no key is needed with Ollama.

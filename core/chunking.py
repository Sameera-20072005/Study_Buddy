"""Recursive chunking while retaining the originating page metadata."""
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config.settings import settings

def create_chunks(pages: list[dict]) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap, add_start_index=True)
    reserved = {"text", "metadata"}
    docs = [Document(page_content=p["text"], metadata={k: v for k, v in p.items() if k not in reserved}) for p in pages]
    chunks = []
    for doc in splitter.split_documents(docs):
        chunks.append({"text": doc.page_content, **doc.metadata, "start_index": doc.metadata.get("start_index", 0)})
    return chunks

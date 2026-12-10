"""Study Buddy Streamlit dashboard."""
import streamlit as st
import pandas as pd
from config.settings import settings
from image_generation.generator import generate_image
from image_generation.prompts import enhance_prompt
from rag.document_store import ingest_pdf
from rag.qa import answer_question
from rag.retrieval import retrieve
from utils.validation import validate_question

st.set_page_config(page_title="Study Buddy", page_icon="📚", layout="wide")
st.title("📚 Study Buddy")
st.caption("Ask questions and create illustrations grounded in your PDF.")
if "document" not in st.session_state:
    st.session_state.document = None
if "chat" not in st.session_state:
    st.session_state.chat = []
if "upload_version" not in st.session_state:
    st.session_state.upload_version = 0

with st.sidebar:
    st.header("Your document")
    upload = st.file_uploader("Upload a text-based PDF", type=["pdf"], key=f"pdf_upload_{st.session_state.upload_version}")
    if upload is not None and (st.session_state.document is None or st.session_state.document["sha256"] != __import__("hashlib").sha256(upload.getvalue()).hexdigest()):
        try:
            with st.spinner("Reading and indexing PDF…"):
                st.session_state.document = ingest_pdf(upload.name, upload.getvalue())
                st.session_state.chat = []
            st.success("Document ready")
        except Exception as exc:
            st.session_state.document = None
            st.error(str(exc))
    doc = st.session_state.document
    if doc:
        st.write(f"**{doc['filename']}**")
        st.caption(f"{doc['pages']} pages · {len(doc['chunks'])} chunks")
        if st.button("Replace / reset document"):
            st.session_state.document = None
            st.session_state.chat = []
            st.session_state.upload_version += 1
            st.rerun()
    else:
        st.info("Upload a PDF to get started.")

ask_tab, image_tab = st.tabs(["Ask Your PDF", "Generate Images"])
with ask_tab:
    st.subheader("Ask a question")
    for item in st.session_state.chat:
        with st.chat_message(item["role"]):
            st.markdown(item["content"])
            if item.get("sources"):
                with st.expander("Retrieved passages"):
                    st.bar_chart(pd.DataFrame({"Page": [f"p. {s['page']}" for s in item["sources"]], "Similarity": [s["similarity"] for s in item["sources"]]}).set_index("Page"))
                    for source in item["sources"]:
                        st.markdown(f"**Page {source['page']} · similarity {source['similarity']:.3f}**")
                        st.write(source["text"])
    question = st.chat_input("Ask something from your PDF", disabled=not doc)
    if question and doc:
        try:
            question = validate_question(question)
            st.session_state.chat.append({"role": "user", "content": question})
            matches = retrieve(question, doc["chunks"], doc["vectors"])
            with st.spinner("Searching your PDF and preparing an answer…"):
                response = answer_question(question, matches)
            st.session_state.chat.append({"role": "assistant", "content": response, "sources": matches})
            st.rerun()
        except Exception as exc:
            st.error(str(exc))

with image_tab:
    st.subheader("Create an illustration from your PDF")
    idea = st.text_area("What would you like to visualize?", max_chars=1000, disabled=not doc, placeholder="Describe a scene or concept from your document…")
    if st.button("Generate image", disabled=not doc or not idea.strip(), type="primary"):
        try:
            idea = validate_question(idea)
            matches = retrieve(idea, doc["chunks"], doc["vectors"])
            with st.spinner("Grounding your prompt in the document…"):
                enhanced = enhance_prompt(idea, matches)
            st.markdown("**Enhanced prompt**")
            st.write(enhanced)
            image_status = "Loading the cached model and generating on CPU…" if settings.image_local_files_only else "Downloading/loading the model and generating on CPU…"
            with st.spinner(image_status):
                image, path = generate_image(enhanced)
            st.image(image, caption=f"From {doc['filename']} · pages {', '.join(str(m['page']) for m in matches) or 'no matching passages'}", use_container_width=True)
            st.download_button("Download image", data=path.read_bytes(), file_name=path.name, mime="image/png")
            with st.expander("Source passages"):
                if matches:
                    for source in matches:
                        st.markdown(f"**Page {source['page']} · similarity {source['similarity']:.3f}**")
                        st.write(source["text"])
                else:
                    st.info("No passages passed the similarity threshold; the enhanced prompt was not given PDF facts.")
        except Exception as exc:
            st.error(str(exc))

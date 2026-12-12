import os
from uuid import uuid4

import httpx
import streamlit as st

st.set_page_config(page_title="KnowledgAI", page_icon="📚", layout="centered")
API = os.getenv("API_URL", "http://127.0.0.1:8000")


def request(path, method="GET", **options):
    try:
        response = httpx.request(method, API + path, timeout=180, **options)
        if response.is_error:
            st.error(response.text)
            st.stop()
        return response.json()
    except httpx.HTTPError:
        st.error("Cannot reach the KnowledgAI API. Check the backend and retry.")
        st.stop()


def display(turn):
    with st.chat_message("assistant"):
        st.text(turn["answer"])
        for i, source in enumerate(turn["citations"], 1):
            label = f"[{i}] {source['filename']}"
            if source["page"]:
                label += f" · page {source['page']}"
            with st.expander(label):
                st.text(source["quote"])
                st.caption("Full passage")
                st.text(source["text"])
        cost = turn["cost_usd"]
        price = "unpriced" if cost is None else f"${cost:.6f}"
        st.caption(f"{turn['model']} · {turn['latency_ms']} ms · "
                   f"{turn['input_tokens']} in / {turn['output_tokens']} out · {price}")


st.session_state.setdefault("session", str(uuid4()))
with st.sidebar:
    st.title("Library")
    health = request("/health")
    st.caption(f"{health['provider']} · {health['encoder']}")
    files = st.file_uploader("PDF, TXT or DOCX · up to 5 files", type=["pdf", "txt", "docx"],
                             accept_multiple_files=True, max_upload_size=5)
    if st.button("Index documents", type="primary", disabled=not files):
        with st.spinner("Building index…"):
            info = request("/documents", "POST", files=[
                ("files", (file.name, file.getvalue())) for file in files])
            st.success(f"Added {info['added_chunks']} chunks")
    docs = request("/documents")
    for doc in docs:
        count = doc["chunks"]
        unit = "chunk" if count == 1 else "chunks"
        st.text(f"{doc['filename']} · {count} {unit}")
    st.divider()
    if st.button("New conversation"):
        st.session_state.session = str(uuid4())
    with st.expander("Retrieval settings"):
        k = st.slider("Passages", 1, 10, 4)
        hybrid = st.checkbox("Include BM25", True)
        rerank = st.checkbox("Rerank by sentence coverage", True)
        rewrite = st.checkbox("Use previous question", True)

st.title("KnowledgAI")
st.caption("Ask your documents · Open any citation to check the evidence")
if health["provider"] == "local":
    st.info("Local mode quotes matching sentences. Use specific names and keywords.")
session = st.session_state.session
for turn in request(f"/sessions/{session}"):
    st.chat_message("user").text(turn["question"])
    display(turn)
if not docs:
    st.write("Upload a document in the sidebar, then select **Index documents**.")
if question := st.chat_input("Ask a question", disabled=not docs, max_chars=1500):
    st.chat_message("user").text(question)
    with st.spinner("Finding evidence…"):
        display(request("/ask", "POST", json=dict(question=question, session_id=session,
                                                  k=k, hybrid=hybrid, rerank=rerank, rewrite=rewrite)))

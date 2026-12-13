import os
from secrets import compare_digest
from pathlib import Path
from uuid import uuid4

import httpx
import streamlit as st

st.set_page_config(page_title="KnowledgAI", page_icon="📚", layout="centered")
API = os.getenv("API_URL", "http://127.0.0.1:8000")


token = os.getenv("LIBRARY_TOKEN")
if token and not st.session_state.get("unlocked"):
    st.title("KnowledgAI")
    with st.form("login"):
        supplied = st.text_input("Library access token", type="password")
        if st.form_submit_button("Open library"):
            if compare_digest(supplied.encode(), token.encode()):
                st.session_state.unlocked = True
                st.rerun()
            st.error("Invalid access token")
    st.stop()


def request(path, method="GET", **options):
    try:
        if token:
            options["headers"] = {"Authorization": f"Bearer {token}"}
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
        if turn.get("corrected_question"):
            st.text(f"Interpreted as “{turn['corrected_question']}”")
        if turn.get("answer_type") == "partial":
            excerpt, _, notice = turn["answer"].rpartition("\n\n")
            st.markdown("**Related details from your documents**")
            st.text(excerpt)
            st.info(notice)
        else:
            st.text(turn["answer"])
        if turn.get("answer_type") == "conversation":
            return
        for i, source in enumerate(turn["citations"], 1):
            label = f"[{i}] {source['filename']}"
            if source["page"]:
                label += f" · page {source['page']}"
            with st.expander(label):
                st.text(source["quote"])
                st.caption("Full passage")
                st.text(source["text"])
        trace = turn.get("trace", {})
        if trace.get("mode") == "extractive_fallback":
            st.caption("Showing a verified excerpt because generation did not provide a usable answer.")
        with st.expander("Retrieval details", expanded=False):
            st.text(turn["query"])
            st.json(trace)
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
    if len(files) > 5:
        st.warning("Select at most five files per upload.")
    if st.button("Index documents", type="primary", disabled=not files or len(files) > 5):
        with st.spinner("Building index…"):
            info = request("/documents", "POST", files=[
                ("files", (file.name, file.getvalue())) for file in files])
            st.success(f"Added {info['added_chunks']} chunks")
    docs = request("/documents")
    if not docs and st.button("Load sample library"):
        samples = sorted(Path(__file__).with_name("examples").glob("*.txt"))
        with st.spinner("Indexing synthetic examples…"):
            for offset in range(0, len(samples), 5):
                request("/documents", "POST", files=[
                    ("files", (p.name, p.read_bytes())) for p in samples[offset:offset + 5]])
        st.rerun()
    for doc in docs:
        count = doc["chunks"]
        unit = "chunk" if count == 1 else "chunks"
        st.text(f"{doc['filename']} · {count} {unit}")
    if docs:
        with st.expander("Manage documents"):
            selected = st.selectbox("Document", docs, format_func=lambda d:
                                    f"{d['filename']} · {d['document_id'][:8]}")
            confirm = st.checkbox("Remove document and chats citing it", key=selected["document_id"])
            if st.button("Remove document", disabled=not confirm):
                request(f"/documents/{selected['document_id']}", "DELETE")
                st.rerun()
    if token and st.button("Lock library"):
        st.session_state.clear()
        st.rerun()
    st.divider()
    if st.button("New conversation"):
        st.session_state.session = str(uuid4())
    with st.expander("Retrieval settings"):
        k = st.slider("Passages", 1, 10, 4)
        hybrid = st.checkbox("Include BM25", True)
        rerank = st.checkbox("Rerank by sentence coverage", True)
        rewrite = st.checkbox("Use previous question", True)

st.title("KnowledgAI")
st.caption("DOCUMENT ASSISTANT  /  " + health["provider"].upper())
left, middle, right = st.columns(3)
left.metric("Documents", len(docs), border=True)
middle.metric("Indexed passages", sum(d["chunks"] for d in docs), border=True)
right.metric("Retrieval", "Hybrid" if hybrid else "Vector", border=True)
session = st.session_state.session
history = request(f"/sessions/{session}")
if not history:
    st.write("Welcome! Ask about your documents, then open a citation to check the evidence.")
if not docs:
    st.write("Choose **Load sample library** to try the demo, or upload your own files and select **Index documents**.")

for turn in history:
    st.chat_message("user").text(turn["question"])
    display(turn)

examples = {"releases.txt": "What is the deployment process?",
            "orion.txt": "When does Orion launch?",
            "queue.txt": "What prevents duplicate charges?"}
names = {d["filename"] for d in docs}
suggestions = [q for name, q in examples.items() if name in names]
suggestions.append("What can you do?")
selected = None
if not history or history[-1].get("answer_type") in {"conversation", "insufficient"}:
    for column, suggestion in zip(st.columns(len(suggestions)), suggestions):
        if column.button(suggestion, use_container_width=True):
            selected = suggestion

typed = st.chat_input("Ask a question", max_chars=1500)
if question := typed or selected:
    with st.spinner("Preparing your answer…"):
        request("/ask", "POST", json=dict(question=question, session_id=session,
                                          k=k, hybrid=hybrid, rerank=rerank, rewrite=rewrite))
    st.rerun()

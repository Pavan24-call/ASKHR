"""AskHR - Streamlit chat UI.   Run:  streamlit run app.py"""
from __future__ import annotations

import streamlit as st

from askhr.loader import list_pdfs
from askhr.rag import AskHR
from askhr.settings import Settings

st.set_page_config(page_title="AskHR - HR Policy Assistant", page_icon="💼", layout="wide")

EXAMPLES = [
    "How many days of annual leave do I get?",
    "Which form do I need for international travel?",
    "What is the room rent cap under health insurance?",
    "Can I work from abroad?",
]


@st.cache_resource(show_spinner="Indexing HR policies...")
def get_app(settings: Settings, revision: int = 0) -> AskHR:  # revision busts the cache after uploads
    return AskHR.from_settings(settings)


def render_sources(resp, key: str):
    if not resp["sources"]:
        return
    st.caption("Sources")
    for s in resp["sources"]:
        with st.expander(f"[{s['id']}] {s['file']} - page {s['page']}"):
            st.write(s["snippet"])
            ranks = []
            if s.get("bm25_rank"):
                ranks.append(f"BM25 rank {s['bm25_rank']}")
            if s.get("dense_rank"):
                ranks.append(f"FAISS rank {s['dense_rank']}")
            st.caption(" | ".join(ranks) + f" | fused score {s['score']}" if ranks else f"score {s['score']}")


base = Settings.from_env()
if "revision" not in st.session_state:
    st.session_state.revision = 0
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.title("💼 AskHR")
    st.caption("Ask about leave, travel, insurance and remote work. Answers cite the policy PDFs.")
    mode = st.radio("Retrieval", ["hybrid", "bm25", "dense"], index=["hybrid", "bm25", "dense"].index(base.retrieval_mode),
                    help="hybrid = BM25 keyword + FAISS semantic search, fused with Reciprocal Rank Fusion")
    top_k = st.slider("Passages to retrieve (top-k)", 1, 10, base.top_k)
    st.divider()
    backend = "Gemini " + base.llm_model if base.uses_gemini else "Offline extractive (no GOOGLE_API_KEY set)"
    st.markdown(f"**Answer engine:** {backend}")
    st.markdown(f"**Embeddings:** {base.embedding_provider}")
    st.markdown(f"**Chunking:** {base.chunk_strategy} / {base.chunk_size}")
    st.divider()
    st.markdown("**Policy documents**")
    for pdf in list_pdfs(base.policy_dir):
        st.markdown(f"- {pdf.name}")
    uploads = st.file_uploader("Add policy PDFs", type="pdf", accept_multiple_files=True)
    if uploads and st.button("Add & re-index"):
        base.policy_dir.mkdir(parents=True, exist_ok=True)
        for up in uploads:
            (base.policy_dir / up.name).write_bytes(up.getvalue())
        st.session_state.revision += 1
        st.rerun()
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

st.header("HR Policy Assistant")

try:
    app = get_app(base, st.session_state.revision)
except FileNotFoundError:
    st.error(f"No policy PDFs found in `{base.policy_dir}`. Add PDFs or run `python scripts/generate_sample_pdfs.py`.")
    st.stop()

for i, m in enumerate(st.session_state.messages):
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            render_sources(m["resp"], f"hist{i}")

if not st.session_state.messages:
    st.write("Try one of these:")
    cols = st.columns(len(EXAMPLES))
    for c, q in zip(cols, EXAMPLES):
        if c.button(q, use_container_width=True):
            st.session_state.pending = q
            st.rerun()

question = st.chat_input("Ask an HR policy question...") or st.session_state.pop("pending", None)
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching policies..."):
            resp = app.ask(question, top_k=top_k, mode=mode).to_dict()
        st.markdown(resp["answer"])
        if resp["warning"]:
            st.warning(resp["warning"])
        render_sources(resp, "new")
        st.caption(f"{resp['answerer']} - {resp['latency_s']}s - retrieval: {mode}, k={top_k}")
    st.session_state.messages.append({"role": "assistant", "content": resp["answer"], "resp": resp})

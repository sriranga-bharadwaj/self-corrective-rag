"""Streamlit demo: streamlit run app.py"""
import os
from dataclasses import asdict

import streamlit as st

from src.bootstrap import build_systems, log_run
from src.config import Settings
from src.index import Embedder
from src.ingest import SUPPORTED

st.set_page_config(page_title="Self-Corrective RAG", layout="wide")

ROUTE_LABELS = {
    "baseline": "Baseline: answered from top-k without checking the evidence",
    "local": "Local evidence was sufficient",
    "rewrite": "Corrected: query rewritten, second retrieval was sufficient",
    "fallback": "Corrected: local evidence weak, answered from fallback search",
    "abstain": "Abstained: evidence stayed insufficient",
}


@st.cache_resource(show_spinner="Loading embedding model...")
def get_embedder(name: str):
    return Embedder(name)


@st.cache_resource(show_spinner="Loading indexes...")
def get_systems(version: int):
    settings = Settings()
    return settings, build_systems(settings, get_embedder(settings.embed_model), rebuild=version > 0)


def show_result(result) -> None:
    box = st.info if result.abstained else st.success
    box(ROUTE_LABELS.get(result.route, result.route))
    st.markdown(result.answer)
    if result.citations:
        st.markdown("**Sources**")
        for cite in result.citations:
            page = f", p.{cite['page']}" if cite["page"] else ""
            st.markdown(f"- [{cite['n']}] {cite['title']} - `{cite['source']}`{page} ({cite['origin']})")
    if result.invalid_citations:
        st.warning(f"The answer cited passage numbers that do not exist: {result.invalid_citations}")

    a, b, c, d = st.columns(4)
    a.metric("Latency (s)", result.latency_s)
    b.metric("LLM calls", result.llm_calls)
    c.metric("Tokens in", result.tokens_in)
    d.metric("Tokens out", result.tokens_out)

    if result.rewritten_query:
        st.markdown(f"**Rewritten query:** {result.rewritten_query}")
    if result.fallback_provider:
        st.markdown(f"**Fallback provider:** {result.fallback_provider}")
    if result.evaluations:
        with st.expander("Evaluator decisions"):
            for verdict in result.evaluations:
                st.json(asdict(verdict))
    with st.expander(f"Passages used ({len(result.passages)})"):
        for number, hit in enumerate(result.passages, start=1):
            st.markdown(f"**[{number}] {hit.chunk.title}** - `{hit.chunk.source}` "
                        f"({hit.chunk.origin}, similarity {hit.score:.2f})")
            st.write(hit.chunk.text)
    with st.expander("Trace"):
        st.json(result.trace)


st.title("Self-Corrective RAG (CRAG)")
st.caption("Evidence check, query rewrite and fallback search around a standard RAG pipeline. "
           "Educational prototype: not a source for legal, medical or financial decisions.")

if "index_version" not in st.session_state:
    st.session_state.index_version = 0

try:
    settings, systems = get_systems(st.session_state.index_version)
except Exception as error:
    st.error(f"Setup failed: {error}")
    st.stop()

with st.sidebar:
    st.header("Settings")
    mode = st.radio("System", ["CRAG", "Baseline", "Compare both"])
    settings.top_k = st.slider("Top-k passages", 1, 8, settings.top_k)
    settings.threshold = st.slider("Evaluator threshold", 0.0, 1.0, settings.threshold, 0.05)
    has_key = bool(os.getenv("TAVILY_API_KEY"))
    use_web = st.checkbox("Web search fallback (Tavily)", value=has_key, disabled=not has_key,
                          help="Needs TAVILY_API_KEY in .env. Otherwise the offline fallback corpus is used.")
    settings.use_web = use_web
    systems["fallback"].tavily_key = os.getenv("TAVILY_API_KEY") if use_web else None
    st.caption(f"Model: {settings.gemini_model} | prompts: {settings.prompt_version}")
    st.caption(f"Local index: {len(systems['local_index'].chunks)} chunks")

    st.header("Add documents")
    uploads = st.file_uploader("PDF, TXT or MD", type=[s.lstrip(".") for s in SUPPORTED],
                               accept_multiple_files=True)
    if st.button("Save and rebuild index", disabled=not uploads):
        settings.corpus_dir.mkdir(parents=True, exist_ok=True)
        for upload in uploads:
            (settings.corpus_dir / os.path.basename(upload.name)).write_bytes(upload.getvalue())
        st.session_state.index_version += 1
        st.rerun()

question = st.text_input("Ask a question about the indexed documents")
if st.button("Ask", type="primary") and question.strip():
    chosen = {"CRAG": ["crag"], "Baseline": ["baseline"], "Compare both": ["baseline", "crag"]}[mode]
    columns = st.columns(len(chosen))
    for column, name in zip(columns, chosen):
        with column:
            st.subheader(name.upper())
            try:
                with st.spinner("Working..."):
                    result = systems[name].run(question)
                log_run(result, settings)
                show_result(result)
            except Exception as error:
                st.error(str(error))

"""Streamlit demo: streamlit run app.py"""
import os
import tempfile
from pathlib import Path

import streamlit as st

from src import ui
from src.bootstrap import build_systems, log_run
from src.config import ROOT, Settings
from src.index import Embedder
from src.ingest import SUPPORTED, read_pdf

st.set_page_config(page_title="Self-Corrective RAG", page_icon="◐", layout="wide")

try:
    st.html(f"<style>{(ROOT / 'assets' / 'style.css').read_text(encoding='utf-8')}</style>")
except OSError:
    pass  # the app still works unstyled


@st.cache_resource(show_spinner="Loading embedding model...")
def get_embedder(name: str):
    return Embedder(name)


@st.cache_resource(show_spinner="Loading indexes...")
def get_systems(version: int):
    settings = Settings()
    return settings, build_systems(settings, get_embedder(settings.embed_model), rebuild=version > 0)


def render_result(name: str, result, wide: bool) -> None:
    """One system's answer, route taken and sources."""
    shown = "abstain" if result.abstained else result.route  # a baseline that declined is not "answered"
    st.html(f'<div class="res-head"><span class="sys">{name.upper()}</span>{ui.route_badge(shown)}</div>'
            f'<p class="res-why">{ui.esc(ui.route_explanation(shown))}</p>')
    with st.container(key=f"answer-{shown}-{name}"):
        st.markdown(ui.answer_markdown(result.answer), unsafe_allow_html=True)
    if result.invalid_citations:
        st.warning(f"The answer cited passage numbers that do not exist: {result.invalid_citations}")
    st.html(ui.meter_row(result))

    route_html = '<div class="sec">Route taken</div>' + ui.timeline(result.trace)
    source_html = (f'<div class="sec">Sources · {len(result.passages)} passages</div>'
                   + (ui.passages_html(result) if result.passages else
                      '<p class="res-why">No passages were retrieved.</p>'))
    if wide:
        left, right = st.columns([5, 7], gap="large")
        left.html(route_html)
        right.html(source_html)
    else:
        st.html(route_html)
        st.html(source_html)
    with st.expander("Raw trace and evaluator JSON"):
        st.json({"trace": result.trace, "rewritten_query": result.rewritten_query,
                 "fallback_provider": result.fallback_provider})


st.session_state.setdefault("index_version", 0)
st.session_state.setdefault("last", None)
st.session_state.setdefault("history", [])

try:
    settings, systems = get_systems(st.session_state.index_version)
except RuntimeError as error:
    st.html('<div class="mast"><div><h1>Self-Corrective <em>RAG</em></h1></div></div>')
    st.error(f"**Setup problem.** {error}")
    st.markdown("Create a file named `.env` in the project folder containing `GEMINI_API_KEY=your_key` "
                "(free key: aistudio.google.com/apikey), then reload this page.")
    st.stop()
except Exception as error:
    st.error(f"Setup failed: {error}")
    st.stop()

tavily_key = os.getenv("TAVILY_API_KEY")

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.subheader("System")
    mode = st.radio("Which pipeline", ["CRAG", "Baseline", "Compare both"], label_visibility="collapsed")
    st.subheader("Retrieval")
    settings.top_k = st.slider("Passages per search (top-k)", 1, 8, settings.top_k)
    settings.threshold = st.slider("Evidence threshold", 0.0, 1.0, settings.threshold, 0.05,
                                   help="CRAG answers only when the evaluator score reaches this. "
                                        "Higher means stricter: more rewrites, fallbacks and refusals.")
    use_web = st.checkbox("Web search fallback (Tavily)", value=bool(tavily_key), disabled=not tavily_key,
                          help="Needs TAVILY_API_KEY in .env. Otherwise the offline fallback corpus is used.")
    settings.use_web = use_web
    systems["fallback"].tavily_key = tavily_key if use_web else None

    st.subheader("Documents")
    st.html(ui.corpus_rows(systems["local_index"].chunks))
    st.caption(f"{len(systems['local_index'].chunks)} chunks indexed")
    uploads = st.file_uploader("Add PDF, TXT or MD", type=[s.lstrip(".") for s in SUPPORTED],
                               accept_multiple_files=True, label_visibility="collapsed")
    if st.button("Save and rebuild index", disabled=not uploads, use_container_width=True):
        settings.corpus_dir.mkdir(parents=True, exist_ok=True)
        saved, problems = 0, []
        for upload in uploads:
            name = os.path.basename(upload.name)
            if name.lower().endswith(".pdf"):  # check first: one bad PDF must not break the index
                with tempfile.TemporaryDirectory() as tmp:
                    probe = Path(tmp) / name
                    probe.write_bytes(upload.getvalue())
                    try:
                        read_pdf(probe)
                    except ValueError as error:
                        problems.append(f"{name}: {error}")
                        continue
            (settings.corpus_dir / name).write_bytes(upload.getvalue())
            saved += 1
        if problems:
            st.session_state.upload_problems = problems
        if saved:
            st.session_state.index_version += 1
            st.rerun()
    for problem in st.session_state.pop("upload_problems", []):
        st.error(problem)

    if st.session_state.history:
        st.subheader("Recent")
        with st.container(key="recent"):
            for number, past in enumerate(st.session_state.history[:5]):
                if st.button(ui.clip(past, 44), key=f"recent-{number}", help=past):
                    st.session_state.queued = past
                    st.rerun()
    st.caption(f"{settings.gemini_model} · prompts {settings.prompt_version}")

# ---------------------------------------------------------------- masthead + ask
st.html(
    '<div class="mast"><div><h1>Self-Corrective <em>RAG</em></h1>'
    '<p>Ask a question about your documents. CRAG checks its own evidence, rewrites the search or falls back '
    'when the first retrieval is weak, and declines when nothing supports an answer.</p></div>'
    f'<div class="stamp"><b>{len(systems["local_index"].chunks)}</b> chunks indexed<br>'
    f'top-k <b>{settings.top_k}</b> · threshold <b>{settings.threshold:.2f}</b><br>'
    f'fallback <b>{"web" if (tavily_key and use_web) else "offline corpus"}</b></div></div>')

with st.form("ask", border=True):
    text_col, button_col = st.columns([6, 1], vertical_alignment="center")
    typed = text_col.text_input("Question", placeholder="Ask something about the indexed documents…",
                                label_visibility="collapsed")
    submitted = button_col.form_submit_button("Ask", type="primary", use_container_width=True)

st.html('<div class="eg-label">Try one</div>')
with st.container(key="examples"):
    example_cols = st.columns(len(ui.EXAMPLES))
    for number, (column, (kind, example)) in enumerate(zip(example_cols, ui.EXAMPLES)):
        if column.button(example, key=f"eg-{number}", help=f"Exercises the {kind.lower()} route"):
            st.session_state.queued = example
            st.rerun()

question = st.session_state.pop("queued", None) or (typed.strip() if submitted else "")

# ---------------------------------------------------------------- run
if question:
    chosen = {"CRAG": ["crag"], "Baseline": ["baseline"], "Compare both": ["baseline", "crag"]}[mode]
    st.html(f'<div class="sec">Running · {ui.esc(ui.clip(question, 90))}</div>')
    columns = st.columns(len(chosen), gap="large")
    outcome = {"question": question, "mode": mode, "results": {}, "errors": {}}
    for column, name in zip(columns, chosen):
        with column:
            st.html(f'<div class="res-head"><span class="sys">{name.upper()}</span></div>')
            live = st.empty()
            seen: list = []

            def on_step(entry, seen=seen, live=live):
                seen.append(entry)
                live.html(ui.timeline(seen, running=True))

            try:
                result = systems[name].run(question, on_step=on_step)
                log_run(result, settings)
                outcome["results"][name] = result
            except Exception as error:
                outcome["errors"][name] = str(error)
    st.session_state.last = outcome
    st.session_state.history = [question] + [q for q in st.session_state.history if q != question]
    st.rerun()

# ---------------------------------------------------------------- show last outcome
last = st.session_state.last
if not last:
    st.html('<div class="empty">Pick an example above, or ask your own question.</div>')
    st.stop()

st.html(f'<div class="sec">Question</div><p style="font-family:var(--serif);font-size:1.5rem;margin:.2rem 0 0;'
        f'line-height:1.3">{ui.esc(last["question"])}</p>')
for name, message in last["errors"].items():
    st.error(f"{name.upper()} failed: {message}")

results = last["results"]
note = ui.compare_note(results.get("baseline"), results.get("crag")) if len(results) == 2 else ""
if note:
    st.html(f'<div class="note"><b>Compared</b>{ui.esc(note)}</div>')
if results:
    columns = st.columns(len(results), gap="large")
    for column, (name, result) in zip(columns, results.items()):
        with column:
            render_result(name, result, wide=len(results) == 1)

"""HTML builders for the Streamlit app.

Everything that came from a document, a user or a model goes through `esc()` first. Retrieved text is
rendered as plain text on purpose: Markdown in a source file (a leading `# Heading`) must never be
interpreted, otherwise it shows up as a giant heading in the passage list.
"""
import html
import re

ROUTES = {
    # key: (short label, one-line explanation, css class)
    "baseline": ("Baseline", "Answered from the top-k passages without checking them", "baseline"),
    "local": ("Local", "The indexed documents had enough evidence", "local"),
    "rewrite": ("Rewrite", "First search was weak; the rewritten query found enough evidence", "rewrite"),
    "fallback": ("Fallback", "Local documents stayed weak; answered from the fallback source", "fallback"),
    "abstain": ("Abstained", "No source had enough evidence, so no answer was given", "abstain"),
}

ORIGIN_LABEL = {"local": "local docs", "fallback": "offline fallback", "web": "web search"}

# Questions that exercise each route of the starter corpus.
EXAMPLES = [
    ("Local", "What are parametric and non-parametric memory in RAG?"),
    ("Local", "How many dimensions do all-MiniLM-L6-v2 embeddings have?"),
    ("Rewrite", "whats the difference b/w direct n indirect injection"),
    ("Fallback", "What is BM25 and why combine it with vector search?"),
    ("Fallback", "What is LLMLingua used for?"),
    ("Abstain", "Who won the 2022 FIFA World Cup?"),
]


def esc(value) -> str:
    return html.escape(str(value if value is not None else ""), quote=True)


def tidy_passage(text: str) -> str:
    """Drop Markdown heading marks that survive whitespace flattening ('# Title ## Section ...')."""
    return re.sub(r"(?:(?<=\s)|^)#{1,6}\s+", "", text or "").strip()


def clip(text: str, limit: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "…"


def answer_markdown(text: str) -> str:
    """Model answer -> Markdown for st.markdown: citation marks become chips, `$` is not read as math."""
    text = (text or "").replace("$", "\\$")
    return re.sub(r"\[(\d+)\]", r'<span class="cite">\1</span>', text)


def route_badge(route: str) -> str:
    label, _, css = ROUTES.get(route, (route.title(), "", "baseline"))
    return f'<span class="badge badge-{css}"><i></i>{esc(label)}</span>'


def route_explanation(route: str) -> str:
    return ROUTES.get(route, ("", route, ""))[1]


def meter_row(result) -> str:
    items = [("latency", f"{result.latency_s:.1f}s"), ("llm calls", result.llm_calls),
             ("tokens in", f"{result.tokens_in:,}"), ("tokens out", f"{result.tokens_out:,}")]
    cells = "".join(f'<div><b>{esc(v)}</b><span>{esc(k)}</span></div>' for k, v in items)
    return f'<div class="meters">{cells}</div>'


def gauge(score: float, threshold: float, ok: bool) -> str:
    score = max(0.0, min(1.0, float(score)))
    tone = "ok" if ok else "bad"
    return (f'<div class="gauge"><div class="gauge-fill {tone}" style="--w:{score * 100:.0f}%"></div>'
            f'<div class="gauge-tick" style="left:{threshold * 100:.0f}%" title="threshold"></div></div>')


def _step(num: int, title: str, body: str, tone: str = "", cls: str = "", delay: float = 0.0) -> str:
    style = f' style="animation-delay:{delay:.2f}s"' if delay else ""
    return (f'<li class="step {tone} {cls}"{style}><span class="dot">{num}</span>'
            f'<div class="step-main"><h4>{title}</h4>{body}</div></li>')


STAGE_NAME = {"local": "local passages", "rewrite": "rewritten search", "fallback": "fallback passages"}


def timeline(trace: list, running: bool = False, animate: bool = True) -> str:
    """The route taken, one step per trace entry. While running, the last step pulses."""
    steps, num = [], 0
    visible = [t for t in trace if t.get("step") != "answering" or running]
    for position, entry in enumerate(visible):
        kind = entry.get("step")
        last = running and position == len(visible) - 1
        cls = "live" if last else ""
        delay = 0.0 if (running or not animate) else 0.12 * position
        num += 1
        if kind == "retrieve":
            body = f'<p class="q">“{esc(clip(entry.get("query", ""), 140))}”</p>'
            steps.append(_step(num, f'Retrieved {entry.get("n", 0)} passages', body, "", cls, delay))
        elif kind == "evaluate":
            ok = entry.get("adequate")
            verdict = "enough evidence" if ok else "not enough evidence"
            if not entry.get("valid", True):
                verdict = "evaluator output invalid"
            missing = entry.get("missing") or ""
            body = (gauge(entry.get("score", 0), entry.get("threshold", 0.7), bool(ok))
                    + f'<p class="meta"><b>{entry.get("score", 0):.2f}</b> · {esc(entry.get("label", ""))}'
                      f' · {verdict}</p>')
            if missing and not ok:
                body += f'<p class="missing">Missing: {esc(clip(missing, 180))}</p>'
            title = f'Judged the {STAGE_NAME.get(entry.get("stage"), "passages")}'
            steps.append(_step(num, title, body, "pass" if ok else "fail", cls, delay))
        elif kind == "rewrite+retrieve":
            body = f'<p class="q">“{esc(clip(entry.get("query", ""), 160))}”</p>'
            steps.append(_step(num, f'Rewrote the query, retrieved {entry.get("n", 0)}', body, "", cls, delay))
        elif kind == "fallback":
            provider = {"tavily": "Tavily web search", "offline": "offline fallback corpus",
                        "none": "no fallback"}.get(entry.get("provider"), entry.get("provider", ""))
            body = f'<p class="meta">{esc(provider)} · {entry.get("n", 0)} passages</p>'
            if entry.get("error"):
                body += f'<p class="missing">Web search failed, used offline instead: {esc(clip(entry["error"], 120))}</p>'
            steps.append(_step(num, "Went to the fallback source", body, "", cls, delay))
        elif kind == "answering":
            steps.append(_step(num, "Writing the answer", '<p class="meta">waiting for the model…</p>', "", "live", 0))
        elif kind == "generate":
            if entry.get("abstained"):
                steps.append(_step(num, "Model found no supported answer",
                                   '<p class="meta">it replied INSUFFICIENT_EVIDENCE</p>', "fail", cls, delay))
            else:
                steps.append(_step(num, "Answer written", "", "pass", cls, delay))
        elif kind == "abstain":
            steps.append(_step(num, "Declined to answer", '<p class="meta">no source passed the check</p>',
                               "fail", cls, delay))
        else:
            num -= 1
    return f'<ol class="timeline">{"".join(steps)}</ol>'


def passage_card(number: int, hit, cited: bool, delay: float = 0.0) -> str:
    chunk = hit.chunk
    text = tidy_passage(chunk.text)
    page = f" · p.{chunk.page}" if chunk.page else ""
    origin = ORIGIN_LABEL.get(chunk.origin, chunk.origin)
    sim = max(0.0, min(1.0, float(hit.score)))
    short, long = clip(text, 260), " ".join(text.split())
    more = (f'<details><summary>read full passage</summary><p>{esc(long)}</p></details>'
            if len(long) > len(short) else "")
    tag = '<span class="tag tag-cited">cited</span>' if cited else ""
    return (f'<article class="passage {"cited" if cited else ""}" style="animation-delay:{delay:.2f}s">'
            f'<div class="p-num">{number}</div><div class="p-body">'
            f'<header><b>{esc(chunk.title)}</b>{tag}</header>'
            f'<div class="p-src">{esc(chunk.source)}{page} · <span class="tag">{esc(origin)}</span>'
            f'<span class="sim" title="similarity {sim:.2f}"><i style="width:{sim * 100:.0f}%"></i></span>'
            f'<em>{sim:.2f}</em></div>'
            f'<p>{esc(short)}</p>{more}</div></article>')


def passages_html(result) -> str:
    cited = {c["n"] for c in result.citations}
    cards = "".join(passage_card(n, hit, n in cited, 0.06 * n) for n, hit in enumerate(result.passages, 1))
    return f'<div class="passages">{cards}</div>'


def compare_note(baseline, crag) -> str:
    """One factual sentence about how the two systems differed, or '' when they behaved alike."""
    if baseline is None or crag is None:
        return ""
    if baseline.abstained and crag.abstained:
        return "Both systems declined to answer."
    if not baseline.abstained and crag.abstained:
        return ("CRAG declined because no source passed its evidence check; "
                "the baseline answered from the same top passages without checking them.")
    if crag.route in ("rewrite", "fallback") and not crag.abstained:
        how = "rewriting the query" if crag.route == "rewrite" else "going to the fallback source"
        return f"CRAG found its evidence by {how}. The baseline only ever sees the first search."
    if crag.route == "local":
        return "The first search was good enough, so CRAG took the same path as the baseline plus one check."
    return ""


def corpus_rows(chunks) -> str:
    counts: dict = {}
    for chunk in chunks:
        counts[chunk.source] = counts.get(chunk.source, 0) + 1
    rows = "".join(f'<li><span>{esc(clip(name, 34))}</span><b>{n}</b></li>' for name, n in sorted(counts.items()))
    return f'<ul class="corpus">{rows}</ul>'

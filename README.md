# Self-Corrective RAG (CRAG)

Mini project for Prompt Engineering and Optimization for Generative AI (UE24AM343AB5), topic 8:
Self-Corrective RAG with fallback web search and routing.

A baseline RAG pipeline and a corrective pipeline are built over the same corpus so they can be compared.

```
question -> retrieve top-k -> evaluator (JSON verdict + score)
   score >= threshold            -> cited answer                      route: local
   weak                          -> one query rewrite + retrieve      route: rewrite
   still weak                    -> Tavily web search, or the offline
                                    fallback corpus if no key/network route: fallback
   still weak                    -> decline to answer                 route: abstain
```

## Setup

```bash
python -m venv .venv --system-site-packages
```
```bash
.venv\Scripts\python -m pip install -r requirements.txt
```
```bash
copy .env.example .env
```

Put `GEMINI_API_KEY` in `.env` (Google AI Studio). `TAVILY_API_KEY` is optional. Check that
`GEMINI_MODEL` names a model your key can use. If the main model keeps answering 503 "high demand" or timing out,
the call is retried and then sent to `GEMINI_FALLBACK_MODEL` (default `gemini-3.5-flash-lite`; blank disables it).
The index rebuilds itself when the corpus files, chunk settings or `EMBED_MODEL` change.

## Run

```bash
.venv\Scripts\python -m src.cli index
```
```bash
.venv\Scripts\python -m src.cli ask "What are the three actions in CRAG?" --system crag
```
```bash
.venv\Scripts\python -m streamlit run app.py
```
```bash
.venv\Scripts\python -m pytest -q
```

## Evaluation

```bash
.venv\Scripts\python -m evaluation.run_eval --split dev --system both
```

Writes `results/<split>_<system>_rows.csv` (one row per question) and `results/<split>_summary.json`.
Every run is also appended to `logs/runs.jsonl`.

- Fallback uses the offline corpus by default so numbers are reproducible. Add `--web` for Tavily.
- Sweep `--threshold` on the dev split only. Run the test split once, after prompts and threshold are frozen.
- `key_fact_score`, `precision_at_k` and `context_recall` are automatic proxies (substring match on key
  facts, document-level source match). Groundedness and final correctness are not automated: fill the
  `human_correct` and `human_grounded` columns in the CSV by hand.
- Add `--sleep 5` if the free Gemini tier rate-limits you.

## Layout

| Path | Purpose |
|---|---|
| `src/ingest.py`, `src/index.py` | load PDF/TXT/MD, clean, chunk with overlap, embed, FAISS index |
| `src/evaluator.py` | evidence evaluator, JSON validation, bounded retry |
| `src/generate.py` | query rewrite, cited answer, abstention |
| `src/fallback.py` | Tavily search with offline-corpus backup |
| `src/pipeline.py` | `BaselineRAG` and `CRAGPipeline` routing |
| `prompts/v1/` | versioned evaluator, rewrite and answer prompts (copy to `v2/`, set `PROMPT_VERSION`) |
| `evaluation/` | metrics and the comparison script |
| `data/corpus/`, `data/fallback_corpus/` | local and offline fallback documents |
| `data/eval/dev.jsonl`, `test.jsonl` | question sets |
| `app.py`, `src/ui.py`, `assets/style.css`, `.streamlit/config.toml` | Streamlit demo: live route timeline, evidence gauges, cited sources, baseline-vs-CRAG compare |

## Still to do by the team

- The corpus (6 + 3 short notes) and question sets (10 dev, 12 test) are a starter set. Replace or extend
  them with instructor-approved material; the proposal targets 30-50 dev and 50+ test questions.
- Run the evaluation, review the CSVs by hand, pick at least five failure cases.
- Write the 10-page IEEE report with measured numbers and screenshots.

Educational prototype. Not a source for legal, medical, financial or safety decisions.

"""Run the baseline and/or CRAG over a question set and write measured results.

    python -m evaluation.run_eval --split dev --system both
    python -m evaluation.run_eval --split test --system both      (only after prompts and threshold are frozen)

The fallback route uses the offline corpus by default so runs are reproducible. Pass --web for Tavily.
"""
import argparse
import csv
import json
import time
from pathlib import Path

from src.bootstrap import build_systems, log_run
from src.config import ROOT, Settings

from .metrics import context_recall, expected_abstain, key_fact_score, precision_at_k, summarize


def load_questions(split: str) -> list:
    path = ROOT / "data" / "eval" / f"{split}.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def score(item: dict, result) -> dict:
    web = any(hit.chunk.origin == "web" for hit in result.passages)
    retrieved = [hit.chunk.doc_id for hit in result.passages]
    gold = item.get("sources", [])
    facts = 0.0 if result.abstained and item.get("key_facts") else key_fact_score(
        result.answer, item.get("key_facts", []))
    return {
        "id": item["id"], "type": item.get("type", ""), "available": item.get("available", "local"),
        "system": result.system, "route": result.route, "abstained": result.abstained,
        "expected_abstain": expected_abstain(result.system, item.get("available", "local")),
        "key_fact_score": facts,
        "precision_at_k": None if web else precision_at_k(retrieved, gold),
        "context_recall": None if web else context_recall(retrieved, gold),
        "valid_citation": bool(result.citations) and not result.invalid_citations,
        "latency_s": result.latency_s, "llm_calls": result.llm_calls,
        "tokens_in": result.tokens_in, "tokens_out": result.tokens_out,
        "rewritten_query": result.rewritten_query, "fallback_provider": result.fallback_provider,
        "question": item["question"], "reference": item.get("reference", ""), "answer": result.answer,
        "human_correct": "", "human_grounded": "",  # fill in by hand during review
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--system", choices=["baseline", "crag", "both"], default="both")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--web", action="store_true", help="use Tavily for the fallback route")
    parser.add_argument("--sleep", type=float, default=0.0, help="pause between questions (rate limits)")
    args = parser.parse_args()

    settings = Settings()
    settings.use_web = args.web
    if args.threshold is not None:
        settings.threshold = args.threshold
    systems = build_systems(settings)
    names = ["baseline", "crag"] if args.system == "both" else [args.system]
    questions = load_questions(args.split)
    if args.limit:
        questions = questions[:args.limit]

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    summary = {}
    for name in names:
        rows = []
        for number, item in enumerate(questions, start=1):
            try:
                result = systems[name].run(item["question"])
            except RuntimeError as error:  # quota or outage: keep what was measured so far
                print(f"[{name}] stopped at {item['id']}: {str(error)[:200]}")
                break
            log_run(result, settings, {"question_id": item["id"], "split": args.split})
            rows.append(score(item, result))
            print(f"[{name}] {number}/{len(questions)} {item['id']} -> {result.route}")
            time.sleep(args.sleep)
        summary[name] = summarize(rows)
        if not rows:
            continue
        with (out_dir / f"{args.split}_{name}_rows.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    meta = {"split": args.split, "model": settings.gemini_model, "embed_model": settings.embed_model,
            "prompt_version": settings.prompt_version, "top_k": settings.top_k,
            "threshold": settings.threshold, "fallback": "tavily" if args.web else "offline"}
    (out_dir / f"{args.split}_summary.json").write_text(
        json.dumps({"settings": meta, "results": summary}, indent=2), encoding="utf-8")

    print("\n" + json.dumps(meta))
    keys = [key for key in max(summary.values(), key=len) if key != "routes"]
    print(f"\n{'metric':<22}" + "".join(f"{name:>14}" for name in names))
    for key in keys:
        print(f"{key:<22}" + "".join(f"{str(summary[name].get(key)):>14}" for name in names))
    for name in names:
        print(f"routes[{name}]: {summary[name].get('routes', {})}")
    print(f"\nPer-question rows and summary written to {out_dir}")


if __name__ == "__main__":
    main()

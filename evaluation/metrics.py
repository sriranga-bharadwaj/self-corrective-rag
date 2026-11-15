"""Automatic metrics. They are proxies: groundedness and final correctness still need human review."""
import re
from statistics import mean, median


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def key_fact_score(answer: str, key_facts: list) -> float | None:
    """Fraction of reference key facts that appear in the answer (case and punctuation ignored)."""
    if not key_facts:
        return None
    text = norm(answer)
    return sum(1 for fact in key_facts if norm(fact) in text) / len(key_facts)


def precision_at_k(retrieved_docs: list, gold_docs: list) -> float | None:
    """Document-level proxy: share of retrieved passages that come from an annotated source file."""
    if not gold_docs or not retrieved_docs:
        return None
    gold = set(gold_docs)
    return sum(1 for doc in retrieved_docs if doc in gold) / len(retrieved_docs)


def context_recall(retrieved_docs: list, gold_docs: list) -> float | None:
    """Share of annotated source files that appear among the retrieved passages."""
    if not gold_docs:
        return None
    found = set(retrieved_docs)
    return sum(1 for doc in gold_docs if doc in found) / len(gold_docs)


def expected_abstain(system: str, available: str) -> bool:
    """A system should decline when the answer is not in any evidence it can reach."""
    if system == "baseline":
        return available != "local"
    return available == "none"


def percentile(values: list, p: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    position = (len(ordered) - 1) * p
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _avg(values) -> float | None:
    values = [v for v in values if v is not None]
    return round(mean(values), 3) if values else None


def summarize(rows: list) -> dict:
    """Aggregate per-question rows for one system."""
    if not rows:
        return {"n": 0}
    answered = [r for r in rows if not r["abstained"]]
    should_abstain = [r for r in rows if r["expected_abstain"]]
    should_answer = [r for r in rows if not r["expected_abstain"]]
    routes: dict = {}
    for row in rows:
        routes[row["route"]] = routes.get(row["route"], 0) + 1
    latencies = [r["latency_s"] for r in rows]
    return {
        "n": len(rows),
        "key_fact_score": _avg(r["key_fact_score"] for r in rows if r["available"] != "none"),
        "precision_at_k": _avg(r["precision_at_k"] for r in rows),
        "context_recall": _avg(r["context_recall"] for r in rows),
        "citation_coverage": _avg(float(r["valid_citation"]) for r in answered),
        "abstention_accuracy": _avg(float(r["abstained"] == r["expected_abstain"]) for r in rows),
        "correct_abstentions": f"{sum(r['abstained'] for r in should_abstain)}/{len(should_abstain)}",
        "false_abstentions": f"{sum(r['abstained'] for r in should_answer)}/{len(should_answer)}",
        "latency_median_s": round(median(latencies), 3),
        "latency_p95_s": round(percentile(latencies, 0.95), 3),
        "llm_calls_mean": _avg(r["llm_calls"] for r in rows),
        "tokens_in_mean": _avg(r["tokens_in"] for r in rows),
        "tokens_out_mean": _avg(r["tokens_out"] for r in rows),
        "routes": routes,
    }

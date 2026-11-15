"""Evidence evaluator: asks the LLM for a JSON verdict and validates it."""
import json
import re

from .models import Evaluation
from .prompts import fill, format_passages

LABELS = {"sufficient", "uncertain", "insufficient"}
ROUTES = {"answer", "rewrite", "fallback"}


def parse_evaluation(text: str, n_passages: int) -> Evaluation:
    """Raise ValueError unless `text` holds a usable verdict."""
    match = re.search(r"\{.*\}", text or "", flags=re.DOTALL)
    if not match:
        raise ValueError("no JSON object in evaluator output")
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid JSON: {error}") from error
    if not isinstance(data, dict):
        raise ValueError("evaluator output is not a JSON object")

    label = str(data.get("label", "")).strip().lower()
    if label not in LABELS:
        raise ValueError(f"unknown label: {label!r}")
    try:
        score = float(data.get("score"))
    except (TypeError, ValueError) as error:
        raise ValueError("score is not a number") from error
    if not 0.0 <= score <= 1.0:
        raise ValueError(f"score out of range: {score}")

    ids = data.get("supporting_ids") or []
    if not isinstance(ids, list):
        ids = []
    supporting = [i for i in ids if isinstance(i, int) and 1 <= i <= n_passages]

    route = str(data.get("recommended_route", "")).strip().lower()
    if route not in ROUTES:
        route = "answer" if label == "sufficient" else "rewrite"
    return Evaluation(label, score, supporting, str(data.get("missing_info") or ""), route)


def evaluate(llm, template: str, question: str, hits, max_retries: int = 1) -> Evaluation:
    """Bounded retries on bad output, then a safe verdict that never answers from unjudged evidence."""
    if not hits:
        return Evaluation("insufficient", 0.0, missing_info="no passages retrieved",
                          recommended_route="fallback", attempts=0)
    prompt = fill(template, question=question, passages=format_passages(hits))
    error = ""
    for attempt in range(1, max_retries + 2):
        try:
            verdict = parse_evaluation(llm.generate(prompt, json_mode=True).text, len(hits))
            verdict.attempts = attempt
            return verdict
        except ValueError as exc:
            error = str(exc)
    return Evaluation("insufficient", 0.0, missing_info=f"evaluator output invalid: {error}",
                      recommended_route="fallback", valid=False, attempts=max_retries + 1)


def is_adequate(verdict: Evaluation, threshold: float) -> bool:
    return verdict.valid and verdict.label != "insufficient" and verdict.score >= threshold

from evaluation.metrics import (context_recall, expected_abstain, key_fact_score, percentile,
                                precision_at_k, summarize)


def test_key_fact_score_ignores_case_and_punctuation():
    assert key_fact_score("It is Retrieval Augmented Generation.", ["retrieval-augmented generation"]) == 1.0
    assert key_fact_score("thought and action", ["thought", "action", "observation"]) == 2 / 3
    assert key_fact_score("anything", []) is None


def test_retrieval_metrics():
    assert precision_at_k(["a.md", "b.md", "a.md", "c.md"], ["a.md"]) == 0.5
    assert context_recall(["a.md", "c.md"], ["a.md", "b.md"]) == 0.5
    assert precision_at_k(["a.md"], []) is None and context_recall(["a.md"], []) is None


def test_expected_abstain_depends_on_reachable_evidence():
    assert expected_abstain("baseline", "fallback") and not expected_abstain("crag", "fallback")
    assert expected_abstain("crag", "none") and not expected_abstain("baseline", "local")


def test_percentile_interpolates():
    assert percentile([1, 2, 3, 4, 5], 0.5) == 3
    assert round(percentile([1, 2, 3, 4, 5], 0.95), 2) == 4.8


def row(**changes):
    base = {"route": "local", "abstained": False, "expected_abstain": False, "available": "local",
            "key_fact_score": 1.0, "precision_at_k": 0.5, "context_recall": 1.0, "valid_citation": True,
            "latency_s": 1.0, "llm_calls": 2, "tokens_in": 100, "tokens_out": 20}
    base.update(changes)
    return base


def test_summarize():
    rows = [row(), row(key_fact_score=0.0, valid_citation=False, latency_s=3.0),
            row(route="abstain", abstained=True, expected_abstain=True, available="none",
                key_fact_score=None, precision_at_k=None, context_recall=None, valid_citation=False)]
    summary = summarize(rows)
    assert summary["n"] == 3 and summary["key_fact_score"] == 0.5
    assert summary["citation_coverage"] == 0.5  # only over the two answered questions
    assert summary["abstention_accuracy"] == 1.0
    assert summary["correct_abstentions"] == "1/1" and summary["false_abstentions"] == "0/2"
    assert summary["routes"] == {"local": 2, "abstain": 1}
    assert summarize([]) == {"n": 0}

from conftest import make_hits

from src import ui
from src.models import Chunk, Hit
from src.pipeline import CRAGPipeline


def test_markdown_heading_in_a_passage_is_not_rendered_as_a_heading():
    # clean_text flattens a Markdown file, so '# Title' ends up at the start of the passage text.
    assert ui.tidy_passage("# Corrective RAG ## Overview CRAG adds an evaluator") == \
        "Corrective RAG Overview CRAG adds an evaluator"
    card = ui.passage_card(1, Hit(Chunk("c", "d", "T", "t.md", "# Big heading text"), 0.5), cited=False)
    assert "# Big" not in card and "Big heading text" in card


def test_untrusted_text_is_escaped_everywhere():
    evil = '<img src=x onerror=alert(1)>'
    hit = Hit(Chunk("c", "d", evil, evil, evil), 0.5)
    assert "<img" not in ui.passage_card(1, hit, True)
    trace = [{"step": "retrieve", "query": evil, "n": 1},
             {"step": "evaluate", "stage": "local", "label": "x", "score": 0.1, "adequate": False,
              "valid": True, "threshold": 0.7, "missing": evil}]
    assert "<img" not in ui.timeline(trace)


def test_answer_markdown_makes_citation_chips_and_protects_dollar_signs():
    out = ui.answer_markdown("It costs $5 and $10 [1][2].")
    assert '<span class="cite">1</span>' in out and out.count("\$") == 2


def test_gauge_clamps_and_marks_threshold():
    html = ui.gauge(1.7, 0.7, True)
    assert "--w:100%" in html and "left:70%" in html


def test_timeline_covers_a_full_fallback_route(prompts, settings):
    from conftest import FakeFallback, FakeLLM, FakeRetriever, verdict

    replies = [verdict("insufficient", 0.1), "better", verdict("insufficient", 0.2),
               verdict("sufficient", 0.9), "Answer [1]."]
    pipeline = CRAGPipeline(FakeLLM(replies), FakeRetriever(make_hits()),
                            FakeFallback(make_hits(origin="fallback")), prompts, settings)
    result = pipeline.run("q")
    html = ui.timeline(result.trace)
    assert html.count('<li class="step') == 7 and "Went to the fallback source" in html
    assert ui.timeline(result.trace + [{"step": "answering"}], running=True).count("live") >= 1


def test_baseline_abstention_is_shown_as_a_failure_step():
    html = ui.timeline([{"step": "retrieve", "query": "q", "n": 1},
                        {"step": "generate", "route": "baseline", "abstained": True}])
    assert "no supported answer" in html


def test_compare_note_is_factual():
    class R:
        def __init__(self, route, abstained=False):
            self.route, self.abstained = route, abstained

    assert "declined" in ui.compare_note(R("baseline"), R("abstain", True)).lower()
    assert "fallback" in ui.compare_note(R("baseline"), R("fallback"))
    assert ui.compare_note(None, R("local")) == ""

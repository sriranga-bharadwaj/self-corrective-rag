from conftest import FakeFallback, FakeLLM, FakeRetriever, make_hits, verdict

from src.fallback import FallbackSearch
from src.pipeline import BaselineRAG, CRAGPipeline


def crag(replies, prompts, settings, local=None, fallback=None):
    llm = FakeLLM(replies)
    retriever = FakeRetriever(make_hits() if local is None else local)
    pipeline = CRAGPipeline(llm, retriever, fallback, prompts, settings)
    return pipeline, llm, retriever


def test_sufficient_evidence_answers_from_local(prompts, settings):
    pipeline, llm, _ = crag([verdict("sufficient", 0.9), "Answer [1]."], prompts, settings)
    result = pipeline.run("  what   is x? ")
    assert result.route == "local" and not result.abstained
    assert result.llm_calls == 2 and result.tokens_in == 20
    assert result.citations[0]["n"] == 1 and not result.rewritten_query


def test_weak_evidence_is_fixed_by_one_rewrite(prompts, settings):
    replies = [verdict("uncertain", 0.4, missing_info="definition"), "better query",
               verdict("sufficient", 0.85), "Answer [2]."]
    pipeline, _, retriever = crag(replies, prompts, settings, fallback=FakeFallback(make_hits()))
    result = pipeline.run("what is x?")
    assert result.route == "rewrite" and result.rewritten_query == "better query"
    assert retriever.queries == ["what is x?", "better query"]
    assert pipeline.fallback.calls == 0


def test_still_weak_goes_to_fallback(prompts, settings):
    replies = [verdict("insufficient", 0.1), "better query", verdict("insufficient", 0.2),
               verdict("sufficient", 0.9), "Answer [1]."]
    fallback = FakeFallback(make_hits(origin="fallback"), "offline")
    pipeline, _, _ = crag(replies, prompts, settings, fallback=fallback)
    result = pipeline.run("q")
    assert result.route == "fallback" and result.fallback_provider == "offline"
    assert result.citations[0]["origin"] == "fallback"
    assert [e.label for e in result.evaluations] == ["insufficient", "insufficient", "sufficient"]


def test_abstains_when_every_route_is_weak_and_never_generates(prompts, settings):
    replies = [verdict("insufficient", 0.1), "better query", verdict("insufficient", 0.1),
               verdict("uncertain", 0.3)]
    pipeline, llm, retriever = crag(replies, prompts, settings, fallback=FakeFallback(make_hits()))
    result = pipeline.run("q")
    assert result.route == "abstain" and result.abstained and not result.citations
    assert llm.usage["calls"] == 4  # 3 evaluations + 1 rewrite, no answer call
    assert len(retriever.queries) == 2  # retry cap: one rewrite only


def test_no_fallback_configured_abstains(prompts, settings):
    replies = [verdict("insufficient", 0.1), "better query", verdict("insufficient", 0.1)]
    pipeline, _, _ = crag(replies, prompts, settings, fallback=None)
    assert pipeline.run("q").route == "abstain"


def test_invalid_evaluator_output_is_treated_as_weak(prompts, settings):
    replies = ["junk", "junk", "better query", verdict("sufficient", 0.9), "Answer [1]."]
    pipeline, _, _ = crag(replies, prompts, settings)
    result = pipeline.run("q")
    assert result.route == "rewrite" and result.evaluations[0].valid is False


def test_generator_can_still_abstain_after_a_pass(prompts, settings):
    pipeline, _, _ = crag([verdict("sufficient", 0.9), "INSUFFICIENT_EVIDENCE"], prompts, settings)
    result = pipeline.run("q")
    assert result.route == "abstain" and result.abstained


def test_baseline_never_evaluates(prompts, settings):
    llm = FakeLLM(["Answer [1]."])
    result = BaselineRAG(llm, FakeRetriever(make_hits()), prompts, settings).run("q")
    assert result.route == "baseline" and result.llm_calls == 1 and not result.evaluations


def test_fallback_uses_offline_corpus_when_web_fails(monkeypatch):
    def boom(*args, **kwargs):
        raise ConnectionError("no network")

    monkeypatch.setattr("src.fallback.tavily_search", boom)
    search = FallbackSearch(FakeRetriever(make_hits(origin="fallback")), tavily_key="key")
    hits, provider = search.search("q", 2)
    assert provider == "offline" and len(hits) == 2 and "no network" in search.last_error


def test_fallback_skips_web_when_disabled(monkeypatch):
    monkeypatch.setattr("src.fallback.tavily_search", lambda *a, **k: make_hits(origin="web"))
    assert FallbackSearch(FakeRetriever(make_hits()), "key", use_web=True).search("q")[1] == "tavily"
    assert FallbackSearch(FakeRetriever(make_hits()), "key", use_web=False).search("q")[1] == "offline"
    assert FallbackSearch(None, None).search("q") == ([], "none")

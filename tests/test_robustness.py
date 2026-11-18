import json
import warnings

import pytest
from conftest import FakeFallback, FakeLLM, FakeRetriever, HashEmbedder, make_hits, verdict

from src.index import load_or_build
from src.ingest import load_documents
from src.llm import GeminiLLM
from src.pipeline import CRAGPipeline


def test_on_step_reports_every_trace_entry_in_order(prompts, settings):
    replies = [verdict("insufficient", 0.1), "better query", verdict("insufficient", 0.2),
               verdict("sufficient", 0.9), "Answer [1]."]
    pipeline = CRAGPipeline(FakeLLM(replies), FakeRetriever(make_hits()),
                            FakeFallback(make_hits(origin="fallback")), prompts, settings)
    seen = []
    result = pipeline.run("q", on_step=seen.append)
    assert seen == result.trace
    assert [e["step"] for e in seen] == ["retrieve", "evaluate", "rewrite+retrieve", "evaluate",
                                         "fallback", "evaluate", "answering", "generate"]
    json.dumps(result.to_dict())  # the result must stay serialisable for the run log


def test_blank_env_values_fall_back_to_defaults(monkeypatch):
    import importlib

    import src.config as config

    for name in ("GEMINI_MODEL", "CRAG_THRESHOLD", "EMBED_MODEL", "PROMPT_VERSION"):
        monkeypatch.setenv(name, "")
    importlib.reload(config)
    s = config.Settings()
    assert s.gemini_model and s.prompt_version == "v1" and s.threshold == 0.7 and s.embed_model
    monkeypatch.undo()
    importlib.reload(config)


def test_broken_pdf_is_skipped_not_fatal(tmp_path):
    (tmp_path / "ok.md").write_text("some real text", encoding="utf-8")
    (tmp_path / "broken.pdf").write_bytes(b"this is not a pdf")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        docs = load_documents(tmp_path)
    assert [d.source for d in docs] == ["ok.md"]
    assert any("broken.pdf" in str(w.message) for w in caught)


def test_index_rebuilds_when_corpus_changes(tmp_path):
    src, out = tmp_path / "src", tmp_path / "idx"
    src.mkdir()
    (src / "a.md").write_text("alpha beta gamma", encoding="utf-8")
    args = (HashEmbedder(), 50, 10, "local")
    first = load_or_build(src, out, *args)
    assert len(first.chunks) == 1
    (src / "b.md").write_text("delta epsilon zeta", encoding="utf-8")
    second = load_or_build(src, out, *args)
    assert len(second.chunks) == 2  # a stale index would still say 1
    third = load_or_build(src, out, *args)
    assert len(third.chunks) == 2  # unchanged corpus is loaded, not rebuilt


class _Rejected(Exception):
    code = 404


def test_llm_fails_fast_on_unknown_model(monkeypatch):
    pytest.importorskip("google.genai")
    llm = GeminiLLM("no-such-model", api_key="x", max_attempts=3)
    calls = []

    def boom(**kwargs):
        calls.append(1)
        raise _Rejected("models/no-such-model is not found")

    monkeypatch.setattr(llm.client.models, "generate_content", boom)
    with pytest.raises(RuntimeError, match="GEMINI_MODEL"):
        llm.generate("hi")
    assert len(calls) == 1  # no pointless retries


class _Overloaded(Exception):
    code = 503


class _Reply:
    text = "ok"
    usage_metadata = None


def test_llm_switches_to_fallback_model_when_main_is_overloaded(monkeypatch):
    pytest.importorskip("google.genai")
    monkeypatch.setattr("src.llm.time.sleep", lambda s: None)
    llm = GeminiLLM("main", api_key="x", max_attempts=2, fallback_model="backup")
    used = []

    def fake(model, contents, config):
        used.append(model)
        if model == "main":
            raise _Overloaded("high demand")
        return _Reply()

    monkeypatch.setattr(llm.client.models, "generate_content", fake)
    assert llm.generate("hi").text == "ok"
    assert used == ["main", "main", "backup"] and llm.last_model == "backup"


def test_llm_without_fallback_raises_after_retries(monkeypatch):
    pytest.importorskip("google.genai")
    monkeypatch.setattr("src.llm.time.sleep", lambda s: None)
    llm = GeminiLLM("main", api_key="x", max_attempts=2)

    def fake(model, contents, config):
        raise _Overloaded("high demand")

    monkeypatch.setattr(llm.client.models, "generate_content", fake)
    with pytest.raises(RuntimeError, match="failed after 2 attempts"):
        llm.generate("hi")

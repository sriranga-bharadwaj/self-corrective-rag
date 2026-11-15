"""Baseline RAG and the corrective (CRAG) pipeline. Routing is explicit so it can be unit tested."""
import time

from .evaluator import evaluate, is_adequate
from .generate import ABSTAIN_MESSAGE, generate_answer, normalize_query, rewrite_query
from .models import RunResult


class _Meter:
    """Latency and LLM usage for one question."""

    def __init__(self, llm):
        self.llm = llm
        self.start = time.perf_counter()
        self.before = dict(getattr(llm, "usage", {}) or {})

    def stop(self, result: RunResult) -> RunResult:
        after = getattr(self.llm, "usage", {}) or {}
        result.latency_s = round(time.perf_counter() - self.start, 3)
        result.llm_calls = after.get("calls", 0) - self.before.get("calls", 0)
        result.tokens_in = after.get("tokens_in", 0) - self.before.get("tokens_in", 0)
        result.tokens_out = after.get("tokens_out", 0) - self.before.get("tokens_out", 0)
        return result


def _finish(result: RunResult, answer, hits, route: str) -> None:
    result.passages = hits
    result.answer = answer.text
    result.citations = answer.citations
    result.invalid_citations = answer.invalid_citations
    result.abstained = answer.abstained
    result.route = "abstain" if answer.abstained and route != "baseline" else route


class BaselineRAG:
    """Retrieve top-k and answer. No evidence check, no correction."""

    def __init__(self, llm, retriever, prompts: dict, settings):
        self.llm, self.retriever, self.prompts, self.settings = llm, retriever, prompts, settings

    def run(self, question: str) -> RunResult:
        meter = _Meter(self.llm)
        result = RunResult(question, "baseline", "baseline", "", False)
        hits = self.retriever.search(normalize_query(question), self.settings.top_k)
        result.trace.append({"step": "retrieve", "query": question, "n": len(hits)})
        answer = generate_answer(self.llm, self.prompts["answer"], question, hits)
        _finish(result, answer, hits, "baseline")
        return meter.stop(result)


class CRAGPipeline:
    """sufficient -> answer | weak -> one rewrite + retrieve | still weak -> fallback | still weak -> abstain"""

    def __init__(self, llm, retriever, fallback, prompts: dict, settings):
        self.llm, self.retriever, self.fallback = llm, retriever, fallback
        self.prompts, self.settings = prompts, settings

    def _judge(self, result: RunResult, question: str, hits, stage: str) -> bool:
        verdict = evaluate(self.llm, self.prompts["evaluator"], question, hits,
                           self.settings.max_json_retries)
        result.evaluations.append(verdict)
        ok = is_adequate(verdict, self.settings.threshold)
        result.trace.append({"step": "evaluate", "stage": stage, "label": verdict.label,
                             "score": verdict.score, "valid": verdict.valid, "adequate": ok})
        return ok

    def run(self, question: str) -> RunResult:
        s = self.settings
        meter = _Meter(self.llm)
        result = RunResult(question, "crag", "abstain", ABSTAIN_MESSAGE, True)
        query = normalize_query(question)

        hits = self.retriever.search(query, s.top_k)
        result.trace.append({"step": "retrieve", "query": query, "n": len(hits)})
        route = "local" if self._judge(result, question, hits, "local") else ""

        rewrites = 0
        while not route and rewrites < s.max_rewrites:
            rewrites += 1
            query = rewrite_query(self.llm, self.prompts["rewrite"], question,
                                  result.evaluations[-1].missing_info)
            result.rewritten_query = query
            hits = self.retriever.search(query, s.top_k)
            result.trace.append({"step": "rewrite+retrieve", "query": query, "n": len(hits)})
            if self._judge(result, question, hits, "rewrite"):
                route = "rewrite"

        if not route and self.fallback is not None:
            hits, provider = self.fallback.search(query, s.top_k)
            result.fallback_provider = provider
            result.trace.append({"step": "fallback", "provider": provider, "query": query,
                                 "n": len(hits), "error": getattr(self.fallback, "last_error", "")})
            if hits and self._judge(result, question, hits, "fallback"):
                route = "fallback"

        if not route:
            result.passages = hits
            result.trace.append({"step": "abstain"})
            return meter.stop(result)

        answer = generate_answer(self.llm, self.prompts["answer"], question, hits)
        _finish(result, answer, hits, route)
        result.trace.append({"step": "generate", "route": result.route})
        return meter.stop(result)

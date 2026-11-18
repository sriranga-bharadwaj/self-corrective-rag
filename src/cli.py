"""Command line entry point.

    python -m src.cli index
    python -m src.cli ask "What is query rewriting?" --system crag
"""
import argparse
import sys

from .bootstrap import build_indexes, build_systems, log_run
from .config import Settings


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Self-Corrective RAG")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("index", help="(re)build the local and fallback indexes")
    ask = sub.add_parser("ask", help="answer one question")
    ask.add_argument("question")
    ask.add_argument("--system", choices=["baseline", "crag"], default="crag")
    ask.add_argument("--offline", action="store_true", help="never call web search")
    args = parser.parse_args()

    settings = Settings()
    if args.command == "index":
        local, offline = build_indexes(settings, rebuild=True)
        print(f"local index: {len(local.chunks)} chunks")
        print(f"fallback index: {len(offline.chunks) if offline else 0} chunks")
        return

    settings.use_web = not args.offline
    result = build_systems(settings)[args.system].run(args.question)
    log_run(result, settings)
    print(f"\nroute: {result.route}   latency: {result.latency_s}s   "
          f"llm calls: {result.llm_calls}   tokens: {result.tokens_in}+{result.tokens_out}")
    if result.rewritten_query:
        print(f"rewritten query: {result.rewritten_query}")
    for verdict in result.evaluations:
        print(f"evaluator: {verdict.label} ({verdict.score:.2f}) {verdict.missing_info}")
    print(f"\n{result.answer}\n")
    for cite in result.citations:
        page = f", p.{cite['page']}" if cite["page"] else ""
        print(f"[{cite['n']}] {cite['title']} ({cite['source']}{page})")


if __name__ == "__main__":
    main()

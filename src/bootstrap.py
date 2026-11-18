"""Wire the pieces together. Shared by the CLI, the evaluation script and the Streamlit app."""
import json
import os
import time
from pathlib import Path

from .config import Settings
from .fallback import FallbackSearch
from .index import Embedder, build_index, load_or_build
from .ingest import SUPPORTED
from .llm import GeminiLLM
from .pipeline import BaselineRAG, CRAGPipeline
from .prompts import load_prompts


def _has_files(folder: Path) -> bool:
    folder = Path(folder)
    return folder.exists() and any(p.suffix.lower() in SUPPORTED for p in folder.rglob("*"))


def build_indexes(settings: Settings, embedder=None, rebuild: bool = False):
    """Return (local_index, fallback_index_or_None)."""
    embedder = embedder or Embedder(settings.embed_model)
    make = build_index if rebuild else load_or_build
    args = (embedder, settings.chunk_words, settings.chunk_overlap)
    local = make(settings.corpus_dir, settings.index_dir / "local", *args, "local")
    offline = None
    if _has_files(settings.fallback_dir):
        offline = make(settings.fallback_dir, settings.index_dir / "fallback", *args, "fallback")
    return local, offline


def build_systems(settings: Settings, embedder=None, llm=None, rebuild: bool = False) -> dict:
    local, offline = build_indexes(settings, embedder, rebuild)
    llm = llm or GeminiLLM(settings.gemini_model, fallback_model=settings.gemini_fallback_model or None)
    prompts = load_prompts(settings.prompts_dir, settings.prompt_version)
    fallback = FallbackSearch(offline, os.getenv("TAVILY_API_KEY"), settings.use_web)
    return {
        "baseline": BaselineRAG(llm, local, prompts, settings),
        "crag": CRAGPipeline(llm, local, fallback, prompts, settings),
        "local_index": local,
        "fallback": fallback,
        "llm": llm,
    }


def log_run(result, settings: Settings, extra: dict | None = None) -> None:
    """Append one JSON line per answered question for offline analysis."""
    record = result.to_dict()
    record.update({"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": settings.gemini_model,
                   "embed_model": settings.embed_model, "prompt_version": settings.prompt_version,
                   "top_k": settings.top_k, "threshold": settings.threshold})
    record.update(extra or {})
    settings.log_path.parent.mkdir(parents=True, exist_ok=True)
    with settings.log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")

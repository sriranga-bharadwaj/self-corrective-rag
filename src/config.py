"""Central settings. Values come from .env where it makes sense to vary them."""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


@dataclass
class Settings:
    corpus_dir: Path = ROOT / "data" / "corpus"
    fallback_dir: Path = ROOT / "data" / "fallback_corpus"
    index_dir: Path = ROOT / "index"
    prompts_dir: Path = ROOT / "prompts"
    log_path: Path = ROOT / "logs" / "runs.jsonl"

    embed_model: str = os.getenv("EMBED_MODEL") or "sentence-transformers/all-MiniLM-L6-v2"
    gemini_model: str = os.getenv("GEMINI_MODEL") or "gemini-3.5-flash"
    gemini_fallback_model: str = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite")
    prompt_version: str = os.getenv("PROMPT_VERSION") or "v1"

    chunk_words: int = 180
    chunk_overlap: int = 40
    top_k: int = 4

    # Evaluator score at or above this answers from the evidence in hand.
    # Choose it on the dev split only, never on the test split.
    threshold: float = float(os.getenv("CRAG_THRESHOLD") or "0.7")
    max_rewrites: int = 1
    max_json_retries: int = 1

    # False forces the offline fallback corpus even when a Tavily key is set.
    use_web: bool = True

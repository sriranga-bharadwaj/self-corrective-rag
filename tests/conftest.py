import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import Settings  # noqa: E402
from src.llm import LLMResult  # noqa: E402
from src.models import Chunk, Hit  # noqa: E402
from src.prompts import load_prompts  # noqa: E402


class FakeLLM:
    """Returns scripted replies in order and records every prompt."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []
        self.usage = {"calls": 0, "tokens_in": 0, "tokens_out": 0}

    def generate(self, prompt, json_mode=False):
        self.prompts.append(prompt)
        self.usage["calls"] += 1
        self.usage["tokens_in"] += 10
        self.usage["tokens_out"] += 5
        if not self.replies:
            raise AssertionError("FakeLLM ran out of scripted replies")
        return LLMResult(self.replies.pop(0), 10, 5)


class FakeRetriever:
    def __init__(self, hits):
        self.hits = hits
        self.queries = []

    def search(self, query, k=4):
        self.queries.append(query)
        return self.hits[:k]


class FakeFallback:
    def __init__(self, hits, provider="offline"):
        self.hits, self.provider, self.calls, self.last_error = hits, provider, 0, ""

    def search(self, query, k=4):
        self.calls += 1
        return self.hits[:k], self.provider


class HashEmbedder:
    """Deterministic bag-of-words vectors, so index tests need no model download."""

    def encode(self, texts):
        vectors = np.zeros((len(texts), 64), dtype="float32")
        for row, text in enumerate(texts):
            for word in text.lower().split():
                vectors[row, int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1.0
            vectors[row] /= max(np.linalg.norm(vectors[row]), 1e-9)
        return vectors


def make_hits(n=2, origin="local"):
    return [Hit(Chunk(f"c{i}", f"doc{i}.md", f"Doc {i}", f"doc{i}.md", f"passage text {i}", origin=origin),
                0.9 - i * 0.1) for i in range(1, n + 1)]


def verdict(label, score, **extra):
    return json.dumps({"label": label, "score": score, "supporting_ids": [1], "missing_info": "",
                       "recommended_route": "answer", **extra})


@pytest.fixture
def settings():
    return Settings()


@pytest.fixture
def prompts(settings):
    return load_prompts(settings.prompts_dir, "v1")

"""Query rewriting and cited answer generation."""
import re

from .models import Answer
from .prompts import fill, format_passages

ABSTAIN_TOKEN = "INSUFFICIENT_EVIDENCE"
ABSTAIN_MESSAGE = "I could not find enough evidence in the available sources to answer this question."


def normalize_query(question: str) -> str:
    return re.sub(r"\s+", " ", question).strip()


def rewrite_query(llm, template: str, question: str, missing_info: str = "") -> str:
    text = llm.generate(fill(template, question=question, missing_info=missing_info or "unknown")).text
    lines = [line.strip().strip("\"'`") for line in text.splitlines() if line.strip()]
    return lines[0] if lines else question


def generate_answer(llm, template: str, question: str, hits) -> Answer:
    if not hits:
        return Answer(ABSTAIN_MESSAGE, abstained=True)
    text = llm.generate(fill(template, question=question, passages=format_passages(hits))).text
    if not text or ABSTAIN_TOKEN in text:
        return Answer(ABSTAIN_MESSAGE, abstained=True)

    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text)})
    citations, invalid = [], []
    for number in cited:
        if 1 <= number <= len(hits):
            chunk = hits[number - 1].chunk
            citations.append({"n": number, "title": chunk.title, "source": chunk.source,
                              "page": chunk.page, "origin": chunk.origin, "chunk_id": chunk.chunk_id})
        else:
            invalid.append(number)  # the model cited a passage that does not exist
    return Answer(text, citations, False, invalid)

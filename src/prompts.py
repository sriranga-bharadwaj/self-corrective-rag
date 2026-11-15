"""Versioned prompt templates: prompts/<version>/<name>.txt with {placeholders}."""
from pathlib import Path

NAMES = ("evaluator", "rewrite", "answer")


def load_prompts(prompts_dir: Path, version: str) -> dict:
    folder = Path(prompts_dir) / version
    return {name: (folder / f"{name}.txt").read_text(encoding="utf-8") for name in NAMES}


def fill(template: str, **values) -> str:
    # str.format would choke on the JSON braces in the evaluator prompt.
    for key, value in values.items():
        template = template.replace("{" + key + "}", str(value))
    return template


def format_passages(hits) -> str:
    """Number the passages and fence them so the model can tell evidence from instructions."""
    blocks = []
    for number, hit in enumerate(hits, start=1):
        chunk = hit.chunk
        text = chunk.text.replace("<passage", "&lt;passage").replace("</passage", "&lt;/passage")
        blocks.append(f'<passage id="{number}" source="{chunk.source}">\n{text}\n</passage>')
    return "\n".join(blocks)

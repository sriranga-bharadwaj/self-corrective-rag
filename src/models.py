"""Plain data containers shared by every stage of the pipeline."""
from dataclasses import asdict, dataclass, field
from typing import Optional


@dataclass
class Document:
    doc_id: str
    title: str
    source: str
    text: str
    page: Optional[int] = None


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    source: str
    text: str
    page: Optional[int] = None
    origin: str = "local"  # local | fallback | web


@dataclass
class Hit:
    chunk: Chunk
    score: float


@dataclass
class Evaluation:
    label: str  # sufficient | uncertain | insufficient
    score: float
    supporting_ids: list = field(default_factory=list)
    missing_info: str = ""
    recommended_route: str = ""
    valid: bool = True  # False when the evaluator never returned usable JSON
    attempts: int = 1


@dataclass
class Answer:
    text: str
    citations: list = field(default_factory=list)
    abstained: bool = False
    invalid_citations: list = field(default_factory=list)


@dataclass
class RunResult:
    question: str
    system: str  # baseline | crag
    route: str  # baseline | local | rewrite | fallback | abstain
    answer: str
    abstained: bool
    citations: list = field(default_factory=list)
    invalid_citations: list = field(default_factory=list)
    passages: list = field(default_factory=list)  # list[Hit]
    evaluations: list = field(default_factory=list)  # list[Evaluation]
    rewritten_query: str = ""
    fallback_provider: str = ""
    trace: list = field(default_factory=list)
    latency_s: float = 0.0
    llm_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

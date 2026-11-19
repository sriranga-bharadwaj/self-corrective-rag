"""Embeddings plus a FAISS inner-product index over normalised vectors (cosine similarity)."""
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .ingest import SUPPORTED, chunk_documents, load_documents
from .models import Chunk, Hit


class Embedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        try:  # skip the slow Hugging Face network check when the model is already downloaded
            self.model = SentenceTransformer(model_name, local_files_only=True)
        except Exception:
            self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vectors, dtype="float32")


class VectorIndex:
    def __init__(self, embedder, chunks: list[Chunk], vectors: np.ndarray):
        import faiss

        self.embedder = embedder
        self.chunks = chunks
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    @classmethod
    def build(cls, chunks: list[Chunk], embedder) -> "VectorIndex":
        if not chunks:
            raise ValueError("No chunks to index. Add PDF/TXT/MD files to the corpus folder first.")
        return cls(embedder, chunks, embedder.encode([c.text for c in chunks]))

    def save(self, folder: Path) -> None:
        import faiss

        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(folder / "index.faiss"))
        (folder / "chunks.json").write_text(
            json.dumps([asdict(c) for c in self.chunks], ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path, embedder) -> "VectorIndex":
        import faiss

        folder = Path(folder)
        self = cls.__new__(cls)
        self.embedder = embedder
        self.index = faiss.read_index(str(folder / "index.faiss"))
        raw = json.loads((folder / "chunks.json").read_text(encoding="utf-8"))
        self.chunks = [Chunk(**item) for item in raw]
        return self

    def search(self, query: str, k: int = 4) -> list[Hit]:
        k = min(k, len(self.chunks))
        scores, ids = self.index.search(self.embedder.encode([query]), k)
        return [Hit(self.chunks[i], float(s)) for s, i in zip(scores[0], ids[0]) if i >= 0]


def fingerprint(source_dir: Path, embedder, chunk_words: int, overlap: int) -> str:
    """Changes whenever the corpus files, chunking settings or embedding model change."""
    digest = hashlib.sha1()
    digest.update(f"{getattr(embedder, 'model_name', '')}|{chunk_words}|{overlap}".encode())
    folder = Path(source_dir)
    if folder.exists():
        for path in sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED):
            digest.update(str(path.relative_to(folder)).encode())
            digest.update(hashlib.sha1(path.read_bytes()).digest())
    return digest.hexdigest()


def build_index(source_dir: Path, out_dir: Path, embedder, chunk_words: int, overlap: int,
                origin: str) -> VectorIndex:
    chunks = chunk_documents(load_documents(source_dir), chunk_words, overlap, origin)
    index = VectorIndex.build(chunks, embedder)
    index.save(out_dir)
    (Path(out_dir) / "meta.json").write_text(
        json.dumps({"fingerprint": fingerprint(source_dir, embedder, chunk_words, overlap)}), encoding="utf-8")
    return index


def load_or_build(source_dir: Path, out_dir: Path, embedder, chunk_words: int, overlap: int,
                  origin: str) -> VectorIndex:
    meta = Path(out_dir) / "meta.json"
    if (Path(out_dir) / "index.faiss").exists() and meta.exists():
        try:
            saved = json.loads(meta.read_text(encoding="utf-8")).get("fingerprint")
        except (OSError, ValueError):
            saved = None
        if saved == fingerprint(source_dir, embedder, chunk_words, overlap):
            return VectorIndex.load(out_dir, embedder)
    # missing, stale (corpus, chunking or embedding model changed) or unreadable: rebuild
    return build_index(source_dir, out_dir, embedder, chunk_words, overlap, origin)

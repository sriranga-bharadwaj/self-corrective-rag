"""Load PDF/TXT/MD files, clean the text and split it into overlapping chunks."""
import hashlib
import re
from pathlib import Path

from .models import Chunk, Document

SUPPORTED = {".pdf", ".txt", ".md"}


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"-\n(?=\w)", "", text)  # re-join words hyphenated across lines
    return re.sub(r"\s+", " ", text).strip()


def _title(path: Path) -> str:
    return path.stem.replace("_", " ").replace("-", " ").strip().title()


def load_documents(folder: Path) -> list[Document]:
    """One Document per text file, one per page for PDFs."""
    docs: list[Document] = []
    folder = Path(folder)
    if not folder.exists():
        return docs
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED:
            continue
        if path.suffix.lower() == ".pdf":
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            for number, page in enumerate(reader.pages, start=1):
                text = clean_text(page.extract_text() or "")
                if text:
                    docs.append(Document(path.name, _title(path), path.name, text, number))
        else:
            text = clean_text(path.read_text(encoding="utf-8", errors="ignore"))
            if text:
                docs.append(Document(path.name, _title(path), path.name, text))
    return docs


def chunk_documents(docs: list[Document], chunk_words: int = 180, overlap: int = 40,
                    origin: str = "local") -> list[Chunk]:
    """Sliding word window. Exact duplicate chunks are dropped."""
    if overlap >= chunk_words:
        raise ValueError("overlap must be smaller than chunk_words")
    step = chunk_words - overlap
    chunks: list[Chunk] = []
    seen: set[str] = set()
    for doc in docs:
        words = doc.text.split()
        start = 0
        while start < len(words):
            piece = " ".join(words[start:start + chunk_words])
            digest = hashlib.sha1(piece.lower().encode("utf-8")).hexdigest()
            if digest not in seen:
                seen.add(digest)
                page = f"-p{doc.page}" if doc.page else ""
                chunks.append(Chunk(
                    chunk_id=f"{doc.doc_id}{page}-c{start // step}",
                    doc_id=doc.doc_id, title=doc.title, source=doc.source,
                    text=piece, page=doc.page, origin=origin,
                ))
            if start + chunk_words >= len(words):
                break
            start += step
    return chunks

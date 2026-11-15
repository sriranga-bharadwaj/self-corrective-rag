import pytest
from conftest import HashEmbedder

from src.index import VectorIndex, build_index
from src.ingest import chunk_documents, clean_text, load_documents
from src.models import Document


def words(n, prefix="w"):
    return " ".join(f"{prefix}{i}" for i in range(n))


def test_clean_text_collapses_whitespace_and_rejoins_hyphenation():
    assert clean_text("retrie-\nval   is\n\nuseful") == "retrieval is useful"


def test_chunks_overlap_and_cover_the_whole_document():
    chunks = chunk_documents([Document("a.md", "A", "a.md", words(25))], chunk_words=10, overlap=4)
    pieces = [c.text.split() for c in chunks]
    assert pieces[0][-4:] == pieces[1][:4]
    assert pieces[-1][-1] == "w24"
    assert all(len(p) <= 10 for p in pieces)


def test_chunks_keep_metadata_and_drop_duplicates():
    docs = [Document("a.pdf", "A", "a.pdf", "same text here", page=3),
            Document("b.md", "B", "b.md", "same text here")]
    chunks = chunk_documents(docs, 10, 2, origin="fallback")
    assert len(chunks) == 1
    assert (chunks[0].doc_id, chunks[0].page, chunks[0].origin) == ("a.pdf", 3, "fallback")
    assert chunks[0].chunk_id == "a.pdf-p3-c0"


def test_overlap_must_be_smaller_than_chunk():
    with pytest.raises(ValueError):
        chunk_documents([], 10, 10)


def test_load_documents_reads_text_and_skips_other_files(tmp_path):
    (tmp_path / "notes_file.md").write_text("# Title\n\nhello   world", encoding="utf-8")
    (tmp_path / "image.png").write_bytes(b"\x89PNG")
    docs = load_documents(tmp_path)
    assert len(docs) == 1
    assert docs[0].title == "Notes File" and docs[0].text == "# Title hello world"


def test_index_build_save_load_search(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "cats.txt").write_text("cats purr and sleep all day", encoding="utf-8")
    (tmp_path / "src" / "cars.txt").write_text("engines burn fuel to move cars", encoding="utf-8")
    embedder = HashEmbedder()
    build_index(tmp_path / "src", tmp_path / "idx", embedder, 50, 10, "local")
    index = VectorIndex.load(tmp_path / "idx", embedder)
    hits = index.search("why do cats purr", k=5)
    assert len(hits) == 2  # k is capped at the number of chunks
    assert hits[0].chunk.doc_id == "cats.txt"
    assert hits[0].score >= hits[1].score


def test_empty_corpus_gives_a_clear_error():
    with pytest.raises(ValueError, match="No chunks"):
        VectorIndex.build([], HashEmbedder())

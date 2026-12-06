from app.config import get_settings
from app.rag.chunking import chunk_markdown, load_directory
from app.rag.embeddings import HashEmbedder
from app.rag.store import HybridStore

DOC = """# Sample Policy

Intro paragraph.

## Section A

Alpha rules apply here.

## Section B

Beta limits are USD 100.
"""


def test_chunker_splits_on_sections():
    chunks = chunk_markdown(DOC, "sample.md")
    assert [c.section for c in chunks] == ["Overview", "Section A", "Section B"]
    assert all(c.title == "Sample Policy" for c in chunks)
    assert len({c.chunk_id for c in chunks}) == 3


def test_long_sections_are_split():
    body = "\n\n".join(f"Paragraph {i} " + "word " * 60 for i in range(10))
    chunks = chunk_markdown(f"# T\n\n## Long\n\n{body}", "long.md", max_chars=800)
    assert len(chunks) > 1
    assert all(len(c.text) <= 800 + 400 for c in chunks)


def test_hybrid_search_finds_the_right_policy():
    store = HybridStore.build(load_directory(get_settings().policies_dir), HashEmbedder())
    hits = store.search("hotel nightly limit London", top_k=3)
    assert hits[0].chunk.title == "Travel and Expense Reimbursement Policy"
    assert hits[0].chunk.section == "Hotels"


def test_search_with_no_overlap_returns_nothing_relevant():
    store = HybridStore.build(load_directory(get_settings().policies_dir), HashEmbedder())
    assert store.search("zebra xylophone quantum", top_k=3) == []


def test_index_round_trip(tmp_path):
    store = HybridStore.build(load_directory(get_settings().policies_dir), HashEmbedder())
    store.save(tmp_path / "idx")
    loaded = HybridStore.load(tmp_path / "idx", HashEmbedder())
    assert len(loaded.chunks) == len(store.chunks)
    assert loaded.search("parental leave weeks")[0].chunk.section == "Parental leave"

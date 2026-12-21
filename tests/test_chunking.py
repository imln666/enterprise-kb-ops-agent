import pytest

from enterprise_kb_ops_agent.chunking import chunk_text
from enterprise_kb_ops_agent.models import Document


def test_chunk_overlap_and_metadata():
    text = "a" * 1000
    doc = Document(doc_id="d1", source="test.txt", text=text, title="test")
    chunks = chunk_text(doc, chunk_size=600, overlap=80)
    assert len(chunks) == 2
    assert chunks[0].chunk_id == "d1_0_600"
    assert chunks[0].char_start == 0 and chunks[0].char_end == 600
    assert chunks[1].char_start == 520
    assert chunks[1].char_end == 1000
    assert chunks[0].source == 'test.txt'


def test_chunk_empty_doc():
    doc = Document(doc_id="d2", source="empty.txt", text="", title="empty")
    with pytest.raises(ValueError):
        Document(doc_id="d2", source="empty.txt", text="")


def test_chunk_overlap_invalid():
    doc = Document(doc_id="d3", source="x.txt", text="abc")
    with pytest.raises(ValueError):
        chunk_text(doc, chunk_size=10, overlap=10)

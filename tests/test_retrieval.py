import numpy as np

from enterprise_kb_ops_agent.models import Chunk
from enterprise_kb_ops_agent.retrieval import rrf_fuse, HybridRetriever


def make_chunk(i: int) -> Chunk:
    return Chunk(
        chunk_id=f"c{i}",
        doc_id=f"d{i}",
        text=f"关于报销标准的内容 {i}",
        source=f"doc{i}.md",
        char_start=0,
        char_end=10,
    )

def test_rrf_fuse_order():
    fused = rrf_fuse(["a", "b"], ["b", "a"], rrf_k = 60)
    assert set(fused[0][0] for _ in [0]) == {"a", "b"}
    ids = [item[0] for item in fused]
    assert set(ids) == {"a", "b"}

def text_hybrid_search_and_filter():
    retriever = HybridRetriever()
    chunks = [make_chunk(i) for i in range(3)]
    vectors = np.array(
        [[1.0, 0.0], [0.8, 0.2], [0.0, 1.0]],
        dtype=np.float32
    )
    retriever.add(chunks, vectors)
    query_vec = np.array([1.0, 0.0], dtype=np.float32)
    results = retriever.search("报销标准", query_vec, top_k=2)
    assert len(results) == 2
    assert results[0].chunk.chunk_id == "c0"
    filtered = retriever.search("报销", query_vec, top_k=2, source_filter="doc2")
    assert all("doc2" in item.chunk.source for item in filtered)

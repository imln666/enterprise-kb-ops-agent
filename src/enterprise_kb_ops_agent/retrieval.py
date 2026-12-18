from __future__ import annotations

import jieba  # 中文分词
import numpy as np  # 向量计算
from rank_bm25 import BM25Okapi  # 关键词稀疏检索

from .logging_setup import get_logger
from .models import Chunk, RetrievedChunk

logger = get_logger(__name__)


def tokenize(text: str) -> list[str]:
    # jieba 精确分词，去掉空白、转小写，过滤空 token，给 BM25 使用。
    return [token.strip().lower() for token in jieba.lcut(text) if token.strip()]


# RRF（Reciprocal Rank Fusion，倒数排名融合）函数，把向量检索排序、BM25 关键词检索排序融合成一套新分数；`rrf_k` 是 RRF
# 超参，常用 60
def rrf_fuse(
    vector_ranked_ids: list[str], bm25_ranked_ids: list[str], rrf_k: int =
    60,
) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}  # 字典保存每个 chunk_id 的融合总分。
    # 遍历向量排序结果，排名从 1 开始；公式 `1/(k+rank)`，排名越靠前分值越高，累加到该文档。
    for rank, chunk_id in enumerate(vector_ranked_ids, start=1):
        scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)
    # 同样方式叠加 BM25 侧的排名分数。
    for rank, chunk_id in enumerate(bm25_ranked_ids, start=1):
        scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)
    # 按融合分数降序排序，返回 `(chunk_id, rrf_score)` 列表。
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


# 混合检索器类：同时支持向量相似度 + BM25 关键词检索 + RRF 融合。
class HybridRetriever:
    def __init__(self) -> None:
        self._chunks: list[Chunk] = []  # 保存全部文档切片对象
        self._vectors: np.ndarray | None = None  # 所有切片对应的 embedding 向量矩阵
        self._bm25: BM25Okapi | None = None  # BM25 索引实例

    # 新增一批切片和对应向量，追加到检索器。
    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != vectors.shape[0]:
            raise ValueError("chunks 数量与 vectors 行数不一致")
        if vectors.ndim != 2:
            raise ValueError("vectors 必须是二维数组")

        self._chunks.extend(chunks)
        if self._vectors is None:
            self._vectors = vectors.astype(np.float32)
        else:
            self._vectors = np.vstack([self._vectors, vectors.astype(np.float32)])

        tokenized = [tokenize(chunk.text) for chunk in self._chunks]
        self._bm25 = BM25Okapi(tokenized)

    # 检索入口：输入查询文本、查询向量，返回融合后的 `RetrievedChunk` 列表；支持按 source 过滤。
    def search(
        self, query: str, query_vector: np.ndarray, top_k: int = 5,
        rrf_k: int = 60, source_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        if not self._chunks or self._vectors is None or self._bm25 is None:
            return []
        candidate_indices = list(range(len(self._chunks)))  # 候选下标初始是全部切片下标。

        # 如果传了 source_filter，只保留 `source` 字段包含该字符串的切片下标。
        if source_filter:
            candidate_indices = [
                idx for idx in candidate_indices
                if source_filter in self._chunks[idx].source
            ]
            if not candidate_indices:
                return []
        candidate_vectors = self._vectors[candidate_indices]
        query_norm = np.linalg.norm(query_vector)  # 计算向量的**范数**，默认是 L2 范数（欧几里得长度）。
        if query_norm == 0:
            raise ValueError("query_vector 不能是零向量")

        # 每个候选文档向量求模；模为 0 时保护除法，避免除零。
        doc_norms = np.linalg.norm(candidate_vectors, axis=1, keepdims=True)
        doc_norms[doc_norms == 0] = 1.0
        similarities = (candidate_vectors / doc_norms) @ (
                    query_vector / query_norm)  # 矩阵乘得到余弦相似度，等价归一化后点积。

        vector_order = np.argsort(similarities)[
            ::-1
        ]  # argsort 返回从小到大下标，`[::-1]` 翻转得到相似度从高到低顺序。
        vector_top = vector_order[
            : min(len(vector_order), max(top_k * 4, 20))
        ]  # 向量侧先多捞一些候选（top_k 的 4 倍，最少 20 条），给后面融合留空间。
        vector_ids = [self._chunks[candidate_indices[i]].chunk_id for i in
            vector_top]  # 把向量排序得到的候选转成 chunk_id 列表。
        # 查询分词；无有效分词时，全部 BM25 分数置 0。
        query_tokens = tokenize(query)
        bm25_scores = self._bm25.get_scores(query_tokens) if query_tokens else (
            np.zeros(len(self._chunks)))
        candidate_bm25_scores = [(idx, float(bm25_scores[idx])) for idx in
            candidate_indices]  # 只保留过滤后的候选的 `(下标, bm25 分数)`。
        candidate_bm25_scores.sort(
            key=lambda item: item[1],
            reverse=True,
        )  # BM25 分数降序排序。
        bm25_ids = [self._chunks[idx].chunk_id for idx, _ in
            candidate_bm25_scores[:max(top_k * 4, 20)]]

        fused = rrf_fuse(vector_ids, bm25_ids, rrf_k=rrf_k)  # 送入 RRF 融合两个排序列表。
        id_to_chunk = {chunk.chunk_id: chunk for chunk in
            self._chunks}  # chunk_id 到 Chunk 对象的映射字典，方便后续查找。
        # 保存每个候选 id 对应的余弦相似度。
        id_to_vec_score = {
            self._chunks[candidate_indices[i]].chunk_id: float(similarities[i])
            for i in range(len(candidate_indices))
        }
        # 保存每个候选 id 对应的 BM25 分数。
        id_to_bm25 = {
            self._chunks[idx].chunk_id: score for idx, score in candidate_bm25_scores
        }
        results: list[RetrievedChunk] = []
        for chunk_id, fused_score in fused[:top_k]:
            # 取融合排序后的前 top_k 条。
            chunk = id_to_chunk[chunk_id]
            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    similarity=max(0.0, min(1.0, id_to_vec_score.get(chunk_id, 0.0))),
                    bm25_scores=id_to_bm25.get(chunk_id, 0.0),
                    rrf_score=fused_score,
                ),
            )
        return results

from pydantic import BaseModel, Field


# 解析后的整篇文档
class Document(BaseModel):
    doc_id: str = Field(min_length=1)
    source: str = Field(min_length=1)  # 原始路径/URL
    text: str = Field(min_length=1)  # 全文
    title: str | None = None


class Chunk(BaseModel):
    chunk_id: str = Field(min_length=1)  # 全局唯一片段 ID 用 doc_id + 起始位置 生成，引用校验和去重都靠它。
    doc_id: str = Field(min_length=1)  # 所属文档
    text: str = Field(min_length=1)  # 片段正文
    # 展示和过滤元数据
    source: str = Field(min_length=1)
    page: int | None = Field(default=None, ge=1)
    section: str | None = None
    # 在原文中的字符区间，用于前端高亮和引用溯源
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=1)


# 检索结果包装  把不同阶段的分数分开存
class RetrievedChunk(BaseModel):
    chunk: Chunk
    similarity: float | None = Field(default=None, ge=0.0, le=1.0)  # 向量余弦
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


# 给前端/最终答案的引用结构，只含溯源必需字段。
class Citation(BaseModel):
    chunk_id: str
    source: str
    page: int | None = None
    section: str | None = None
    char_start: int
    char_end: int


# 查询请求。source_filter 支持按来源过滤，演示“先过滤再排序”的工程原则。
class RetrieveRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    source_filter: str | None = None


# 同时返回 results 和 citations，前端可渲染引用卡片。
class RetrieveResponse(BaseModel):
    query: str
    results: list[RetrievedChunk]
    citations: list[Citation]


class IngestRequest(BaseModel):
    directory: str = "data/docs"


class IngestResponse(BaseModel):
    documents: int
    chunks: int

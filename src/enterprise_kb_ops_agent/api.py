from __future__ import annotations

from contextlib import asynccontextmanager #导入异步上下文管理器装饰器，用来写 FastAPI 的 `lifespan`（启动 / 关闭回调）。
from functools import lru_cache
from pathlib import Path

# - `FastAPI`：应用实例
# - `Depends`：依赖注入
# - `HTTPException`：抛出 HTTP 错误返回给调用方
from fastapi import FastAPI, Depends, HTTPException

from .chunking import chunk_text
from .config import Settings
from .embeddings import embed_texts
from .logging_setup import get_logger, configure_logging
from .models import (
    IngestResponse,
    IngestRequest,
    RetrieveResponse,
    RetrieveRequest,
    Citation,
)
from .parsers import parse_directory #目录解析函数：遍历目录、读取文件、输出文档对象。
from .reranker import rerank
from .retrieval import HybridRetriever

logger = get_logger(__name__)

@lru_cache(maxsize=1)#缓存 Settings 实例，避免每次请求重复读 .env。
def get_settings() -> Settings:
    settings = Settings()
    configure_logging(settings.log_level)
    return settings

_retriever = HybridRetriever() #全局单例混合检索器实例，进程内共享索引。注意：这个是内存索引，重启服务索引丢失。

def get_retriever() -> HybridRetriever:
    return _retriever

# astAPI 生命周期：
#
# - `yield` 之前 = 服务启动时执行
# - `yield` 是服务运行期
# - `yield` 之后 = 服务关闭时执行
# 这里只打印启动、关闭日志。
@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logger.info("app_startup", model=settings.embed_model, top_k=settings.top_k)
    yield
    logger.info("app_shutdown")

app = FastAPI(title="Enterprise KB Ops Agent", version="0.1.0", lifespan=lifespan) #创建 FastAPI 应用，设置标题、版本、绑定生命周期函数。

#健康检查接口，监控探针用，返回 `ok` 代表服务进程正常跑着。
@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}

# 文档入库接口 `/ingest`：
#
# - 入参 `req`：IngestRequest，里面包含目录路径等参数
# - `settings`：依赖注入拿到缓存好的配置
# - `retriever`：拿到全局混合检索器
# - 返回结构由 `IngestResponse` 约束。
@app.post("/ingest", response_model=IngestResponse)
async def ingest(req: IngestRequest, settings: Settings = Depends(get_settings),
    retriever: HybridRetriever = Depends(get_retriever)) -> IngestResponse:
    directory = Path(req.directory)
    try:
        docs = parse_directory(directory)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc) ) from exc

    all_chunks = []
    for doc in docs:
        all_chunks.extend(
            chunk_text(doc, chunk_size=settings.chunk_size, overlap=settings.chunk_overlap)
        )

    if not all_chunks:
        raise HTTPException(status_code=400, detail="没有可索引的文档或片段")

    vectors  =await embed_texts([chunk.text for chunk in all_chunks], settings) #取出所有切片文本，异步调用 Embedding 接口，得到向量矩阵。
    retriever.add(all_chunks, vectors) #把切片和向量追加进混合检索器，同时内部重建 BM25 索引。
    logger.info("ingest_done", docs = len(docs), chunks = len(all_chunks))
    return IngestResponse(documents=len(docs), chunks = len(all_chunks))

#检索接口 `/retrieve`：接收查询，返回召回结果。
@app.post("/retrieve", response_model=RetrieveResponse)
async def retrieve(req: RetrieveRequest, settings: Settings = Depends(get_settings),
    retriever: HybridRetriever = Depends(get_retriever)) -> RetrieveResponse:
    top_k = req.top_k or settings.top_k #优先使用请求里传入的 `top_k`；没传就用配置默认值。
    # 把用户 query 转成向量，取第一条（只有一句查询）。
    query_vectors = await embed_texts([req.query], settings)
    query_vector = query_vectors[0]
    #调用混合检索：向量 + BM25 + RRF 融合，支持 `source_filter` 过滤来源。
    candidates = retriever.search(query=req.query, query_vector =query_vector,
        top_k=top_k, rrf_k=settings.rrf_k, source_filter=req.source_filter)
    #重排：如果开关打开，对召回候选用重排模型二次打分，提升相关性。
    results = rerank(req.query, candidates, top_k=top_k, enabled=settings.rerank_enabled)
    #从重排后的结果，提取引用元信息，组装 `Citation` 列表，给上层做引用标注。
    citations = [
        Citation(
            chunk_id=item.chunk.chunk_id,
            source = item.chunk.source,
            page=item.chunk.page,
            section=item.chunk.section,
            char_start=item.chunk.char_start,
            char_end=item.chunk.char_end
        ) for  item in  results
    ]
    return RetrieveResponse(query=req.query, results = results, citations=citations)
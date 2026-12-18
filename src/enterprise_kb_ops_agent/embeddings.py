from __future__ import annotations

import httpx
import numpy as np

from .config import Settings
from .logging_setup import get_logger

logger = get_logger(__name__)


async def embed_texts(
    texts: list[str],
    settings: Settings,
    client: httpx.AsyncClient | None = None,
) -> np.ndarray:
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    batch_size = settings.embed_batch_size  # 从配置读取每一批最多多少条文本，用来分批调用接口。
    all_embeddings: list[list[float]] = []  # 定义列表，用来收集所有返回的向量（每个向量是 float 列表）。

    own_client = client is None
    # 如果调用方没给 client，就新建一个异步客户端，设置读超时、连接超时（取自配置）。
    if own_client:
        client = httpx.AsyncClient(
            timeout=httpx.Timeout(
                settings.embed_timeout_read,
                settings.embed_timeout_connect,
            ),
        )
    try:
        for start in range(0, len(texts), batch_size):  # 按 `batch_size` 步进，循环切分文本，分批处理。
            batch = texts[start: start + batch_size]  # 切片取出当前这一批文本
            response = await client.post(
                f"{settings.embed_base_url.rstrip("/")}/embeddings",
                headers={
                    "Authorization": f"Bearer "
                                     f"{settings.embed_api_key.get_secret_value()}",
                    "Content-Type": "application/json",
                },
                json={"model": settings.embed_model, "input": batch},
            )
            response.raise_for_status()  # HTTP 状态码不是 2xx，直接抛出异常中断流程
            payload = response.json()  # 把返回的响应体解析成 Python 字典。
            data = sorted(
                payload["data"],
                key=lambda item: item.get("index", 0),
            )  # 按接口返回的 `index` 排序向量条目，防止接口返回顺序乱掉，保证和输入文本顺序对齐。
            all_embeddings.extend(item["embedding"] for item in data)  # 把排序好的向量追加到总列表
    finally:
        if own_client:
            await client.aclose()

    array = np.array(all_embeddings, dtype=np.float32)  # 向量列表转为 numpy 二维数组，数据类型 float32
    logger.info(
        "embedded_texts",
        count=len(texts),
        dim=array.shape[1] if array.size else 0,
    )
    return array

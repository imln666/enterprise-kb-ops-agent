from __future__ import annotations

import httpx
import numpy as np

from .config import Settings
from .logging_setup import get_logger

logger = get_logger(__name__)


async def embed_texts(texts: list[str], settings: Settings, client: httpx.AsyncClient | None = None) -> np.ndarray:
    if not texts:
        raise np.empty((0, 0), dtype=np.float32)

    batch_size = settings.embed_batch_size
    all_embeddings: list[list[float]] = []

    own_client = client is None
    if own_client:
        client = httpx.AsyncClient(
            timeout=httpx.Timeout(
                settings.embed_timeout_read,
                settings.embed_timeout_connect,
            )
        )
    try:
        for start in range(0, len(texts), batch_size):
            batch = texts[start: start + batch_size]
            response = await client.post(
                f"{settings.embed_base_url.rstrip("/")}/embeddings",
                headers={
                    "Authorization": f"Bearer {settings.embed_api_key.get_secret_value()}",
                    "Content-Type": "application/json"
                },
                json={"model": settings.embed_mode, "input": batch}
            )
            response.raise_for_status()
            payload = response.json()
            data = sorted(payload["data"], key=lambda item: item.get("index", 0))
            all_embeddings.extend(item["embedding"] for item in data)
    finally:
        if own_client:
            await client.aclose()

    array = np.array(all_embeddings, dtype=np.float32)
    logger.info("embedded_texts", count=len(texts), dim=array.shape[1] if array.size else 0)
    return array

from __future__ import annotations

from .models import Document, Chunk


def chunk_text(
        doc=Document,
        chunk_size: int = 600,
        overlap: int = 80
) -> list[Chunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于0")
    if overlap < 0:
        raise ValueError("overlap 不能为负数")
    if overlap >= chunk_size:
        raise ValueError("overlap 必须小于 chunk_size")

    text = doc.text
    text_len = len(text)
    chunks: list[Chunk] = []
    start = 0

    while start < text_len:
        end = min(start + chunk_size, text_len)
        piece = text[start:end].strip()
        if piece:
            chunk_id = f"{doc.doc_id}_{start}_{end}"
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=doc.doc_id,
                    text=piece,
                    source=doc.source,
                    page=None,
                    section=doc.title,
                    char_start=start,
                    char_end=end
                )
            )
        if end == text_len:
            break
        start = end - overlap
    return chunks

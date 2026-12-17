from __future__ import annotations

import hashlib
from pathlib import Path

from .logging_setup import get_logger
from .models import Document

logger = get_logger(__name__)
SUPPORTED_SUFFIXES = {".txt", ".md", ".markdown"}


def make_doc_id(source: str, text: str) -> str:
    # 对“来源 + 内容”算 SHA-256，取前 12 位生成 doc_id。为什么用内容哈希：内容相同、来源相同则 ID 稳定，重复索引不会产生重复 ID。
    digest = hashlib.sha256(f"{source}\n{text}".encode("utf-8")).hexdigest()
    return f"doc_{digest[:12]}"


def parse_text_file(path: Path) -> Document:
    raw = path.read_text(encoding="utf-8")  # pathlib.Path 一行读文本，显式 UTF-8 避免编码差异。
    text = raw.strip()
    if not text:
        raise ValueError(f"文件内容为空：{path}")
    source = path.as_posix()  # 把路径转成 / 分隔字符串，跨平台存储一致。
    doc_id = make_doc_id(source, text)
    title = path.stem  # 文件名去掉后缀，作标题。
    logger.info("parsed_text_file", source=source, doc_id=doc_id, chars=len(text))
    return Document(doc_id=doc_id, source=source, text=text, title=title)


def parse_directory(directory: Path) -> list[Document]:
    if not directory.exists() or not directory.is_dir():
        raise ValueError(f"目录不存在或者不是目录：{directory}")
    docs: list[Document] = []
    # 递归遍历所有文件。sorted(...) 保证顺序稳定。 `.rglob("*")`：**递归遍历**该目录下所有条目（文件 + 子目录），`*` 匹配一切；等价于 `glob("**/*")`
    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            logger.warning("unsupported_file_skipped", path=path.as_posix())
            continue
        try:
            docs.append(parse_text_file(path))
        except Exception as exc:
            logger.error("parse_failed", path=path.as_posix(), error=str(exc))
    return docs

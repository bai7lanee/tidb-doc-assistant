"""向量索引：Chroma 本地持久化。"""

import json
import shutil
import subprocess
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings

from .config import Settings


def make_embeddings(settings: Settings) -> Embeddings:
    if not settings.embed_key:
        raise RuntimeError("未配置 API Key：请复制 .env.example 为 .env 并填写 LLM_API_KEY")
    return OpenAIEmbeddings(
        model=settings.embed_model,
        base_url=settings.embed_base_url,
        api_key=settings.embed_key,
        chunk_size=settings.embed_batch_size,
        max_retries=8,  # 并发检索时容易触发限流（429），客户端会按指数退避自动重试
        # 非 OpenAI 的服务不认 tiktoken 切出来的 token 数组，必须直接发原文
        check_embedding_ctx_length=False,
    )


def open_store(settings: Settings, embeddings: Embeddings) -> Chroma:
    return Chroma(
        collection_name=settings.collection,
        embedding_function=embeddings,
        persist_directory=str(settings.index_dir),
    )


def build_index(
    chunks: list[Document],
    settings: Settings,
    embeddings: Embeddings,
    on_progress: Callable[[int, int], None] | None = None,
    batch: int = 200,
) -> Chroma:
    """全量重建索引。"""
    if settings.index_dir.exists():
        shutil.rmtree(settings.index_dir)
    store = open_store(settings, embeddings)
    for start in range(0, len(chunks), batch):
        part = chunks[start : start + batch]
        store.add_documents(part, ids=[c.metadata["chunk_id"] for c in part])
        if on_progress:
            on_progress(min(start + batch, len(chunks)), len(chunks))
    return store


# ---- 版本记录 ----
# 索引和评测集都要知道自己是用哪个版本的文档建的，否则 `tidb-rag fetch` 拉了新文档后，
# 旧索引、旧评测集和新文档混在一起，结果会悄悄失真。


def docs_version(settings: Settings) -> dict:
    """当前本地文档对应的 git 提交。"""
    out = subprocess.run(
        ["git", "-C", str(settings.docs_dir), "log", "-1", "--format=%H %cI"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    return {"repo": settings.docs_repo, "commit": out[0], "commit_date": out[1]}


def _index_meta_path(settings: Settings) -> Path:
    return settings.index_dir.parent / "meta.json"  # 不放在 chroma 目录里，因为重建向量索引会清空那个目录


def read_index_meta(settings: Settings) -> dict:
    path = _index_meta_path(settings)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def record_index_build(settings: Settings, kind: str, documents: int, chunks: int) -> None:
    """kind 是 vector 或 bm25。两者可以分开重建，所以分开记录。"""
    meta = read_index_meta(settings)
    meta[kind] = {
        "docs": docs_version(settings),
        "documents": documents,
        "chunks": chunks,
        "built": datetime.now().isoformat(timespec="seconds"),
    }
    path = _index_meta_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

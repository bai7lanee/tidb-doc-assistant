"""检索器：向量检索、BM25 关键词检索，以及把两者融合的混合检索。

向量检索擅长“意思相近”，BM25 擅长“字面一致”（报错码、配置项名、SQL 关键字）。
两者各取一批候选，再用 RRF 按排名融合。
"""

import logging
import pickle
import re
import time
from pathlib import Path
from typing import Any

import httpx
import jieba
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from rank_bm25 import BM25Okapi

from .config import Settings
from .index import make_embeddings, open_store

jieba.setLogLevel(logging.WARNING)
_HAS_WORD_CHAR = re.compile(r"[^\W_]")  # 至少含一个字母、数字或汉字；单独的下划线不算


def tokenize(text: str) -> list[str]:
    """中文用 jieba 分词，英文和数字统一小写；丢掉纯标点和空白。"""
    return [t for t in jieba.lcut(text.lower()) if _HAS_WORD_CHAR.search(t)]


class BM25Index:
    """BM25 索引：保存全部切片和它们的词频统计。"""

    def __init__(self, chunks: list[Document]):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.page_content) for c in chunks])

    def search(self, query: str, k: int) -> list[Document]:
        scores = self.bm25.get_scores(tokenize(query))
        top = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:k]
        return [self.chunks[i] for i in top if scores[i] > 0]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: Path) -> "BM25Index":
        with path.open("rb") as f:
            return pickle.load(f)


class BM25Retriever(BaseRetriever):
    index: Any
    k: int = 5

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        return self.index.search(query, self.k)


def rrf_fuse(rankings: list[list[Document]], k: int, rrf_k: int = 60) -> list[Document]:
    """RRF（倒数排名融合）：每个切片的得分 = 它在各路结果中 1 / (rrf_k + 排名) 之和。

    只用排名、不用原始分数，因为向量相似度和 BM25 分数的量纲不同，没法直接相加。
    rrf_k 取 60 是原论文的经验值，作用是压低头部名次之间的差距。
    """
    scores: dict[str, float] = {}
    docs: dict[str, Document] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, 1):
            cid = doc.metadata["chunk_id"]
            scores[cid] = scores.get(cid, 0.0) + 1 / (rrf_k + rank)
            docs.setdefault(cid, doc)
    return [docs[cid] for cid in sorted(scores, key=scores.__getitem__, reverse=True)[:k]]


class HybridRetriever(BaseRetriever):
    retrievers: list[BaseRetriever]
    k: int = 5

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        return rrf_fuse([r.invoke(query) for r in self.retrievers], self.k)


MODES = ("vector", "bm25", "hybrid")


def make_retriever(
    settings: Settings, mode: str | None = None, rerank_model: str | None = None, route: bool | None = None
) -> BaseRetriever:
    """rerank_model 为 None 时用配置里的 RERANK_MODEL，为空字符串时不重排序；route 为 None 时用配置里的 ROUTE。"""
    route = settings.route if route is None else route
    if route:
        from .chain import make_llm
        from .routing import RoutedRetriever, make_planner

        return RoutedRetriever(
            planner=make_planner(make_llm(settings)),
            single=make_retriever(settings, mode, rerank_model, route=False),
            per_query=make_retriever(
                settings.model_copy(update={"top_k": settings.route_per_query}), mode, rerank_model, route=False
            ),
            max_chunks=settings.route_max_chunks,
        )
    mode = mode or settings.retriever_mode
    if mode not in MODES:
        raise RuntimeError(f"未知的检索模式 {mode}，可选：{', '.join(MODES)}")
    rerank_model = settings.rerank_model if rerank_model is None else rerank_model
    if rerank_model:
        # 先按原方式取更多候选，再交给重排序模型挑 top_k
        base = make_retriever(
            settings.model_copy(update={"top_k": settings.rerank_candidates}), mode, rerank_model="", route=False
        )
        return RerankRetriever(base=base, model=rerank_model, api_key=settings.embed_key, k=settings.top_k)

    # 混合模式下每一路多取一些候选（fetch_k），融合后再截到 top_k
    each_k = settings.fetch_k if mode == "hybrid" else settings.top_k
    parts: list[BaseRetriever] = []
    if mode in ("vector", "hybrid"):
        store = open_store(settings, make_embeddings(settings))
        parts.append(store.as_retriever(search_kwargs={"k": each_k}))
    if mode in ("bm25", "hybrid"):
        if not settings.bm25_path.exists():
            raise RuntimeError("还没有 BM25 索引，请先运行 `tidb-rag index --bm25-only`")
        parts.append(BM25Retriever(index=BM25Index.load(settings.bm25_path), k=each_k))

    return parts[0] if len(parts) == 1 else HybridRetriever(retrievers=parts, k=settings.top_k)


# ---- 重排序 ----
# 向量和 BM25 都是“双塔”：问题和文档各自编码后比相似度，快但粗。
# 重排序模型把问题和每个候选切片拼在一起逐对打分（交叉编码），更准但更慢，所以只用来给少量候选重新排序：
# 先用混合检索取 rerank_candidates 条候选，再由重排序模型挑出最相关的 top_k 条。

RERANK_URL = "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"


class RerankRetriever(BaseRetriever):
    base: BaseRetriever
    model: str
    api_key: str
    k: int = 5
    max_chars: int = 2000  # 单个候选送去打分的最大长度，切片本身一般不超过 1100 字

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        docs = self.base.invoke(query)
        if len(docs) <= 1:
            return docs
        order = self._rank(query, [d.page_content[: self.max_chars] for d in docs])
        return [docs[i] for i in order[: self.k]]

    def _rank(self, query: str, texts: list[str]) -> list[int]:
        payload = {
            "model": self.model,
            "input": {"query": query, "documents": texts},
            "parameters": {"return_documents": False, "top_n": len(texts)},
        }
        for attempt in range(6):
            resp = httpx.post(RERANK_URL, headers={"Authorization": f"Bearer {self.api_key}"}, json=payload, timeout=60)
            if resp.status_code == 429:  # 限流：指数退避后重试
                time.sleep(2 ** attempt)
                continue
            resp.raise_for_status()
            results = resp.json()["output"]["results"]
            return [r["index"] for r in sorted(results, key=lambda r: r["relevance_score"], reverse=True)]
        raise RuntimeError("重排序接口连续被限流，已放弃")

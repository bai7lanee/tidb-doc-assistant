"""用假的向量模型和对话模型跑通整条链路，不需要 API Key。"""

from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import FakeListChatModel

from tidb_rag.chain import build_chain
from tidb_rag.config import Settings
from tidb_rag.index import build_index
from tidb_rag.loader import load_documents
from tidb_rag.splitter import split_documents

DOC = """---
title: AUTO_RANDOM
summary: 介绍 AUTO_RANDOM 列属性。
---

# AUTO_RANDOM <span class="version-mark">从 v3.1.0 版本开始引入</span>

## 使用场景

用于避免连续 ID 造成的写热点问题。

## 使用限制

该属性必须指定在主键列上。
"""


def make_settings(tmp_path) -> Settings:
    docs_dir = tmp_path / "docs"
    (docs_dir / "releases").mkdir(parents=True)
    (docs_dir / "auto-random.md").write_text(DOC, encoding="utf-8")
    (docs_dir / "TOC.md").write_text("# 目录", encoding="utf-8")
    (docs_dir / ".github").mkdir()
    (docs_dir / ".github" / "pull_request_template.md").write_text("# PR 模板", encoding="utf-8")
    (docs_dir / "releases" / "release-8.0.md").write_text("# 发版说明", encoding="utf-8")
    return Settings(
        _env_file=None,
        docs_dir=docs_dir,
        index_dir=tmp_path / "index",
        exclude_globs=("releases/**", "TOC*.md"),  # 显式指定，测的是排除机制本身
    )


def test_load_skips_excluded_and_parses_front_matter(tmp_path):
    docs = load_documents(make_settings(tmp_path))
    assert [d.metadata["source"] for d in docs] == ["auto-random.md"]
    assert docs[0].metadata["title"] == "AUTO_RANDOM"
    assert docs[0].metadata["url"].endswith("/auto-random")
    assert "<span" not in docs[0].page_content and "title:" not in docs[0].page_content


def test_split_keeps_header_path(tmp_path):
    s = make_settings(tmp_path)
    chunks = split_documents(load_documents(s), s)
    assert [c.metadata["section"].split(" > ")[-1] for c in chunks] == ["使用场景", "使用限制"]
    assert chunks[0].page_content.startswith("【AUTO_RANDOM】")
    assert len({c.metadata["chunk_id"] for c in chunks}) == len(chunks)


def test_index_and_chain_end_to_end(tmp_path):
    s = make_settings(tmp_path)
    chunks = split_documents(load_documents(s), s)
    store = build_index(chunks, s, DeterministicFakeEmbedding(size=32))
    chain = build_chain(store.as_retriever(search_kwargs={"k": 2}), FakeListChatModel(responses=["假答案 [1]"]))

    result = chain.invoke({"question": "AUTO_RANDOM 有什么限制？"})

    assert result["answer"] == "假答案 [1]"
    assert len(result["docs"]) == 2
    assert all(d.metadata["source"] == "auto-random.md" for d in result["docs"])


def test_bm25_finds_exact_term_and_hybrid_fuses_by_rank(tmp_path):
    from langchain_core.documents import Document

    from tidb_rag.retrieval import BM25Index, rrf_fuse, tokenize

    assert tokenize("设置 TiDB_Enable 变量。") == ["设置", "tidb", "enable", "变量"]

    def doc(cid, text):
        return Document(page_content=text, metadata={"chunk_id": cid})

    a, b, c = doc("a", "错误码 9005 表示 Region 不可用"), doc("b", "如何备份集群数据"), doc("c", "向量搜索的距离函数")
    assert [d.metadata["chunk_id"] for d in BM25Index([a, b, c]).search("9005 是什么错误", k=2)] == ["a"]

    # b 在两路里都靠前（第 2 和第 1），应当排到只在一路里排第 1 的 a 前面
    fused = rrf_fuse([[a, b], [b, c]], k=3)
    assert [d.metadata["chunk_id"] for d in fused] == ["b", "a", "c"]


def test_rerank_retriever_reorders_candidates(monkeypatch):
    from langchain_core.documents import Document
    from langchain_core.retrievers import BaseRetriever

    from tidb_rag.retrieval import RerankRetriever

    class Fixed(BaseRetriever):
        def _get_relevant_documents(self, query, *, run_manager):
            return [Document(page_content=t, metadata={"chunk_id": t}) for t in ("a", "b", "c")]

    # 假装重排序模型认为 c 最相关、a 最不相关
    monkeypatch.setattr(RerankRetriever, "_rank", lambda self, q, texts: [2, 1, 0])
    r = RerankRetriever(base=Fixed(), model="m", api_key="k", k=2)
    assert [d.page_content for d in r.invoke("q")] == ["c", "b"]

import os

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from tidb_rag.cache import CachedEmbeddings, DictKV, _pack, _unpack
from tidb_rag.db import chunk_hash, plan_sync


class CountingEmbeddings(Embeddings):
    """记录被真正调用了几次的假向量模型。"""

    def __init__(self):
        self.calls: list[list[str]] = []

    def embed_documents(self, texts):
        self.calls.append(list(texts))
        return [[len(t) / 3, 0.1 + i, 1 / 7] for i, t in enumerate(texts)]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def test_vectors_round_trip_bit_for_bit():
    v = [0.1, 1 / 3, -2.5e-12, 123456.789]
    assert _unpack(_pack(v)) == v


def test_cache_hits_skip_the_api_and_return_identical_vectors():
    inner = CountingEmbeddings()
    cached = CachedEmbeddings(inner, DictKV(), "m")

    first = cached.embed_documents(["甲", "乙", "甲"])
    assert inner.calls == [["甲", "乙"]]  # 同一批里的重复文本只算一次
    assert first[0] == first[2]

    second = cached.embed_documents(["乙", "丙"])
    assert inner.calls[-1] == ["丙"]  # 乙命中缓存
    assert second[0] == first[1]
    assert cached.embed_query("甲") == first[0] and len(inner.calls) == 2


def test_cache_key_includes_model():
    kv, inner = DictKV(), CountingEmbeddings()
    CachedEmbeddings(inner, kv, "model-a").embed_documents(["同一段文本"])
    CachedEmbeddings(inner, kv, "model-b").embed_documents(["同一段文本"])
    assert len(inner.calls) == 2  # 换了模型不能复用旧向量


def test_plan_sync_finds_new_changed_and_removed_chunks():
    known = {"a#0": "h1", "a#1": "h2", "b#0": "h3"}
    current = {"a#0": "h1", "a#1": "h2-new", "c#0": "h4"}
    upserts, deletes, unchanged = plan_sync(current, known)
    assert sorted(upserts) == ["a#1", "c#0"] and deletes == ["b#0"] and unchanged == 1


def test_chunk_hash_covers_metadata():
    a = Document(page_content="正文", metadata={"chunk_id": "x#0", "title": "旧标题"})
    b = Document(page_content="正文", metadata={"chunk_id": "x#0", "title": "新标题"})
    assert chunk_hash(a) != chunk_hash(b)


@pytest.mark.skipif(not os.environ.get("TIDB_RAG_TEST_MYSQL"), reason="设置 TIDB_RAG_TEST_MYSQL=1 才连真实的 MySQL")
def test_mysql_eval_run_round_trip():
    from tidb_rag.config import get_settings
    from tidb_rag.db import Database

    db = Database(get_settings().mysql_url)
    db.init_schema()
    results = [{"id": "t-1", "type": "simple", "correct": 1, "hit": 1.0, "recall": 1.0, "mrr": 0.5,
                "evidence_recall": 1.0, "retrieved_sources": ["a.md"], "answer": "答", "judge_reason": "对"}]
    run_id = db.save_eval_run("test", "pytest-run", {"split": "dev", "top_k": 8}, {"all": {"n": 1, "correct": 1.0}}, results)
    run_id2 = db.save_eval_run("test", "pytest-run", {"split": "dev"}, {"all": {"n": 1}}, results)  # 同名覆盖
    _, rows = db.query("SELECT COUNT(*) FROM eval_runs WHERE testset='test' AND name='pytest-run'")
    _, gone = db.query("SELECT COUNT(*) FROM eval_results WHERE run_id=%s", (run_id,))
    assert rows[0][0] == 1 and gone[0][0] == 0 and run_id2 != run_id
    db.query("DELETE FROM eval_runs WHERE testset='test'")

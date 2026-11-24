"""检索服务 /search：用假检索器测试，不需要 API Key，也不需要真的索引。"""

from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from tidb_rag.server import app, get_retriever


class FakeRetriever(BaseRetriever):
    """不管问什么，都返回事先准备好的 docs。"""

    docs: list[Document]

    def _get_relevant_documents(self, query, *, run_manager):
        return self.docs


def client_with(docs: list[Document]) -> TestClient:
    app.dependency_overrides[get_retriever] = lambda: FakeRetriever(docs=docs)
    return TestClient(app)


def teardown_function():
    app.dependency_overrides.clear()


def test_health():
    assert TestClient(app).get("/health").json() == {"status": "ok"}


def test_search_returns_chunks_with_source():
    docs = [
        Document(page_content="该属性必须指定在主键列上。", metadata={"source": "auto-random.md"}),
        Document(page_content="用于避免写热点。", metadata={"source": "auto-random.md#使用场景"}),
    ]
    resp = client_with(docs).post("/search", json={"query": "AUTO_RANDOM 有哪些限制"})
    assert resp.status_code == 200
    assert resp.json() == {
        "chunks": [
            {"source": "auto-random.md", "content": "该属性必须指定在主键列上。"},
            {"source": "auto-random.md#使用场景", "content": "用于避免写热点。"},
        ]
    }


def test_missing_source_does_not_crash():
    resp = client_with([Document(page_content="没有出处的片段")]).post("/search", json={"query": "x"})
    assert resp.status_code == 200
    assert resp.json()["chunks"] == [{"source": "", "content": "没有出处的片段"}]


def test_no_results_is_empty_list():
    resp = client_with([]).post("/search", json={"query": "完全不相关的问题"})
    assert resp.status_code == 200
    assert resp.json() == {"chunks": []}


def test_empty_query_rejected():
    resp = client_with([]).post("/search", json={"query": ""})
    assert resp.status_code == 422

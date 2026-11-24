"""给 Agent 用的检索服务（"外卖窗口"）：只检索、不生成答案。

Agent 那边的 rag 工具会用 HTTP 请求 POST /search，拿到原文片段和出处，
由 Agent 自己的 LLM 来写答案和引用。

启动（先 conda activate tidb-rag，在项目根目录执行）：
    uvicorn tidb_rag.server:app --port 8001
"""

from functools import lru_cache

from fastapi import Depends, FastAPI
from langchain_core.retrievers import BaseRetriever
from pydantic import BaseModel, Field

from .config import get_settings
from .retrieval import make_retriever

app = FastAPI(title="TiDB 文档检索服务")


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, description="检索用的问题或关键词")


class Chunk(BaseModel):
    source: str    # 出处：文档路径
    content: str   # 原文片段


class SearchResponse(BaseModel):
    chunks: list[Chunk]


@lru_cache
def get_retriever() -> BaseRetriever:
    """建检索器要加载 BM25 索引、打开 Chroma，比较慢，所以只建一次（lru_cache）。

    route=False：Agent 自己会拆问题，这里不用再让 RAG 拆一遍。
    写成依赖（Depends）是为了测试时能换成假的检索器，和 D1 的 get_llm 一个道理。
    """
    return make_retriever(get_settings(), route=False)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest, retriever: BaseRetriever = Depends(get_retriever)) -> SearchResponse:
    """TODO：用 retriever 检索 req.query，把每个 Document 变成一个 Chunk。

    - 检索：retriever.invoke(问题)，返回 list[Document]
    - Document 的原文在 .page_content，出处在 .metadata["source"]
      （有的 Document 可能没有 source，别让它报错，没有就用空字符串）
    - 一条都没检索到时，返回空列表，不要报错

    思考：这个函数为什么用普通的 def，而不是 async def？（提示：D3 第 2 步）
    写完后删掉下面这行 raise。
    """
    chunks = []
    docs = retriever.invoke(req.query)
    for doc in docs:
        chunks.append(
            Chunk(
                source=doc.metadata.get("source", ""),
                content=doc.page_content
            )
        )
    return SearchResponse(chunks=chunks)
"""问题复杂度路由：先判断问题复杂不复杂，复杂的拆成子问题分别检索。

为什么需要：重排序按“整个问题”挑最相关的切片。问题同时问了两件事（例如对比 A 和 B、先做 X 再做 Y）时，
挑出来的 5 条往往都集中在其中一件上，另一件的依据被挤掉。跨文档题的证据召回因此一直上不去。

流程：
1. 规划：让模型判断问题类型，复杂问题拆成 2 到 4 个可以独立检索的子问题。
   - simple：只问一件事，按原来的方式检索（混合检索取候选，重排序挑 top_k）。
   - complex：问了几件事，或者是带背景描述的长问题。每个子问题各自检索、各自重排序取 per_query 条，
     再加上原问题自己检索的结果，轮流合并去重，最多 max_chunks 条。
2. 生成答案时仍然用原问题，只是给模型的依据变多、覆盖面更全。

复杂问题拿到的依据比简单问题多。为了判断提升来自“拆分”还是仅仅来自“依据更多”，
评测时要和“不拆分、直接把 top_k 调到同样大”的对照组比较。

实测结论（2026-11-17，开发集 495 道，每个配置跑两遍）：
- 路由判断本身是合理的：跨文档题 87%、真实问题 76% 被判为复杂，关键词题只有 2%。
- 但在重排序之后，拆分带来的提升几乎全部来自“依据变多”。不拆分、直接取 8 条依据，
  答案正确率 0.892；路由加 8 条为 0.888，两遍一致变好 4 题、变差 7 题，没有显著差别。
- 路由多一次规划调用，检索延迟中位数从 0.6s 增加到 2.7s，端到端从 3.3s 增加到 5.7s。
项目决定默认开启（ROUTE=true），为后续按复杂度分流（例如复杂问题换更强的模型、做多步推理）保留入口；
需要低延迟时可设 ROUTE=false，或用 `--route off` 做对比。
"""

from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from pydantic import PrivateAttr

PLAN_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "你负责为 TiDB 文档检索系统规划检索方式。判断用户问题的类型：\n"
            "- simple：只问一件事，一次检索就能找到答案。例如某个配置项的默认值、某个语句怎么用、某个报错怎么处理。\n"
            "- complex：需要分别查找几处信息才能答全。例如同时问了两三件不同的事；对比两个功能或组件；"
            "先做 A 再做 B 的多步操作；或者是夹带大量背景描述、真正要问的点有好几个的长问题。\n"
            "如果是 complex，把它拆成 2 到 4 个子问题：每个子问题只问一件事，可以独立检索，"
            "要写出具体的对象（组件名、功能名、配置项），不要用“它”“上述”这类指代。\n"
            "只输出 JSON：{{\"type\": \"simple\" 或 \"complex\", \"sub_questions\": [子问题，simple 时为空列表]}}",
        ),
        ("human", "{question}"),
    ]
)


def interleave(rankings: list[list[Document]], limit: int) -> list[Document]:
    """轮流从每一路结果里取一条，去重后最多 limit 条。保证每个子问题至少有自己最相关的几条进入上下文。"""
    seen: set[str] = set()
    out: list[Document] = []
    for rank in range(max((len(r) for r in rankings), default=0)):
        for ranking in rankings:
            if rank < len(ranking):
                doc = ranking[rank]
                cid = doc.metadata.get("chunk_id", doc.page_content)
                if cid not in seen:
                    seen.add(cid)
                    out.append(doc)
                    if len(out) == limit:
                        return out
    return out


class RoutedRetriever(BaseRetriever):
    """single 是简单问题用的检索器（取 top_k 条），per_query 是复杂问题里每个子问题用的检索器（取较少的几条）。"""

    planner: Any  # Runnable：输入 {"question"}，输出规划结果的 dict
    single: BaseRetriever
    per_query: BaseRetriever
    max_chunks: int = 8
    _plans: dict[str, dict] = PrivateAttr(default_factory=dict)

    @property
    def plans(self) -> dict[str, dict]:
        """每个问题的规划结果，评测时写进逐题结果，用来分析路由判断得对不对。"""
        return self._plans

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        plan = self._plan(query)
        self._plans[query] = plan
        if plan["type"] != "complex" or not plan["sub_questions"]:
            return self.single.invoke(query)
        # 原问题也检索一次，放在第一路：子问题拆得不好时，至少不比不拆差太多
        queries = [query, *plan["sub_questions"]]
        rankings = self.per_query.batch(queries, config={"max_concurrency": 4})
        return interleave(rankings, self.max_chunks)

    def _plan(self, query: str) -> dict:
        try:
            out = self.planner.invoke({"question": query})
        except OutputParserException as e:
            # 模型输出不是合法 JSON：退回简单路由，不影响回答。接口本身的错误（欠费、限流）照常抛出
            return {"type": "simple", "sub_questions": [], "error": str(e)[:200]}
        subs = [q for q in out.get("sub_questions", []) if isinstance(q, str) and q.strip()][:4]
        return {"type": "complex" if out.get("type") == "complex" and subs else "simple", "sub_questions": subs}


def make_planner(llm: BaseChatModel):
    return PLAN_PROMPT | llm | JsonOutputParser()

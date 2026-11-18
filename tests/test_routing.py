from langchain_core.documents import Document
from langchain_core.exceptions import OutputParserException
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda

from tidb_rag.routing import RoutedRetriever, interleave


def doc(cid):
    return Document(page_content=cid, metadata={"chunk_id": cid})


class ByQuery(BaseRetriever):
    """按查询返回固定结果，模拟检索器。"""

    table: dict

    def _get_relevant_documents(self, query, *, run_manager):
        return [doc(c) for c in self.table[query]]


def test_interleave_takes_turns_and_dedupes():
    out = interleave([[doc("a"), doc("b"), doc("c")], [doc("b"), doc("x")], [doc("y")]], limit=4)
    assert [d.page_content for d in out] == ["a", "b", "y", "x"]


def make(plan_output):
    def planner(_):
        if isinstance(plan_output, Exception):
            raise plan_output
        return plan_output

    table = {"原问题": ["o1", "o2", "o3"], "子问题A": ["a1", "o1"], "子问题B": ["b1", "b2"]}
    return RoutedRetriever(
        planner=RunnableLambda(planner),
        single=ByQuery(table={"原问题": ["s1", "s2"]}),
        per_query=ByQuery(table=table),
        max_chunks=5,
    )


def test_complex_question_retrieves_each_sub_question():
    r = make({"type": "complex", "sub_questions": ["子问题A", "子问题B"]})
    assert [d.page_content for d in r.invoke("原问题")] == ["o1", "a1", "b1", "o2", "b2"]
    assert r.plans["原问题"]["type"] == "complex"


def test_simple_question_and_bad_plan_fall_back_to_single_retriever():
    assert [d.page_content for d in make({"type": "simple", "sub_questions": []}).invoke("原问题")] == ["s1", "s2"]
    # 规划结果说 complex 却没给子问题，或者输出格式错误：都按简单问题处理
    assert [d.page_content for d in make({"type": "complex", "sub_questions": []}).invoke("原问题")] == ["s1", "s2"]
    r = make(OutputParserException("bad json"))
    assert [d.page_content for d in r.invoke("原问题")] == ["s1", "s2"] and "error" in r.plans["原问题"]

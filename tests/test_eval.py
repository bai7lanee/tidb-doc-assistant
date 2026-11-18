from tidb_rag.eval.metrics import evidence_coverage, evidence_recall, retrieval_scores
from tidb_rag.eval.runner import summarize


def test_retrieval_scores_dedupes_chunks_into_docs():
    # a.md 的三个切片只算一篇文档，所以 b.md 排第 2 而不是第 4
    scores = retrieval_scores(["a.md", "a.md", "a.md", "b.md", "c.md"], [["b.md"]])
    assert scores == {"hit": 1.0, "recall": 1.0, "mrr": 0.5}


def test_retrieval_scores_partial_recall_for_multi_hop():
    scores = retrieval_scores(["a.md", "x.md"], [["a.md"], ["b.md"]])
    assert scores == {"hit": 1.0, "recall": 0.5, "mrr": 1.0}


def test_retrieval_scores_miss():
    assert retrieval_scores(["x.md"], [["a.md"]]) == {"hit": 0.0, "recall": 0.0, "mrr": 0.0}


def test_summarize_groups_by_type_and_skips_failed_judgements():
    results = [
        {"type": "simple", "hit": 1.0, "recall": 1.0, "mrr": 1.0, "evidence_recall": 1.0, "correct": 1},
        {"type": "simple", "hit": 0.0, "recall": 0.0, "mrr": 0.0, "evidence_recall": 0.0, "correct": None},
        {"type": "unanswerable", "correct": 0},
    ]
    s = summarize(results)
    assert s["simple"] == {"n": 2, "hit": 0.5, "recall": 0.5, "mrr": 0.5, "evidence_recall": 0.5, "correct": 1.0, "judge_failed": 1}
    assert s["unanswerable"]["hit"] is None and s["unanswerable"]["correct"] == 0.0
    assert s["all"]["n"] == 3 and s["all"]["correct"] == 0.5


EVIDENCE = "【AUTO_RANDOM】使用限制\n该属性必须指定在 BIGINT 类型的主键列上，且不支持使用 ALTER TABLE 修改。"


def test_evidence_covered_by_identical_chunk_even_if_prefix_changes():
    retrieved = ["【别的标题格式】\n该属性必须指定在 BIGINT 类型的主键列上，且不支持使用 ALTER TABLE 修改。"]
    assert evidence_coverage(EVIDENCE, retrieved) == 1.0


def test_evidence_covered_when_split_across_two_smaller_chunks():
    # 模拟以后把切片改小：证据被切成两段，两段都取到就算覆盖
    retrieved = ["该属性必须指定在 BIGINT 类型的主键列上，", "主键列上，且不支持使用 ALTER TABLE 修改。"]
    assert evidence_coverage(EVIDENCE, retrieved) == 1.0
    assert evidence_coverage(EVIDENCE, retrieved[:1]) < 0.6


def test_evidence_recall_same_doc_wrong_chunk_is_a_miss():
    other_section = ["【AUTO_RANDOM】使用场景\n用于避免连续 ID 造成的写热点问题。"]
    assert evidence_recall([[EVIDENCE]], other_section) == 0.0
    assert evidence_recall([[EVIDENCE], [other_section[0]]], other_section) == 0.5


def test_alternative_gold_in_same_group_counts_as_satisfied():
    # 同一个事实在 a.md 和 b.md 里都有：取到任意一篇，这个组就算满足
    assert retrieval_scores(["x.md", "b.md"], [["a.md", "b.md"]]) == {"hit": 1.0, "recall": 1.0, "mrr": 0.5}
    alt = "【系统变量索引】\n用于避免连续 ID 造成的写热点问题。"
    assert evidence_recall([[EVIDENCE, alt]], ["【AUTO_RANDOM】使用场景\n用于避免连续 ID 造成的写热点问题。"]) == 1.0


def test_load_testset_converts_v1_format_to_groups(tmp_path):
    import json

    from tidb_rag.eval.dataset import load_testset

    path = tmp_path / "t.jsonl"
    v1 = {"id": "q1", "type": "multi", "gold_sources": ["a.md", "b.md"], "evidence": ["ea", "eb"]}
    v2 = {"id": "q2", "type": "simple", "groups": [{"sources": ["a.md", "c.md"], "evidence": ["ea", "ec"]}]}
    path.write_text(json.dumps(v1) + "\n" + json.dumps(v2) + "\n", encoding="utf-8")

    items = load_testset(path)

    assert items[0]["groups"] == [{"sources": ["a.md"], "evidence": ["ea"]}, {"sources": ["b.md"], "evidence": ["eb"]}]
    assert items[1]["groups"] == v2["groups"]


def test_compare_counts_per_question_changes():
    from tidb_rag.eval.compare import compare

    base = [
        {"id": "1", "type": "simple", "evidence_recall": 0.0, "recall": 1.0, "correct": 1},
        {"id": "2", "type": "simple", "evidence_recall": 1.0, "recall": 1.0, "correct": 1},
        {"id": "3", "type": "multi", "evidence_recall": 0.5, "recall": 0.5, "correct": None},
    ]
    new = [
        {"id": "1", "type": "simple", "evidence_recall": 1.0, "recall": 1.0, "correct": 1},
        {"id": "2", "type": "simple", "evidence_recall": 0.0, "recall": 1.0, "correct": 0},
        {"id": "3", "type": "multi", "evidence_recall": 1.0, "recall": 0.5, "correct": 1},
    ]
    cmp = compare(base, new)
    assert cmp["evidence_recall"]["all"] == {"better": 2, "worse": 1, "same": 0, "worse_ids": ["2"]}
    assert cmp["evidence_recall"]["simple"]["better"] == 1 and cmp["evidence_recall"]["multi"]["better"] == 1
    # 第 3 题基准里没有答案正确率，不参与这个指标的比较
    assert cmp["correct"]["all"] == {"better": 0, "worse": 1, "same": 1, "worse_ids": ["2"]}


def test_batch_strict_aborts_on_api_error_but_tolerates_bad_output():
    import pytest
    from langchain_core.exceptions import OutputParserException
    from langchain_core.runnables import RunnableLambda

    from tidb_rag.eval.dataset import batch_strict

    def fake(x):
        if x == "bad-json":
            raise OutputParserException("not json")
        if x == "no-money":
            raise ConnectionError("402 Insufficient Balance")
        return x

    outs = batch_strict(RunnableLambda(fake), ["ok", "bad-json"], concurrency=2)
    assert outs[0] == "ok" and isinstance(outs[1], OutputParserException)

    with pytest.raises(RuntimeError, match="Insufficient Balance"):
        batch_strict(RunnableLambda(fake), ["ok", "no-money"], concurrency=2)

import pytest
from openpyxl import load_workbook

from tidb_rag.eval import review
from tidb_rag.eval.split import DEV, HOLDOUT, assign_split, filter_split


def make_items():
    return [
        {
            "id": "v2-0001",
            "type": "simple",
            "question": "原问题 1",
            "reference": "原答案 1",
            "groups": [{"sources": ["a.md", "b.md"], "evidence": ["原始证据", "补充证据"]}],
            "pooled": 1,
        },
        {"id": "v2-0002", "type": "simple", "question": "原问题 2", "reference": "原答案 2",
         "groups": [{"sources": ["c.md"], "evidence": ["证据 c"]}]},
        {"id": "v2-0003", "type": "keyword", "question": "原问题 3", "reference": "原答案 3",
         "groups": [{"sources": ["d.md"], "evidence": ["证据 d"]}]},
        {"id": "v2-0004", "type": "unanswerable_near", "question": "原问题 4", "reference": "无", "groups": []},
    ]


def fill(path, decisions: dict[str, tuple]):
    """模拟人工标注：decisions = {编号: (决定, 修改后的问题, 修改后的参考答案)}"""
    wb = load_workbook(path)
    ws = wb["抽查"]
    header = [c.value for c in ws[1]]
    for row in ws.iter_rows(min_row=2):
        d = decisions.get(row[0].value)
        if d:
            for name, value in zip(("决定", "修改后的问题", "修改后的参考答案"), d):
                row[header.index(name)].value = value
    wb.save(path)


def test_review_round_trip(tmp_path):
    items = make_items()
    path = tmp_path / "r.xlsx"
    review.export_review(items, path)
    fill(
        path,
        {
            "v2-0001": ("去掉补充", None, None),
            "v2-0002": ("修改", "新问题 2", None),
            "v2-0003": ("删除", None, None),
            # v2-0004 留空：表示没看
        },
    )

    new_items, log = review.apply_decisions(items, review.read_decisions(path), source="r.xlsx")

    by_id = {i["id"]: i for i in new_items}
    assert set(by_id) == {"v2-0001", "v2-0002", "v2-0004"}
    assert by_id["v2-0001"]["groups"] == [{"sources": ["a.md"], "evidence": ["原始证据"]}]
    assert by_id["v2-0002"]["question"] == "新问题 2" and by_id["v2-0002"]["reference"] == "原答案 2"
    assert "review" not in by_id["v2-0004"]
    assert [e["decision"] for e in log] == ["去掉补充", "修改", "删除"]

    # 同一个表格再应用一次不会重复修改
    again, log2 = review.apply_decisions(new_items, review.read_decisions(path), source="r.xlsx")
    assert log2 == [] and again == new_items

    # 审过的题不会再被抽到
    assert [i["id"] for i in review.select_for_review(new_items, per_type=10, seed=1)] == ["v2-0004"]


def test_review_rejects_invalid_rows(tmp_path):
    path = tmp_path / "r.xlsx"
    review.export_review(make_items(), path)
    fill(path, {"v2-0001": ("改一下", None, None), "v2-0002": ("修改", None, None)})
    with pytest.raises(ValueError, match="(?s)第 2 行.*第 3 行"):
        review.read_decisions(path)


def test_split_is_stratified_and_stable():
    items = [{"id": f"q{n:03d}", "type": t} for t in ("a", "b") for n in range(10) if not (t == "b" and n >= 4)]
    for i, item in enumerate(items):
        item["id"] = f"q{i:03d}"
    assert assign_split(items, holdout_ratio=0.3, seed=1) == 14
    held = [i for i in items if i["split"] == HOLDOUT]
    assert sum(i["type"] == "a" for i in held) == 3 and sum(i["type"] == "b" for i in held) == 1

    # 追加新题再划分，已有题的归属不变
    before = {i["id"]: i["split"] for i in items}
    items.append({"id": "new", "type": "a"})
    assert assign_split(items, holdout_ratio=0.3, seed=1) == 1
    assert all(i["split"] == before[i["id"]] for i in items if i["id"] != "new")

    assert len(filter_split(items, DEV)) + len(filter_split(items, HOLDOUT)) == len(items)
    assert filter_split([{"id": "x", "type": "a"}], DEV) == [{"id": "x", "type": "a"}]  # 未划分时返回全部


def test_judge_check_round_trip(tmp_path):
    from tidb_rag.eval import judge_check

    results = [
        {"id": f"q{n}", "type": "simple", "question": "问", "reference": "答", "answer": "回答",
         "correct": n % 2, "judge_reason": "理由", "evidence_recall": 1.0}
        for n in range(6)
    ]
    rows = judge_check.select(results, n_correct_sample=2)
    assert sum(r["correct"] == 0 for r in rows) == 3 and sum(r["correct"] == 1 for r in rows) == 2

    path = tmp_path / "j.xlsx"
    judge_check.export(rows, path)
    wb = load_workbook(path)
    ws = wb["复核"]
    header = [c.value for c in ws[1]]
    for i, row in enumerate(ws.iter_rows(min_row=2)):
        row[header.index("复核")].value = judge_check.JUDGE_WRONG if i == 0 else judge_check.JUDGE_OK
        if i == 1:
            row[header.index("错误原因")].value = "检索没取到"
    wb.save(path)

    s = judge_check.summarize(path)
    assert s["判为错误"] == {"n": 3, "阅卷正确": 2, "准确率": 0.667}
    assert s["判为正确"]["准确率"] == 1.0 and s["答错原因"] == {"检索没取到": 1}

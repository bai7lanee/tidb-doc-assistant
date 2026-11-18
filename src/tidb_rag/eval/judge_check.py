"""校验阅卷模型：把一次完整评测的阅卷结果导出成 Excel，人工复核后统计阅卷准确率和答错的原因。

为什么要做：答案正确率是大模型阅卷给出的，阅卷模型自己也会判错。
如果它对某类题系统性地判宽或判严，后面所有优化的结论都会跟着偏。

导出的题：全部判为“错误”的题，加上随机抽取的一部分判为“正确”的题。
- 判错的题要逐一看：既能校验阅卷，也能分析系统到底错在哪（检索没取到、取到了但没答对、题目本身有问题）。
- 判对的题抽样看：估计阅卷判宽的比例。
"""

import json
import random
from collections import Counter
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

JUDGE_OK, JUDGE_WRONG = "阅卷正确", "阅卷错误"
CAUSES = ("检索没取到", "取到了但没答对", "参考答案有问题", "题目有问题", "系统其实答对了")

COLUMNS = [
    ("编号", 11),
    ("题型", 13),
    ("问题", 35),
    ("参考答案", 40),
    ("系统回答", 60),
    ("阅卷结果", 8),
    ("阅卷理由", 30),
    ("证据召回", 8),
    ("复核", 10),
    ("错误原因", 14),
    ("备注", 25),
]

GUIDE = [
    ("复核", "对照参考答案和系统回答，判断阅卷结果对不对，选“阅卷正确”或“阅卷错误”。"),
    (
        "错误原因",
        "只对“系统确实答错了”的题填写（即阅卷结果为 0 且阅卷正确）："
        "检索没取到 = 证据召回为 0，系统没拿到依据；取到了但没答对 = 证据召回大于 0 但回答仍然错；"
        "参考答案有问题、题目有问题 = 评测集本身要修。"
        "如果阅卷判错了而系统其实答对了，选“系统其实答对了”。",
    ),
]

_HEADER_FILL = PatternFill("solid", fgColor="DDEBF7")
_WRAP = Alignment(wrap_text=True, vertical="top")


def select(results: list[dict], n_correct_sample: int, seed: int = 0) -> list[dict]:
    judged = [r for r in results if r.get("correct") is not None]
    wrong = [r for r in judged if r["correct"] == 0]
    right = [r for r in judged if r["correct"] == 1]
    sample = random.Random(seed).sample(right, min(n_correct_sample, len(right)))
    return sorted(wrong, key=lambda r: r["id"]) + sorted(sample, key=lambda r: r["id"])


def export(rows: list[dict], path: Path) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "复核"
    ws.append([name for name, _ in COLUMNS])
    for cell in ws[1]:
        cell.font, cell.fill, cell.alignment = Font(bold=True), _HEADER_FILL, _WRAP
    for col, (_, width) in enumerate(COLUMNS, 1):
        ws.column_dimensions[ws.cell(1, col).column_letter].width = width
    for r in rows:
        er = r.get("evidence_recall")
        ws.append(
            [r["id"], r["type"], r["question"], r["reference"], r["answer"], r["correct"], r["judge_reason"],
             "-" if er is None else er, "", "", ""]
        )
        for cell in ws[ws.max_row]:
            cell.alignment = _WRAP
        ws.row_dimensions[ws.max_row].height = min(15 * (len(r["answer"]) // 28 + 2), 400)

    names = [n for n, _ in COLUMNS]
    for name, options in (("复核", (JUDGE_OK, JUDGE_WRONG)), ("错误原因", CAUSES)):
        letter = ws.cell(1, names.index(name) + 1).column_letter
        dv = DataValidation(type="list", formula1=f'"{",".join(options)}"', allow_blank=True)
        dv.add(f"{letter}2:{letter}{ws.max_row}")
        ws.add_data_validation(dv)
    ws.freeze_panes = "C2"

    guide = wb.create_sheet("说明")
    guide.column_dimensions["A"].width, guide.column_dimensions["B"].width = 12, 100
    for key, text in GUIDE:
        guide.append([key, text])
        for cell in guide[guide.max_row]:
            cell.alignment = _WRAP
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def summarize(path: Path) -> dict:
    """读回复核结果，统计阅卷准确率（分判对、判错两组）和答错原因。"""
    ws = load_workbook(path, read_only=True)["复核"]
    rows = list(ws.iter_rows(values_only=True))
    col = {name: rows[0].index(name) for name, _ in COLUMNS}
    done = [r for r in rows[1:] if r[col["复核"]]]
    out: dict = {"reviewed": len(done)}
    for verdict, label in ((0, "判为错误"), (1, "判为正确")):
        group = [r for r in done if int(r[col["阅卷结果"]]) == verdict]
        ok = sum(r[col["复核"]] == JUDGE_OK for r in group)
        out[label] = {"n": len(group), "阅卷正确": ok, "准确率": round(ok / len(group), 3) if group else None}
    out["答错原因"] = dict(Counter(r[col["错误原因"]] for r in done if r[col["错误原因"]]))
    out["按题型的阅卷错误"] = dict(Counter(r[col["题型"]] for r in done if r[col["复核"]] == JUDGE_WRONG))
    return out


def load_results(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["results"]

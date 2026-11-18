"""人工抽查：把评测题导出成 Excel 表格，人工标注后再把标注结果应用回评测集。

一轮的流程：
1. export  每种题型随机抽若干道还没审过的题，写成 eval/review/review-v2-roundN.xlsx
2. 人工在表格的“决定”列里逐行填写，保存
3. apply   读取表格，删除或修改题目，并在每道审过的题上记下 review 字段

标注过的表格和 review-log-v2.jsonl 都提交到 git，作为清理评测集的记录，事后可以追溯每一处改动。
"""

import json
import random
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

KEEP, DELETE, EDIT, DROP_POOLED = "保留", "删除", "修改", "去掉补充"
DECISIONS = (KEEP, DELETE, EDIT, DROP_POOLED)

# (列名, 列宽)。列宽的单位约等于一个英文字符，一个汉字约占 2
COLUMNS = [
    ("编号", 11),
    ("题型", 13),
    ("问题", 40),
    ("参考答案", 50),
    ("标准依据", 70),
    ("补充的等价答案", 55),
    ("决定", 10),
    ("修改后的问题", 30),
    ("修改后的参考答案", 30),
    ("备注", 25),
]

GUIDE = [
    ("这张表做什么", "每行是一道评测题。看完后在“决定”列选一项。没看的行留空即可，下次导出时会再出现。"),
    ("保留", "问题合理、参考答案正确、标准依据确实能回答问题。"),
    (
        "删除",
        "满足任意一条就删：问题有歧义或指代不明（如“该参数”）；参考答案错误或和依据不符；"
        "真实用户不会这样问；关键词题里的词不是用户会搜的东西；"
        "不可回答题其实在文档里有答案；跨文档题其实一篇文档就能答全。",
    ),
    ("修改", "题目大体可用，只需改写措辞或修正参考答案。把新内容填在“修改后的问题”或“修改后的参考答案”列，不改的那列留空。"),
    (
        "去掉补充",
        "“补充的等价答案”列里的切片不能单独回答这个问题（只是主题相关）。选这一项会去掉这道题所有补充的等价答案，只保留原始依据。"
        "如果补充的切片有的对有的错，也选这一项（宁缺毋滥）。",
    ),
    ("备注", "可选。写下判断理由，方便以后回看。"),
    ("看的顺序建议", "先看问题和参考答案判断题目本身好不好，再看标准依据核对答案，最后看补充的等价答案。"),
]

_HEADER_FILL = PatternFill("solid", fgColor="DDEBF7")
_WRAP = Alignment(wrap_text=True, vertical="top")


def _evidence_text(item: dict, limit: int = 400) -> str:
    parts = []
    for n, g in enumerate(item["groups"], 1):
        label = f"依据 {n}" if len(item["groups"]) > 1 else "依据"
        parts.append(f"【{label}】{g['sources'][0]}\n{g['evidence'][0][:limit]}")
    return "\n\n".join(parts) or "（不可回答题，没有依据）"


def _pooled_text(item: dict, limit: int = 250) -> str:
    parts = []
    for n, g in enumerate(item["groups"], 1):
        label = f"依据 {n}" if len(item["groups"]) > 1 else "依据"
        for k, e in enumerate(g["evidence"][1:], 1):
            parts.append(f"[{label} 补充 {k}] {e[:limit]}")
    return "\n\n".join(parts)


def _row_height(texts: list[str], widths: list[int]) -> float:
    """估算行高：openpyxl 不会自动调整行高，长文本不设高度会挤成一行。"""
    lines = 1
    for text, width in zip(texts, widths):
        chars_per_line = max(width // 2, 1)  # 按汉字估算
        lines = max(lines, sum(len(seg) // chars_per_line + 1 for seg in str(text).split("\n")))
    return min(lines * 15, 400)


def select_for_review(items: list[dict], per_type: int, seed: int, types: list[str] | None = None) -> list[dict]:
    """每种题型从还没审过的题里随机抽 per_type 道，按题型和编号排序。types 不为空时只抽这些题型。"""
    rng = random.Random(seed)
    by_type: dict[str, list[dict]] = defaultdict(list)
    for item in items:
        if "review" not in item and (not types or item["type"] in types):
            by_type[item["type"]].append(item)
    picked = []
    for group in by_type.values():
        picked += rng.sample(group, min(per_type, len(group)))
    order = {t: n for n, t in enumerate(by_type)}
    return sorted(picked, key=lambda i: (order[i["type"]], i["id"]))


def export_review(items: list[dict], path: Path) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "抽查"
    widths = [w for _, w in COLUMNS]
    ws.append([name for name, _ in COLUMNS])
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = _HEADER_FILL
        cell.alignment = _WRAP
    for col, width in enumerate(widths, 1):
        ws.column_dimensions[ws.cell(1, col).column_letter].width = width

    for item in items:
        row = [
            item["id"],
            item["type"],
            item["question"],
            item["reference"],
            _evidence_text(item),
            _pooled_text(item),
            "",
            "",
            "",
            "",
        ]
        ws.append(row)
        r = ws.max_row
        for cell in ws[r]:
            cell.alignment = _WRAP
        ws.row_dimensions[r].height = _row_height(row, widths)

    # “决定”列做成下拉框，避免手打出错
    decision_col = ws.cell(1, [n for n, _ in COLUMNS].index("决定") + 1).column_letter
    dv = DataValidation(type="list", formula1=f'"{",".join(DECISIONS)}"', allow_blank=True)
    dv.add(f"{decision_col}2:{decision_col}{ws.max_row}")
    ws.add_data_validation(dv)
    ws.freeze_panes = "C2"

    guide = wb.create_sheet("说明")
    guide.column_dimensions["A"].width = 14
    guide.column_dimensions["B"].width = 100
    for key, text in GUIDE:
        guide.append([key, text])
        guide.cell(guide.max_row, 1).font = Font(bold=True)
        for cell in guide[guide.max_row]:
            cell.alignment = _WRAP
        guide.row_dimensions[guide.max_row].height = _row_height(["", text], [14, 100])

    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def read_decisions(path: Path) -> list[dict]:
    """读取标注表格。只返回“决定”列有内容的行；内容不合法时报错并指出是哪一行。"""
    ws = load_workbook(path, read_only=True)["抽查"]
    rows = ws.iter_rows(values_only=True)
    header = [str(h or "").strip() for h in next(rows)]
    col = {name: header.index(name) for name, _ in COLUMNS}

    def get(row, name: str) -> str:
        value = row[col[name]] if col[name] < len(row) else None
        return str(value).strip() if value is not None else ""

    decisions, errors = [], []
    for n, row in enumerate(rows, 2):
        if not get(row, "编号"):
            continue
        d = {
            "id": get(row, "编号"),
            "decision": get(row, "决定"),
            "new_question": get(row, "修改后的问题"),
            "new_reference": get(row, "修改后的参考答案"),
            "note": get(row, "备注"),
        }
        if not d["decision"]:
            continue
        if d["decision"] not in DECISIONS:
            errors.append(f"第 {n} 行（{d['id']}）：“决定”只能是 {'、'.join(DECISIONS)}，实际是“{d['decision']}”")
        elif d["decision"] == EDIT and not (d["new_question"] or d["new_reference"]):
            errors.append(f"第 {n} 行（{d['id']}）：选了“修改”，但修改后的问题和参考答案都是空的")
        decisions.append(d)
    if errors:
        raise ValueError("标注表格有问题，请改正后重新运行：\n" + "\n".join(errors))
    return decisions


def apply_decisions(items: list[dict], decisions: list[dict], source: str) -> tuple[list[dict], list[dict]]:
    """返回（新的题目列表，本次的变更记录）。同一个表格重复应用不会重复修改。"""
    by_id = {i["id"]: i for i in items}
    deleted: set[str] = set()
    log = []
    now = datetime.now().isoformat(timespec="seconds")
    for d in decisions:
        item = by_id.get(d["id"])
        if item is None or item.get("review", {}).get("source") == source:
            continue  # 已经删掉了，或者这个表格已经应用过
        entry = {"time": now, "source": source, "id": d["id"], "decision": d["decision"], "note": d["note"]}
        if d["decision"] == DELETE:
            deleted.add(d["id"])
            entry["before"] = {"question": item["question"], "reference": item["reference"]}
        elif d["decision"] == EDIT:
            entry["before"] = {"question": item["question"], "reference": item["reference"]}
            item["question"] = d["new_question"] or item["question"]
            item["reference"] = d["new_reference"] or item["reference"]
            entry["after"] = {"question": item["question"], "reference": item["reference"]}
        elif d["decision"] == DROP_POOLED:
            entry["dropped"] = [e for g in item["groups"] for e in g["evidence"][1:]]
            for g in item["groups"]:
                # 原始依据总在第一位：sources 和 evidence 的第 0 项都是出题用的那个切片
                g["sources"], g["evidence"] = g["sources"][:1], g["evidence"][:1]
            item.pop("pooled", None)
        item["review"] = {"source": source, "decision": d["decision"]}
        log.append(entry)
    return [i for i in items if i["id"] not in deleted], log


def append_log(log: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for entry in log:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

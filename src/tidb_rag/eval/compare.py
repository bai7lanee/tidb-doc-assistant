"""逐题对比两次评测结果。

只看平均分容易被偶然波动误导：平均分涨 1 个点，可能是 10 题变好、8 题变差，也可能是 2 题变好、0 题变差，
两种情况的可信度完全不同。这里统计每个指标上“变好、变差、不变”各有几题。
"""

from collections import defaultdict

METRICS = {"evidence_recall": "证据召回", "recall": "文档召回", "correct": "答案正确"}


def compare(base: list[dict], new: list[dict]) -> dict[str, dict[str, dict]]:
    """返回 {指标: {题型: {"better": n, "worse": n, "same": n, "worse_ids": [...]}}}。

    只比较两边都有这个指标的题（例如只测检索的结果里没有答案正确率）。
    """
    new_by_id = {r["id"]: r for r in new}
    out: dict[str, dict[str, dict]] = {}
    for metric in METRICS:
        table: dict[str, dict] = defaultdict(lambda: {"better": 0, "worse": 0, "same": 0, "worse_ids": []})
        for b in base:
            n = new_by_id.get(b["id"])
            if n is None or b.get(metric) is None or n.get(metric) is None:
                continue
            for key in (b["type"], "all"):
                row = table[key]
                if n[metric] > b[metric]:
                    row["better"] += 1
                elif n[metric] < b[metric]:
                    row["worse"] += 1
                    row["worse_ids"].append(b["id"])
                else:
                    row["same"] += 1
        if table:
            out[metric] = dict(table)
    return out


def format_comparison(cmp: dict[str, dict[str, dict]]) -> str:
    lines = []
    for metric, table in cmp.items():
        lines.append(f"\n[{METRICS[metric]}]")
        lines.append(f"{'题型':<17}{'变好':>5}{'变差':>5}{'不变':>5}{'净变化':>6}")
        for type_, row in sorted(table.items(), key=lambda kv: kv[0] == "all"):  # 总体放最后一行
            net = row["better"] - row["worse"]
            lines.append(f"{type_:<19}{row['better']:>5}{row['worse']:>7}{row['same']:>7}{net:>+8}")
    return "\n".join(lines)

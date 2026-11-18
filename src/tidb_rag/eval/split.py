"""划分开发集和保留集，并记录评测集对应的文档版本。

- 开发集（dev）：平时调参、对比方案都用它。
- 保留集（holdout）：平时不看、不跑。只在一个阶段的优化全部做完后跑一次，确认提升不是“对着开发集调出来的”。
  如果开发集上涨了 5 个点、保留集上只涨了 1 个点，说明有过拟合。

划分结果直接写进每道题的 split 字段，所以之后删题或追加新题都不会改变已有题目的归属。
"""

import random
from collections import Counter, defaultdict
from datetime import date

DEV, HOLDOUT = "dev", "holdout"


def assign_split(items: list[dict], holdout_ratio: float, seed: int) -> int:
    """给还没有 split 字段的题分配归属，按题型分层，每种题型各取 holdout_ratio 进保留集。返回新分配的题数。"""
    rng = random.Random(seed)
    by_type: dict[str, list[dict]] = defaultdict(list)
    for item in items:
        if "split" not in item:
            by_type[item["type"]].append(item)
    for group in by_type.values():
        group = sorted(group, key=lambda i: i["id"])  # 先排序，保证同样的输入得到同样的划分
        rng.shuffle(group)
        n_holdout = round(len(group) * holdout_ratio)
        for k, item in enumerate(group):
            item["split"] = HOLDOUT if k < n_holdout else DEV
    return sum(len(g) for g in by_type.values())


def filter_split(items: list[dict], split: str) -> list[dict]:
    """split 为 all 时返回全部；评测集还没划分过时也返回全部。"""
    if split == "all" or not any("split" in i for i in items):
        return items
    return [i for i in items if i.get("split") == split]


def split_counts(items: list[dict]) -> dict[str, dict[str, int]]:
    counts: dict[str, Counter] = defaultdict(Counter)
    for item in items:
        counts[item.get("split", "未划分")][item["type"]] += 1
    return {split: dict(c) for split, c in counts.items()}


def testset_meta(items: list[dict], docs: dict, corpus: dict, settings, holdout_ratio: float, seed: int) -> dict:
    """评测集的元信息：标准答案里的证据原文来自哪个版本的文档、用什么方式切分。

    文档更新后，同一段内容可能被改写或挪到别的文件，证据和标准文档就会对不上，评测结果失去意义。
    所以评测时要检查当前文档和索引是否还是这个版本。
    """
    return {
        "updated": date.today().isoformat(),
        "docs": docs,
        "corpus": corpus,
        "chunking": {"chunk_size": settings.chunk_size, "chunk_overlap": settings.chunk_overlap},
        "exclude_globs": list(settings.exclude_globs),
        "split": {"holdout_ratio": holdout_ratio, "seed": seed, "counts": split_counts(items)},
        "review": dict(Counter(i["review"]["decision"] for i in items if "review" in i)),
        "total": len(items),
    }

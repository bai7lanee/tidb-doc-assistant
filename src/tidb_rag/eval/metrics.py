"""检索指标：全部是纯函数。

标准答案按“组”组织（见 dataset.load_testset）：
- 一道题有一个或多个组，每个组代表回答这道题必需的一处依据。单文档题 1 个组，跨文档题 2 个组。
- 一个组里可以有多个互相等价的文档或证据段，取到其中任意一个，这个组就算满足。
  这是为了处理“标准答案不唯一”：同一个事实可能在好几篇文档里都写了。
"""

import re


def unique_in_order(sources: list[str]) -> list[str]:
    """检索回来的 5 个切片可能来自同一篇文档，按出现顺序去重成文档列表。"""
    return list(dict.fromkeys(sources))


# ---- 文档级 ----
# 用文档路径而不是切片 ID，是因为以后改切分策略时切片 ID 会变，而文档路径不变。


def retrieval_scores(retrieved_sources: list[str], group_sources: list[list[str]]) -> dict[str, float]:
    """文档命中、文档召回、MRR。

    - hit     至少满足一个组
    - recall  被满足的组的比例（跨文档题两个组只满足一个是 0.5）
    - mrr     第一篇属于任意组的文档排第几，取倒数
    """
    docs = unique_in_order(retrieved_sources)
    satisfied = [any(s in docs for s in group) for group in group_sources]
    accepted = {s for group in group_sources for s in group}
    rank = next((i for i, d in enumerate(docs, 1) if d in accepted), None)
    return {
        "hit": float(any(satisfied)),
        "recall": sum(satisfied) / len(satisfied),
        "mrr": 1 / rank if rank else 0.0,
    }


# ---- 切片级：证据召回 ----
# 文档级指标看不出“找对了文档、但没取到含答案的那一段”。评测集里每个组都存了证据原文，
# 这里检查证据的文字有多少出现在检索结果里。
# 比较的是文字内容而不是切片 ID，所以以后改了切分策略，这个指标依然能算、依然可比。

_NGRAM = 5
COVERED = 0.5  # 证据有一半以上的内容被检索到，才算“取到了这段证据”


def _body(text: str) -> str:
    """去掉切片开头的【标题】前缀行和所有空白，只比较正文。"""
    if text.startswith("【"):
        text = text.partition("\n")[2]
    return re.sub(r"\s+", "", text)


def _ngrams(text: str) -> set[str]:
    return {text[i : i + _NGRAM] for i in range(len(text) - _NGRAM + 1)}


def evidence_coverage(evidence: str, retrieved_texts: list[str]) -> float:
    """证据正文的 5 字片段中，有多大比例出现在检索到的切片里（0 到 1）。

    把所有检索结果合在一起比，这样即使证据被切成了两个小切片，两个都取到也算覆盖。
    """
    target = _ngrams(_body(evidence))
    if not target:
        return 0.0
    found: set[str] = set()
    for text in retrieved_texts:
        found |= _ngrams(_body(text))
    return len(target & found) / len(target)


def evidence_recall(group_evidence: list[list[str]], retrieved_texts: list[str]) -> float:
    """证据召回：被满足的组的比例。组内任意一段证据被取到，这个组就算满足。"""
    satisfied = [
        any(evidence_coverage(e, retrieved_texts) >= COVERED for e in group) for group in group_evidence
    ]
    return sum(satisfied) / len(satisfied)

"""生成评测集：让大模型根据文档切片出题，共三类问题。

- simple        单篇文档就能回答的事实或操作问题
- multi         需要两篇文档才能答全的对比或关联问题（利用文档间的内部链接配对）
- unanswerable  知识库里没有答案的问题，考察系统会不会拒答
"""

import json
import random
import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable

_RULES = (
    "要求：\n"
    "1. 问题要像真实用户在搜索框里提的，独立成句，不能出现“本文”“上述”“该片段”等指代。\n"
    "2. 尽量用自己的话提问，不要照抄片段里的原句。\n"
    "3. 参考答案必须完全来自片段，简明扼要，不超过 150 字。\n"
    "4. 如果片段不适合出题（只有代码、表格碎片或内容太空泛），输出 {{\"skip\": true}}。\n"
    "只输出 JSON：{{\"question\": \"...\", \"reference\": \"...\"}}"
)

SIMPLE_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", "你在为 TiDB 文档问答系统出测试题。根据给出的文档片段出一道题并给出参考答案。\n" + _RULES),
        ("human", "文档片段：\n{chunk}"),
    ]
)

MULTI_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "你在为 TiDB 文档问答系统出测试题。下面有两个来自不同文档的片段，"
            "请出一道必须同时用到两个片段才能答全的题（例如对比两者、说明两者的关系或先后步骤），并给出参考答案。"
            "参考答案里必须同时包含来自片段 A 和片段 B 的事实。"
            "以下情况输出 {{\"skip\": true}}：只看其中一个片段就能答出来；两个片段之间没有值得提问的联系；"
            "只能问出“哪篇文档提到了某内容”这类关于文档本身的问题。\n" + _RULES,
        ),
        ("human", "片段 A：\n{chunk_a}\n\n片段 B：\n{chunk_b}"),
    ]
)

# 知识库外的问题手写即可：都是其他产品的内部细节，TiDB 文档不会讲
UNANSWERABLE = [
    "Redis 的 AOF 重写是怎么触发的？",
    "MongoDB 分片集群的 chunk 迁移由哪个组件负责？",
    "Elasticsearch 的主分片数量创建后还能修改吗？",
    "PostgreSQL 的 autovacuum 触发阈值怎么计算？",
    "Nginx 的 upstream 支持哪几种负载均衡算法？",
    "ClickHouse 的 MergeTree 引擎什么时候合并 part？",
    "Oracle RAC 的缓存融合是怎么工作的？",
    "HBase 的 major compaction 和 minor compaction 有什么区别？",
    "Python 的 GIL 在什么情况下会释放？",
    "React 的 useEffect 清理函数什么时候执行？",
    "Git rebase 和 merge 有什么区别？",
    "Docker 镜像的分层缓存在什么情况下会失效？",
    "RabbitMQ 的死信队列怎么配置？",
    "ZooKeeper 的 ZAB 协议如何选主？",
    "Cassandra 的一致性级别 QUORUM 是怎么计算的？",
]
NO_ANSWER_REFERENCE = "知识库中没有相关内容，系统应当说明未找到，而不是给出具体答案。"

_LINK = re.compile(r"\]\(/([^)#\s]+\.md)")
_MAX_LINKS = 3


def _simple_candidates(chunks: list[Document], n: int, rng: random.Random) -> list[Document]:
    """每篇文档最多抽一个切片，保证题目分散在不同文档上。"""
    by_doc: dict[str, list[Document]] = {}
    for c in chunks:
        if len(c.page_content) >= 300:
            by_doc.setdefault(c.metadata["source"], []).append(c)
    picked = [rng.choice(group) for group in by_doc.values()]
    return rng.sample(picked, min(n, len(picked)))


def _multi_candidates(chunks: list[Document], n: int, rng: random.Random) -> list[tuple[Document, Document]]:
    """切片 A 里有指向文档 B 的链接，就把 A 和 B 的开头切片配成一对。

    链接超过 _MAX_LINKS 个的切片是导航或索引（如“语句概览”“系统变量被哪些文档引用”），
    用它们只能凑出“哪篇文档提到了 X”这种人造题，所以两边都排除。
    """

    def usable(c: Document) -> bool:
        return len(c.page_content) >= 300 and len(_LINK.findall(c.page_content)) <= _MAX_LINKS

    first_chunk: dict[str, Document] = {}
    seen: set[str] = set()
    for c in chunks:
        src = c.metadata["source"]
        if src not in seen and len(c.page_content) >= 300:
            seen.add(src)  # 只看每篇文档第一个够长的切片；它若是索引，整篇不作为目标
            if usable(c):
                first_chunk[src] = c

    pairs: dict[tuple[str, str], tuple[Document, Document]] = {}
    for c in chunks:
        if not usable(c):
            continue
        for target in _LINK.findall(c.page_content):
            src = c.metadata["source"]
            if target != src and target in first_chunk:
                pairs.setdefault(tuple(sorted((src, target))), (c, first_chunk[target]))
    return rng.sample(list(pairs.values()), min(n, len(pairs)))


def batch_strict(chain: Runnable, inputs: list, concurrency: int) -> list:
    """并发执行一批请求。模型输出格式不对（解析失败）的单条结果以异常对象返回，由调用方跳过；
    但接口本身报错（余额不足、限流、网络故障）必须立刻中止。

    如果把接口错误也当成“这一条跳过”，整批请求全部失败时程序仍会正常结束，产出一份看似合理的错误结果。
    """
    outs = chain.batch(inputs, config={"max_concurrency": concurrency}, return_exceptions=True)
    errors = [o for o in outs if isinstance(o, Exception) and not isinstance(o, OutputParserException)]
    if errors:
        raise RuntimeError(f"{len(errors)}/{len(inputs)} 个模型请求失败，已中止。第一个错误：{errors[0]}")
    return outs


def _generate(prompt: ChatPromptTemplate, inputs: list[dict], llm: BaseChatModel, concurrency: int) -> list:
    return batch_strict(prompt | llm | JsonOutputParser(), inputs, concurrency)


def _valid(out) -> bool:
    return isinstance(out, dict) and bool(out.get("question")) and bool(out.get("reference"))


def build_testset(
    chunks: list[Document],
    llm: BaseChatModel,
    n_simple: int = 100,
    n_multi: int = 40,
    seed: int = 42,
    concurrency: int = 8,
) -> list[dict]:
    rng = random.Random(seed)
    items: list[dict] = []

    # 多抽一些候选，因为模型会跳过不适合出题的切片
    simple = _simple_candidates(chunks, int(n_simple * 1.4), rng)
    outs = _generate(SIMPLE_PROMPT, [{"chunk": c.page_content} for c in simple], llm, concurrency)
    for c, out in zip(simple, outs):
        if _valid(out) and sum(i["type"] == "simple" for i in items) < n_simple:
            items.append(
                {
                    "type": "simple",
                    "question": out["question"],
                    "reference": out["reference"],
                    "gold_sources": [c.metadata["source"]],
                    "evidence": [c.page_content],
                }
            )

    multi = _multi_candidates(chunks, int(n_multi * 3), rng)  # 跨文档题的跳过率高，多抽一些
    outs = _generate(
        MULTI_PROMPT, [{"chunk_a": a.page_content, "chunk_b": b.page_content} for a, b in multi], llm, concurrency
    )
    for (a, b), out in zip(multi, outs):
        if _valid(out) and sum(i["type"] == "multi" for i in items) < n_multi:
            items.append(
                {
                    "type": "multi",
                    "question": out["question"],
                    "reference": out["reference"],
                    "gold_sources": [a.metadata["source"], b.metadata["source"]],
                    "evidence": [a.page_content, b.page_content],
                }
            )

    for q in UNANSWERABLE:
        items.append(
            {"type": "unanswerable", "question": q, "reference": NO_ANSWER_REFERENCE, "gold_sources": [], "evidence": []}
        )

    for i, item in enumerate(items, 1):
        item["id"] = f"q{i:03d}"
    return items


def save_testset(items: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(i, ensure_ascii=False) for i in items) + "\n", encoding="utf-8")


def load_testset(path: Path) -> list[dict]:
    """读取评测集，并把标准答案统一成“组”的格式（含义见 metrics.py 开头）。

    第一版文件里是 gold_sources 和 evidence 两个平行列表，每个位置对应一个组；
    第二版文件里直接存 groups。读进来之后两者格式一致，后面的代码不用区分版本。
    """
    items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for item in items:
        if "groups" not in item:
            item["groups"] = [
                {"sources": [s], "evidence": [e]} for s, e in zip(item["gold_sources"], item["evidence"])
            ]
    return items

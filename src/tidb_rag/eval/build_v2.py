"""第二版评测集的生成流水线。

分三个阶段，每个阶段的产物都写到 eval/work/ 下，前一阶段不用因为后一阶段出错而重跑：

1. generate   从切片出题，共五种题型（不需要索引）
2. filter     闭卷过滤：不给文档也能答对的题删掉
3. finalize   补“近似的不可回答题”，修正不唯一的标准答案，编号并写出最终文件（需要索引）

第一版的生成代码在 dataset.py，两版互不影响。
"""

import math
import random
import re
from collections import Counter
from fnmatch import fnmatch

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever

from .dataset import (
    MULTI_PROMPT,
    NO_ANSWER_REFERENCE,
    SIMPLE_PROMPT,
    UNANSWERABLE,
    _generate,
    _multi_candidates,
    _valid,
    batch_strict,
)
from .metrics import COVERED, evidence_coverage
from .runner import JUDGE_PROMPT

ANSWERABLE_TYPES = ("simple", "confusable", "keyword", "colloquial", "multi")
MIN_LEN = 300  # 太短的切片信息量不够，不拿来出题
_LINK = re.compile(r"\]\(/[^)]+\.md")

# 每种题型抽多少个候选切片。模型会跳过一部分，闭卷过滤还会再删一部分，所以最终题数少于这里的数字。
CANDIDATES = {"keyword": 200, "confusable": 160, "colloquial": 140, "simple": 450, "multi": 400}

_OUTPUT_RULES = (
    "参考答案必须完全来自片段，简明扼要，不超过 150 字。\n"
    "如果片段不适合出题（只有代码、表格碎片或内容太空泛），输出 {{\"skip\": true}}。\n"
    "只输出 JSON：{{\"question\": \"...\", \"reference\": \"...\"}}"
)

# ---------------------------------------------------------------- 题型一：相似文档干扰

# 这些文档成组出现、格式几乎一样，检索时最容易张冠李戴
CONFUSABLE_GROUPS: dict[str, tuple[list[str], int]] = {
    # 组名: (文件匹配模式, 抽多少个切片)
    "各组件的配置文件": (
        [
            "*configuration-file.md",
            "tiflash/tiflash-configuration.md",
            "tidb-lightning/tidb-lightning-configuration.md",
            "ticdc/ticdc-changefeed-config.md",
            "ticdc/ticdc-server-config.md",
            "tiproxy/tiproxy-configuration.md",
        ],
        45,
    ),
    "各组件的命令行参数": (["*command-line-flags*"], 15),
    "SQL 语句": (["sql-statements/sql-statement-*.md"], 45),
    "INFORMATION_SCHEMA 系统表": (["information-schema/*.md"], 20),
    "TiUP 命令": (["tiup/tiup-component-*.md", "tiup/tiup-command-*.md"], 20),
    "函数与操作符": (["functions-and-operators/*"], 15),
}

CONFUSABLE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "你在为 TiDB 文档问答系统出测试题，专门考察系统能否在一堆相似文档里找对那一篇。\n"
            "下面的片段来自《{title}》，知识库里还有很多同类文档（{group}），例如：{siblings}。\n"
            "请出一道只有这篇文档能回答的题：\n"
            "1. 问题里要点明具体对象（组件名、语句名、表名、命令名等），让人知道问的是这一篇。\n"
            "2. 问的内容要是同类文档都会有的那种（默认值、语法、某个字段的含义、使用限制等），"
            "这样同类的其他文档才会构成干扰。\n"
            "3. 问题独立成句，不能出现“本文”“该片段”等指代。\n" + _OUTPUT_RULES,
        ),
        ("human", "文档片段：\n{chunk}"),
    ]
)

# ---------------------------------------------------------------- 题型二：关键词型

KEYWORD_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "你在为 TiDB 文档问答系统出测试题，模拟用户在搜索框里敲关键词。\n"
            "请写一个关键词式的短查询：\n"
            "1. 必须原样包含标识符 {identifier}。\n"
            "2. 再加一两个词说明想查什么，例如：默认值、作用、取值范围、什么意思、怎么处理。\n"
            "3. 不要写成完整的句子，除标识符外不超过 10 个字。\n"
            "参考答案要针对这个查询，说明片段里关于 {identifier} 的对应内容。\n" + _OUTPUT_RULES,
        ),
        ("human", "文档片段：\n{chunk}"),
    ]
)

_IDENT = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:[_\-.][A-Za-z0-9]+)+")
_ERROR_NO = re.compile(r"Error Number: (\d+)")
_ANCHOR = re.compile(r"\{#[^}]*\}")

# ---------------------------------------------------------------- 题型三：口语化

# 排障、常见问题、调优类文档里的内容，最适合被“只会描述现象”的用户问到
COLLOQUIAL_SOURCES = ["*troubleshoot*", "*faq*", "*best-practices*", "*tune*", "*performance*", "*issues*", "*error*"]

COLLOQUIAL_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "你在为 TiDB 文档问答系统出测试题。假设提问的人不熟悉 TiDB 的术语，只会描述自己看到的现象或想做的事，"
            "例如“写入很慢而且有一个节点特别忙怎么办”。\n"
            "根据片段出一道这样的口语化问题：\n"
            "1. 不能出现片段里的专有名词、组件名、参数名、函数名、报错原文，也不要照搬文档标题里的词。\n"
            "2. 只用日常说法转述，可以用“TiDB”“数据库”“集群”“节点”“表”这类通用词。\n"
            "3. 问题独立成句，一两句话，像在群里向同事求助。\n" + _OUTPUT_RULES,
        ),
        ("human", "文档片段：\n{chunk}"),
    ]
)


def _sample_capped(pool: list[Document], n: int, per_doc: int, rng: random.Random) -> list[Document]:
    """从候选池里随机抽 n 个切片，同一篇文档最多抽 per_doc 个。"""
    pool = pool[:]
    rng.shuffle(pool)
    taken: Counter[str] = Counter()
    picked = []
    for c in pool:
        if taken[c.metadata["source"]] < per_doc:
            taken[c.metadata["source"]] += 1
            picked.append(c)
            if len(picked) == n:
                break
    return picked


def _keyword_candidates(chunks: list[Document], n: int, rng: random.Random) -> list[tuple[Document, str]]:
    """找“小节标题本身就是标识符”的切片（系统变量、配置项、函数等），外加错误码。"""
    pool: list[Document] = []
    ident: dict[str, str] = {}
    for c in chunks:
        if len(c.page_content) < 150 or len(_LINK.findall(c.page_content)) > 3:  # 链接多的是索引页
            continue
        if c.metadata["source"] == "error-codes.md":
            numbers = _ERROR_NO.findall(c.page_content)
            if len(numbers) >= 2:  # 最后一个错误码的说明可能被切到下一个切片里，所以不取最后一个
                ident[c.metadata["chunk_id"]] = f"Error {rng.choice(numbers[:-1])}"
                pool.append(c)
            continue
        # 标题末尾的 {#some-anchor} 是页面锚点，不是用户会搜的标识符，先去掉
        m = _IDENT.search(_ANCHOR.sub("", c.metadata["section"].split(" > ")[-1]))
        if m and ("_" in m.group() or "-" in m.group()):
            ident[c.metadata["chunk_id"]] = m.group()
            pool.append(c)
    return [(c, ident[c.metadata["chunk_id"]]) for c in _sample_capped(pool, n, per_doc=45, rng=rng)]


def _confusable_candidates(chunks: list[Document], rng: random.Random) -> list[tuple[Document, str, str]]:
    """返回 (切片, 组名, 同组其他文档的标题)。"""
    out = []
    for group, (patterns, quota) in CONFUSABLE_GROUPS.items():
        pool = [
            c
            for c in chunks
            if len(c.page_content) >= MIN_LEN and any(fnmatch(c.metadata["source"], p) for p in patterns)
        ]
        titles = sorted({c.metadata["title"] for c in pool})
        per_doc = math.ceil(quota / max(len(titles), 1)) + 1
        for c in _sample_capped(pool, quota, per_doc, rng):
            others = [t for t in titles if t != c.metadata["title"]]
            out.append((c, group, "、".join(rng.sample(others, min(6, len(others))))))
    return out


def _item(type_: str, out: dict, chunks: list[Document]) -> dict:
    return {
        "type": type_,
        "question": out["question"],
        "reference": out["reference"],
        "groups": [{"sources": [c.metadata["source"]], "evidence": [c.page_content]} for c in chunks],
    }


def generate(chunks: list[Document], llm: BaseChatModel, seed: int = 2026, concurrency: int = 16) -> list[dict]:
    """阶段一：出题。发版说明只作为干扰项留在索引里，不拿来出题。"""
    rng = random.Random(seed)
    chunks = [c for c in chunks if not c.metadata["source"].startswith("releases/")]
    used: set[str] = set()  # 一个切片只出一道题
    items: list[dict] = []

    def run(type_: str, prompt, picked: list[Document], inputs: list[dict]) -> None:
        used.update(c.metadata["chunk_id"] for c in picked)
        outs = _generate(prompt, inputs, llm, concurrency)
        made = [_item(type_, o, [c]) for c, o in zip(picked, outs) if _valid(o)]
        items.extend(made)
        print(f"  {type_}: 候选 {len(picked)}，出题 {len(made)}")

    kw = _keyword_candidates(chunks, CANDIDATES["keyword"], rng)
    run("keyword", KEYWORD_PROMPT, [c for c, _ in kw], [{"chunk": c.page_content, "identifier": i} for c, i in kw])

    cf = [t for t in _confusable_candidates(chunks, rng) if t[0].metadata["chunk_id"] not in used]
    run(
        "confusable",
        CONFUSABLE_PROMPT,
        [c for c, _, _ in cf],
        [{"chunk": c.page_content, "title": c.metadata["title"], "group": g, "siblings": s} for c, g, s in cf],
    )

    pool = [
        c
        for c in chunks
        if len(c.page_content) >= MIN_LEN
        and c.metadata["chunk_id"] not in used
        and any(fnmatch(c.metadata["source"], p) for p in COLLOQUIAL_SOURCES)
    ]
    co = _sample_capped(pool, CANDIDATES["colloquial"], per_doc=6, rng=rng)
    run("colloquial", COLLOQUIAL_PROMPT, co, [{"chunk": c.page_content} for c in co])

    pool = [c for c in chunks if len(c.page_content) >= MIN_LEN and c.metadata["chunk_id"] not in used]
    si = _sample_capped(pool, CANDIDATES["simple"], per_doc=1, rng=rng)
    run("simple", SIMPLE_PROMPT, si, [{"chunk": c.page_content} for c in si])

    pairs = _multi_candidates(chunks, CANDIDATES["multi"], rng)
    outs = _generate(MULTI_PROMPT, [{"chunk_a": a.page_content, "chunk_b": b.page_content} for a, b in pairs], llm, concurrency)
    made = [_item("multi", o, [a, b]) for (a, b), o in zip(pairs, outs) if _valid(o)]
    items.extend(made)
    print(f"  multi: 候选 {len(pairs)}，出题 {len(made)}")
    return items


# ---------------------------------------------------------------- 阶段二：闭卷过滤

CLOSED_BOOK_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", "你是熟悉 TiDB 的工程师。不查任何资料，凭记忆简要回答问题；拿不准也请给出你认为最可能的答案。"),
        ("human", "{question}"),
    ]
)


def closed_book_filter(items: list[dict], llm: BaseChatModel, concurrency: int = 16) -> tuple[list[dict], list[dict]]:
    """让模型不看文档先答一遍，答对的题说明不需要检索，删掉。返回（保留的，删掉的）。"""
    answers = batch_strict(CLOSED_BOOK_PROMPT | llm | StrOutputParser(), [{"question": i["question"]} for i in items], concurrency)
    verdicts = batch_strict(
        JUDGE_PROMPT | llm | JsonOutputParser(),
        [{"question": i["question"], "reference": i["reference"], "answer": a} for i, a in zip(items, answers)],
        concurrency,
    )
    kept, dropped = [], []
    for item, answer, v in zip(items, answers, verdicts):
        if isinstance(v, dict) and v.get("correct") == 1:
            dropped.append({**item, "closed_book_answer": str(answer)})
        else:  # 答错，或者判卷结果格式不对：都保留
            kept.append(item)
    return kept, dropped


# ---------------------------------------------------------------- 阶段三之一：近似的不可回答题

NEAR_CATEGORIES = [
    "TiDB、TiKV、PD 源码层面的实现细节，例如具体的函数名、数据结构、代码目录",
    "商业和服务方面的信息，例如价格、认证考试、技术支持合同条款、公司组织",
    "文档没有覆盖的第三方软件集成，例如冷门的 ORM、BI 工具、中间件的具体配置步骤",
    "编造的、看起来合理但实际不存在的系统变量、配置项、SQL 语法或工具子命令，问它的默认值或用法",
    "具体硬件型号、具体云厂商机型或具体业务规模下的精确调优数值",
    "未来版本的开发计划、某个功能的设计讨论过程、历史上的内部决策原因",
]

NEAR_GEN_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "你在为 TiDB 文档问答系统出“应当拒答”的测试题。请列出 {n} 个和 TiDB 密切相关、"
            "但 TiDB 官方用户文档里大概率找不到答案的问题。\n"
            "方向：{category}\n"
            "要求：像真实用户会问的，具体而不空泛，彼此不重复。\n"
            "只输出 JSON 字符串数组。",
        ),
        ("human", "开始。"),
    ]
)

ANSWERABLE_CHECK_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "判断下面的文档片段里有没有能回答这个问题的内容。\n"
            "片段明确给出了答案，或者明确说明了“不支持”“不存在”这类结论，都算有；只是主题相关不算。\n"
            "只输出 JSON：{{\"answerable\": true 或 false}}",
        ),
        ("human", "问题：{question}\n\n文档片段：\n{candidates}"),
    ]
)


def _format_candidates(docs: list[Document]) -> str:
    return "\n\n".join(f"[{i}] {d.page_content[:1000]}" for i, d in enumerate(docs, 1))


def _pool_retrieve(questions: list[str], retrievers: list[BaseRetriever], concurrency: int) -> list[list[Document]]:
    """每道题把各路检索器的结果合并去重。"""
    merged: list[dict[str, Document]] = [{} for _ in questions]
    for r in retrievers:
        # 向量检索要调向量接口，它的限流比对话模型严，并发开小一些
        for bucket, docs in zip(merged, r.batch(questions, config={"max_concurrency": min(concurrency, 4)})):
            for d in docs:
                bucket.setdefault(d.metadata["chunk_id"], d)
    return [list(b.values()) for b in merged]


def near_unanswerable(
    llm: BaseChatModel, retrievers: list[BaseRetriever], n: int = 50, per_category: int = 24, concurrency: int = 16
) -> list[dict]:
    """先让模型提出候选问题，再用检索加判断确认知识库里确实没有答案，只保留确认过的。"""
    lists = batch_strict(
        NEAR_GEN_PROMPT | llm | JsonOutputParser(), [{"n": per_category, "category": c} for c in NEAR_CATEGORIES], concurrency
    )
    questions = list(dict.fromkeys(q for lst in lists if isinstance(lst, list) for q in lst if isinstance(q, str)))
    pools = _pool_retrieve(questions, retrievers, concurrency)
    checks = batch_strict(
        ANSWERABLE_CHECK_PROMPT | llm | JsonOutputParser(),
        [{"question": q, "candidates": _format_candidates(p)} for q, p in zip(questions, pools)],
        concurrency,
    )
    confirmed = [q for q, c in zip(questions, checks) if isinstance(c, dict) and c.get("answerable") is False]
    print(f"  unanswerable_near: 候选 {len(questions)}，确认无答案 {len(confirmed)}，取 {min(n, len(confirmed))}")
    random.Random(0).shuffle(confirmed)
    return [
        {"type": "unanswerable_near", "question": q, "reference": NO_ANSWER_REFERENCE, "groups": []}
        for q in confirmed[:n]
    ]


# ---------------------------------------------------------------- 阶段三之二：修正不唯一的标准答案

_POOL_RULES = (
    "必须是片段明确写出了这些事实才算；只是主题相关、只覆盖一小部分、或者要结合别的片段才行，都不算。宁缺毋滥。\n"
)

POOL_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "你在为检索评测补充标准答案。给出问题、参考答案和若干候选片段，逐个判断："
            "只看这一个片段，能否得出参考答案里的关键事实？\n" + _POOL_RULES
            + "只输出 JSON：{{\"ok\": [符合条件的片段编号]}}，都不符合就输出 {{\"ok\": []}}",
        ),
        ("human", "问题：{question}\n参考答案：{reference}\n\n候选片段：\n{candidates}"),
    ]
)

POOL_MULTI_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "你在为检索评测补充标准答案。这道题需要两处依据（依据 A 和依据 B）才能答全。"
            "逐个判断每个候选片段能否替代依据 A 或依据 B：即只看这一个片段，"
            "能否得出参考答案中来自该依据的那部分关键事实。\n" + _POOL_RULES
            + "只输出 JSON：{{\"A\": [能替代依据 A 的片段编号], \"B\": [能替代依据 B 的片段编号]}}",
        ),
        (
            "human",
            "问题：{question}\n参考答案：{reference}\n\n依据 A：\n{evidence_a}\n\n依据 B：\n{evidence_b}\n\n候选片段：\n{candidates}",
        ),
    ]
)


def pool_gold(items: list[dict], retrievers: list[BaseRetriever], llm: BaseChatModel, concurrency: int = 16) -> None:
    """对检索到、但不在标准答案里的切片，让模型判断它是否也能回答问题，能的话补进对应的组。

    这种做法叫 pooling：只能发现“现有检索器找得到”的其他正确答案。以后换了更强的检索方式，
    可能翻出新的正确切片而被算成错误，届时需要再跑一次这一步。
    """
    pools = _pool_retrieve([i["question"] for i in items], retrievers, concurrency)
    todo = []
    for item, pool in zip(items, pools):
        known = [e for g in item["groups"] for e in g["evidence"]]
        # 已经是标准答案的切片不用再判
        cands = [d for d in pool if all(evidence_coverage(e, [d.page_content]) < COVERED for e in known)]
        if cands:
            todo.append((item, cands))

    single = [(i, c) for i, c in todo if len(i["groups"]) == 1]
    double = [(i, c) for i, c in todo if len(i["groups"]) == 2]
    single_out = batch_strict(
        POOL_PROMPT | llm | JsonOutputParser(),
        [{"question": i["question"], "reference": i["reference"], "candidates": _format_candidates(c)} for i, c in single],
        concurrency,
    )
    double_out = batch_strict(
        POOL_MULTI_PROMPT | llm | JsonOutputParser(),
        [
            {
                "question": i["question"],
                "reference": i["reference"],
                "evidence_a": i["groups"][0]["evidence"][0],
                "evidence_b": i["groups"][1]["evidence"][0],
                "candidates": _format_candidates(c),
            }
            for i, c in double
        ],
        concurrency,
    )

    def add(group: dict, cands: list[Document], numbers) -> int:
        added = 0
        for n in numbers if isinstance(numbers, list) else []:
            if isinstance(n, int) and 1 <= n <= len(cands):
                doc = cands[n - 1]
                if doc.metadata["source"] not in group["sources"]:
                    group["sources"].append(doc.metadata["source"])
                group["evidence"].append(doc.page_content)
                added += 1
        return added

    for (item, cands), out in zip(single, single_out):
        item["pooled"] = add(item["groups"][0], cands, out.get("ok")) if isinstance(out, dict) else 0
    for (item, cands), out in zip(double, double_out):
        item["pooled"] = (
            add(item["groups"][0], cands, out.get("A")) + add(item["groups"][1], cands, out.get("B"))
            if isinstance(out, dict)
            else 0
        )


# ---------------------------------------------------------------- 收尾


def finalize(
    items: list[dict], llm: BaseChatModel, retrievers: list[BaseRetriever], concurrency: int = 16
) -> list[dict]:
    """阶段三：补不可回答题、修正标准答案、编号。"""
    pool_gold(items, retrievers, llm, concurrency)
    changed = sum(1 for i in items if i.get("pooled"))
    print(f"  标准答案修正：{changed} 道题补充了共 {sum(i.get('pooled', 0) for i in items)} 个等价切片")

    items = items + near_unanswerable(llm, retrievers, concurrency=concurrency)
    items += [
        {"type": "unanswerable_far", "question": q, "reference": NO_ANSWER_REFERENCE, "groups": []} for q in UNANSWERABLE
    ]
    order = {t: n for n, t in enumerate((*ANSWERABLE_TYPES, "unanswerable_near", "unanswerable_far"))}
    items.sort(key=lambda i: order[i["type"]])
    for n, item in enumerate(items, 1):
        item["id"] = f"v2-{n:04d}"
    return items

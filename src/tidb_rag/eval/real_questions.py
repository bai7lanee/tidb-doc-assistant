"""把论坛上已解决的帖子加工成评测题（题型 real）。

和模型出的题相比，真实问题的用词、长度、信息噪声都更接近线上情况，但论坛问题大多是具体环境里的故障排查，
官方文档并不能直接回答。所以按下面的流程筛选和标注：

1. 解析：从帖子里取出标题、首帖正文、采纳的回答，以及回答里引用的官方文档链接。代码块和日志替换成占位符。
2. 初筛（便宜）：只看问题和采纳的回答，让模型判断这是不是“查官方文档就能回答”的问题
   （用法、配置、概念、限制、已知行为），排除具体环境的故障诊断、bug 报告、闲聊等；
   同时从首帖里抽出用户的问题，尽量保留原话。
3. 标注（较贵）：为每道题收集候选切片，让模型判断哪些切片单独就能回答这个问题，并写出参考答案。
   候选切片有三个来源，尽量减少“只认现有检索器找得到的答案”这种偏差：
   - 用问题去检索（向量和 BM25 各取若干条）
   - 用采纳的回答去检索：回答里的说法往往和文档原文更接近
   - 采纳的回答里链接到的官方文档，取其中和回答最相关的几个切片
   没有任何切片能回答的题删掉。
4. 闭卷过滤：和模型出的题一样，不看文档也能答对的题删掉。

每一步删掉的题和理由都写进 eval/work/，可以复查。
"""

import html
import json
import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever

from ..retrieval import tokenize
from .dataset import batch_strict

_CODE = re.compile(r"<pre>.*?</pre>", re.DOTALL)
_ASIDE = re.compile(r"<aside.*?</aside>", re.DOTALL)  # 引用的其他帖子
_TAG = re.compile(r"<[^>]+>")
_SPACE = re.compile(r"[ \t　]+")
_BLANK_LINES = re.compile(r"\n\s*\n+")
_DOC_LINK = re.compile(r"https?://docs\.pingcap\.com/(?:zh/)?tidb/[^/\s\"'#?]+/([A-Za-z0-9_\-]+)")


def html_to_text(cooked: str) -> str:
    text = _CODE.sub("\n[代码或日志略]\n", cooked)
    text = _ASIDE.sub("", text)
    text = re.sub(r"<br\s*/?>|</p>|</li>", "\n", text)
    text = html.unescape(_TAG.sub("", text))
    text = _SPACE.sub(" ", text)
    return _BLANK_LINES.sub("\n", text).strip()


def parse_topic(raw: dict) -> dict | None:
    posts = raw["posts"]
    accepted = next((p for p in posts if p["accepted_answer"]), None)
    if accepted is None or not posts or accepted["post_number"] == 1:
        return None  # 采纳的回答不在已下载的前 20 楼里，或者采纳的是首帖本身
    return {
        "topic_id": raw["id"],
        "url": raw["url"],
        "created_at": raw["created_at"],
        "title": raw["title"],
        "body": html_to_text(posts[0]["cooked"])[:1500],
        "answer": html_to_text(accepted["cooked"])[:1500],
        "doc_slugs": list(dict.fromkeys(_DOC_LINK.findall(accepted["cooked"]))),
    }


def load_topics(raw_dir: Path) -> list[dict]:
    topics = []
    for path in sorted(raw_dir.glob("*.json")):
        parsed = parse_topic(json.loads(path.read_text(encoding="utf-8")))
        if parsed:
            topics.append(parsed)
    return topics


# ---------------------------------------------------------------- 初筛

SCREEN_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "你在为 TiDB 官方文档问答系统挑选测试题。下面是 TiDB 社区论坛上一个已解决的帖子：标题、提问正文和被采纳的回答。\n"
            "第一步，判断这个问题适不适合作为测试题。适合（keep=true）的条件：答案属于官方文档会写的内容，"
            "例如功能用法、配置项含义、默认值、使用限制、概念解释、操作步骤、已知的兼容性行为。\n"
            "不适合（keep=false）：需要分析具体日志或监控才能定位的故障；某个版本的 bug、要升级或打补丁才能解决的问题；"
            "采纳的回答只是“重启试试”“看日志”这类泛泛建议；问题本身含糊或者跟 TiDB 无关；闲聊和经验讨论。\n"
            "第二步，如果适合，从标题和正文中整理出用户的问题：尽量保留用户的原话和说法，只删掉环境信息模板、日志、代码和寒暄，"
            "一到三句话，不超过 120 字。不要换成文档里的术语，不要加入回答里的信息。\n"
            "只输出 JSON：{{\"keep\": true 或 false, \"question\": \"整理后的问题，不适合时留空\", \"reason\": \"一句话理由\"}}",
        ),
        ("human", "标题：{title}\n\n提问正文：\n{body}\n\n被采纳的回答：\n{answer}"),
    ]
)


def screen(topics: list[dict], llm: BaseChatModel, concurrency: int = 16) -> tuple[list[dict], list[dict]]:
    outs = batch_strict(SCREEN_PROMPT | llm | JsonOutputParser(), topics, concurrency)
    kept, dropped = [], []
    for t, o in zip(topics, outs):
        if isinstance(o, dict) and o.get("keep") and o.get("question"):
            kept.append({**t, "question": o["question"]})
        else:
            reason = o.get("reason", "") if isinstance(o, dict) else f"输出格式错误: {o}"
            dropped.append({**t, "stage": "screen", "reason": reason})
    return kept, dropped


# ---------------------------------------------------------------- 标注

LABEL_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "你在为检索评测标注标准答案。给出一个用户问题、社区里被采纳的回答，以及若干候选的官方文档片段。\n"
            "逐个判断：只看这一个片段，能否回答这个问题的核心（和采纳的回答一致，或者给出了文档里的正确说法）？\n"
            "只有片段明确写出了关键事实才算；只是主题相关、只沾了一点边，都不算。宁缺毋滥。\n"
            "如果至少有一个片段能回答，再根据这些片段写一个参考答案：不超过 150 字，只写片段里有的事实，可以参考采纳的回答组织语言。\n"
            "只输出 JSON：{{\"ok\": [能回答的片段编号], \"reference\": \"参考答案，ok 为空时留空\"}}",
        ),
        ("human", "用户问题：{question}\n\n被采纳的回答：\n{answer}\n\n候选片段：\n{candidates}"),
    ]
)


def _doc_chunks(slug: str, answer: str, by_stem: dict[str, list[Document]], n: int = 3) -> list[Document]:
    """回答里链接的文档中，和回答用词重合最多的 n 个切片。"""
    words = set(tokenize(answer))
    chunks = by_stem.get(slug, [])
    return sorted(chunks, key=lambda c: len(words & set(tokenize(c.page_content))), reverse=True)[:n]


def _candidates(topics: list[dict], retrievers: list[BaseRetriever], all_chunks: list[Document], limit: int = 20):
    by_stem: dict[str, list[Document]] = {}
    for c in all_chunks:
        by_stem.setdefault(Path(c.metadata["source"]).stem, []).append(c)

    pools: list[dict[str, Document]] = [{} for _ in topics]
    for field in ("question", "answer"):
        queries = [t[field][:500] for t in topics]
        for r in retrievers:
            # 向量检索要调向量接口，限流比对话模型严，并发开小一些
            for pool, docs in zip(pools, r.batch(queries, config={"max_concurrency": 4})):
                for d in docs:
                    pool.setdefault(d.metadata["chunk_id"], d)
    for t, pool in zip(topics, pools):
        for slug in t["doc_slugs"]:
            for d in _doc_chunks(slug, t["answer"], by_stem):
                pool.setdefault(d.metadata["chunk_id"], d)
    return [list(p.values())[:limit] for p in pools]


def label(
    topics: list[dict], retrievers: list[BaseRetriever], all_chunks: list[Document], llm: BaseChatModel, concurrency: int = 16
) -> tuple[list[dict], list[dict]]:
    pools = _candidates(topics, retrievers, all_chunks)
    inputs = [
        {
            "question": t["question"],
            "answer": t["answer"],
            "candidates": "\n\n".join(f"[{i}] {d.page_content[:900]}" for i, d in enumerate(pool, 1)),
        }
        for t, pool in zip(topics, pools)
    ]
    outs = batch_strict(LABEL_PROMPT | llm | JsonOutputParser(), inputs, concurrency)

    items, dropped = [], []
    for t, pool, o in zip(topics, pools, outs):
        numbers = o.get("ok") if isinstance(o, dict) else None
        chosen = [pool[n - 1] for n in numbers or [] if isinstance(n, int) and 1 <= n <= len(pool)]
        if not chosen or not o.get("reference"):
            dropped.append({**t, "stage": "label", "reason": "候选片段中没有能回答的"})
            continue
        items.append(
            {
                "type": "real",
                "question": t["question"],
                "reference": o["reference"],
                # 所有选中的切片互相等价，取到任意一个就算命中
                "groups": [
                    {
                        "sources": list(dict.fromkeys(d.metadata["source"] for d in chosen)),
                        "evidence": [d.page_content for d in chosen],
                    }
                ],
                "origin": {"url": t["url"], "title": t["title"], "created_at": t["created_at"]},
            }
        )
    return items, dropped

"""跑评测：对评测集里每道题执行问答链，计算检索指标，并让大模型给答案打分。"""

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable

from .dataset import batch_strict
from .metrics import evidence_recall, retrieval_scores

# 阅卷提示词的版本。改动提示词时递增，并写进评测结果的 config，不同版本的答案正确率不能直接比较。
# v1：要求回答包含参考答案的全部关键事实。复核 162 道题发现偏严：参考答案里问题没问到的附带细节，
#     系统没提也被判错（122 道判错的题里有 21 道属于这种情况）。
# v2：先看问题实际问了什么，只要求答出问题问到的每一点。
JUDGE_VERSION = "v2"

JUDGE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "你是阅卷人，判断系统回答是否答对了用户的问题。参考答案是出题人写的标准答案，用来核对事实。\n"
            "第一步，看问题实际问了哪几点。参考答案里可能写了问题没问到的附带说明（例如版本历史、额外的注意事项、"
            "延伸步骤），系统没提这些不扣分。\n"
            "第二步，逐点核对：\n"
            "判为正确（1）：问题问到的每一点系统都答出来了，且与参考答案的事实一致、没有矛盾。"
            "措辞保守（如“片段未明确说明”）但实际给出了正确结论，也算答出来了。多写了正确的内容不扣分。\n"
            "判为错误（0）：问题问到的某一点没答、答错，或与参考答案矛盾；或者参考答案有内容而系统说没找到、没给出结论。\n"
            "不可回答题：如果参考答案说明知识库中没有相关内容，系统明确表示未找到就算正确；"
            "说明未找到之后补充一些相关但不冒充答案的文档信息，也算正确；直接给出针对问题的具体答案算错误。\n"
            "只输出 JSON：{{\"correct\": 0 或 1, \"reason\": \"一句话理由\"}}",
        ),
        ("human", "问题：{question}\n\n参考答案：{reference}\n\n系统回答：{answer}"),
    ]
)


def run_eval(testset: list[dict], chain: Runnable, judge_llm: BaseChatModel, concurrency: int = 8) -> list[dict]:
    """返回逐题结果。chain 的输入输出约定见 chain.build_chain。"""
    cfg = {"max_concurrency": concurrency}
    outputs = chain.batch([{"question": t["question"]} for t in testset], config=cfg)

    verdicts = batch_strict(
        JUDGE_PROMPT | judge_llm | JsonOutputParser(),
        [{"question": t["question"], "reference": t["reference"], "answer": o["answer"]} for t, o in zip(testset, outputs)],
        concurrency,
    )

    results = []
    for t, o, v in zip(testset, outputs, verdicts):
        row = _retrieval_row(t, o["docs"])
        row["answer"] = o["answer"]
        # 阅卷失败（返回的不是合法 JSON）记为 None，汇总时不计入，而不是当成错误
        row["correct"] = v.get("correct") if isinstance(v, dict) else None
        row["judge_reason"] = v.get("reason", "") if isinstance(v, dict) else f"阅卷失败: {v}"
        results.append(row)
    return results


def run_retrieval_eval(testset: list[dict], retriever: BaseRetriever, concurrency: int = 8) -> list[dict]:
    """只测检索：不生成答案、不阅卷，几秒到几十秒跑完，适合调检索参数时反复用。"""
    testset = [t for t in testset if t["groups"]]  # 不可回答的题没有检索指标
    docs_list = retriever.batch([t["question"] for t in testset], config={"max_concurrency": concurrency})
    return [{**_retrieval_row(t, docs), "correct": None} for t, docs in zip(testset, docs_list)]


def _retrieval_row(t: dict, docs: list[Document]) -> dict:
    sources = [d.metadata["source"] for d in docs]
    row = {
        "id": t["id"],
        "type": t["type"],
        "question": t["question"],
        "reference": t["reference"],
        "gold_sources": [g["sources"] for g in t["groups"]],
        "retrieved_sources": sources,
    }
    if t["groups"]:  # 不可回答的问题没有标准答案组，不算检索指标
        row.update(retrieval_scores(sources, [g["sources"] for g in t["groups"]]))
        row["evidence_recall"] = evidence_recall(
            [g["evidence"] for g in t["groups"]], [d.page_content for d in docs]
        )
    return row


def summarize(results: list[dict]) -> dict[str, dict]:
    """按题型汇总，外加一行总体。"""
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        groups[r["type"]].append(r)
    groups["all"] = results

    summary = {}
    for name, rows in groups.items():
        line: dict = {"n": len(rows)}
        for metric in ("hit", "recall", "mrr", "evidence_recall"):
            values = [r[metric] for r in rows if metric in r]
            line[metric] = round(mean(values), 3) if values else None
        judged = [r["correct"] for r in rows if r["correct"] is not None]
        line["correct"] = round(mean(judged), 3) if judged else None
        line["judge_failed"] = len(rows) - len(judged)
        summary[name] = line
    return summary


def format_summary(summary: dict[str, dict]) -> str:
    def cell(v) -> str:
        return "   -  " if v is None else f"{v:6.3f}"

    lines = [f"{'题型':<17}{'题数':>4}  {'文档命中':>5} {'文档召回':>5} {'MRR':>6} {'证据召回':>5} {'答案正确率':>6}"]
    for name, s in summary.items():
        lines.append(
            f"{name:<19}{s['n']:>4}  {cell(s['hit'])}  {cell(s['recall'])}  {cell(s['mrr'])}"
            f"  {cell(s['evidence_recall'])}  {cell(s['correct'])}"
        )
    return "\n".join(lines)


def save_results(results: list[dict], summary: dict, path: Path, config: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"config": config, "summary": summary, "results": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

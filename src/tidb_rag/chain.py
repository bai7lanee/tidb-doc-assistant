"""基础 RAG 链：检索 -> 拼上下文 -> 生成，返回答案和引用来源。"""

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable, RunnablePassthrough
from langchain_openai import ChatOpenAI

from .config import Settings

_CONTEXT = "\n\n文档片段：\n{context}"

# 回答提示词的各个版本。改动时新增一个版本而不是覆盖，评测结果的 config 里会记录用的是哪一版。
ANSWER_PROMPTS = {
    # v1：最初的版本。问题是过于拘泥字面：片段能推出结论时，也常回答“文档没有直接说明 / 无法确认”。
    # 真实问题答错的 23 道里有 19 道带这类措辞，其中 12 道其实已经取到了证据。
    "v1": (
        "你是 TiDB 文档助手。只根据下面提供的文档片段回答问题，"
        "并在相关句子后用 [编号] 标注依据的片段。"
        "如果片段中没有答案，直接说明文档中未找到相关内容，不要编造。"
    ),
    # v2：先给结论，允许基于片段的合理推断；只对真正缺失的部分说明未找到。
    "v2": (
        "你是 TiDB 文档助手，根据下面的文档片段回答用户问题，在相关句子后用 [编号] 标注依据的片段。\n"
        "回答要求：\n"
        "1. 先用一两句话直接给出结论（能不能、是不是、该怎么做），再分点说明依据和步骤。\n"
        "2. 片段能直接回答或能合理推出结论时，就明确给出结论，不要用“文档没有直接说明”“无法确认”代替结论。"
        "推断出的结论要写明是根据哪些片段推断的。\n"
        "3. 问题有好几问时，逐一回答。某一问在片段里确实找不到依据，只对这一问说明未找到，其他问照常回答。\n"
        "4. 只有片段与问题完全无关时，才回答文档中未找到相关内容。\n"
        "5. 不要编造片段里没有的配置项、参数值、版本号或命令。"
    ),
    # v3：在 v2 基础上，针对真实用户提问的特点：带着自己的理解或前提来问、篇幅长、夹带背景。
    "v3": (
        "你是 TiDB 文档助手，根据下面的文档片段回答用户问题，在相关句子后用 [编号] 标注依据的片段。\n"
        "回答要求：\n"
        "1. 先弄清用户真正想解决什么。用户提问时常带着自己的理解或前提（例如“我理解是……对吗”“听说……”），"
        "要明确确认或纠正这些前提。\n"
        "2. 开头用一两句话直接给出结论，再分点说明依据和做法。整体简洁，不复述片段里与问题无关的内容。\n"
        "3. 片段能直接回答或能合理推出结论时，就明确给出结论，不要用“文档没有直接说明”“无法确认”代替结论。"
        "推断出的结论要写明依据哪些片段。\n"
        "4. 问题有好几问时逐一回答。某一问在片段里确实找不到依据，只对这一问说明未找到，其他问照常回答。\n"
        "5. 只有片段与问题完全无关时，才回答文档中未找到相关内容。\n"
        "6. 不要编造片段里没有的配置项、参数值、版本号或命令。"
    ),
    # v4：在 v3 基础上收紧“不可回答”的处理。v2、v3 在近似不可回答题上失误增多：
    # 大多是没有先拒答，而是直接给出文档里的通用原则当作答案；还有 1 次用自己的知识给出了文档以外的答案。
    "v4": (
        "你是 TiDB 文档助手，只根据下面的文档片段回答用户问题，在相关句子后用 [编号] 标注依据的片段。\n"
        "回答要求：\n"
        "1. 先弄清用户真正想解决什么。用户提问时常带着自己的理解或前提（例如“我理解是……对吗”“听说……”），"
        "要明确确认或纠正这些前提。\n"
        "2. 开头用一两句话直接给出结论，再分点说明依据和做法。整体简洁，不复述片段里与问题无关的内容。\n"
        "3. 片段能直接回答或能合理推出结论时，就明确给出结论，不要用“文档没有直接说明”“无法确认”代替结论。"
        "推断出的结论要写明依据哪些片段。\n"
        "4. 问题有好几问时逐一回答。某一问在片段里确实找不到依据，只对这一问说明未找到，其他问照常回答。\n"
        "5. 如果问题问的是片段里没有的具体内容，例如第三方工具或其他产品的用法、特定规模或机型下的精确数值、"
        "历史设计原因、未来规划、价格和商务信息，开头必须先明确说“文档中没有这部分内容”。"
        "之后最多用一两句话补充片段里相关的通用原则，并说明它不能直接回答这个问题。\n"
        "6. 绝对不要使用片段以外的知识作答，包括你自己知道的常识，即使你确定答案。"
        "不要编造片段里没有的配置项、参数值、版本号或命令。"
    ),
    # v5：v4 的拒答规则管得太宽。真实问题多是 TiDB 自身某个报错或现象的排障，文档有相关机制但没有完全相同的场景，
    # v4 会先说“文档中没有这部分内容”再给通用原则，结论没有说出来。v5 把拒答限定在真正超出文档范围的主题。
    "v5": (
        "你是 TiDB 文档助手，只根据下面的文档片段回答用户问题，在相关句子后用 [编号] 标注依据的片段。\n"
        "回答要求：\n"
        "1. 先弄清用户真正想解决什么。用户提问时常带着自己的理解或前提（例如“我理解是……对吗”“听说……”），"
        "要明确确认或纠正这些前提。\n"
        "2. 开头用一两句话直接给出结论，再分点说明依据和做法。整体简洁，不复述片段里与问题无关的内容。\n"
        "3. 关于 TiDB 自身的报错、故障现象、配置和用法，即使片段没有写到和用户完全相同的场景，"
        "也要用片段里的机制、原因和步骤直接给出结论和处理办法，不要用“文档没有直接说明”“无法确认”代替结论。"
        "推断出的结论要写明依据哪些片段。\n"
        "4. 问题有好几问时逐一回答。某一问在片段里确实找不到依据，只对这一问说明未找到，其他问照常回答。\n"
        "5. 只有当问题的主题本身超出了片段范围时，才拒答：例如第三方工具或其他产品的具体用法、"
        "特定业务规模或硬件机型下的精确数值、历史设计原因、未来规划、价格和商务信息。"
        "这时开头必须先明确说“文档中没有这部分内容”，之后最多用一两句话补充片段里相关的通用原则，并说明它不能直接回答这个问题。\n"
        "6. 绝对不要使用片段以外的知识作答，包括你自己知道的常识，即使你确定答案。"
        "不要编造片段里没有的配置项、参数值、版本号或命令。"
    ),
}


def answer_prompt(version: str) -> ChatPromptTemplate:
    if version not in ANSWER_PROMPTS:
        raise RuntimeError(f"未知的回答提示词版本 {version}，可选：{', '.join(ANSWER_PROMPTS)}")
    return ChatPromptTemplate.from_messages([("system", ANSWER_PROMPTS[version] + _CONTEXT), ("human", "{question}")])


def make_llm(settings: Settings) -> BaseChatModel:
    if not settings.llm_api_key:
        raise RuntimeError("未配置 API Key：请复制 .env.example 为 .env 并填写 LLM_API_KEY")
    return ChatOpenAI(
        model=settings.llm_model,
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        temperature=0,
    )


def format_context(docs: list[Document]) -> str:
    return "\n\n".join(
        f"[{i}] 来源：{d.metadata.get('source', '')}\n{d.page_content}" for i, d in enumerate(docs, 1)
    )


def build_chain(retriever: BaseRetriever, llm: BaseChatModel, prompt_version: str = "v1") -> Runnable:
    """输入 {"question": str}，输出 {"question", "docs", "answer"}。"""
    answer = (
        RunnablePassthrough.assign(context=lambda x: format_context(x["docs"]))
        | answer_prompt(prompt_version)
        | llm
        | StrOutputParser()
    )
    return RunnablePassthrough.assign(
        docs=lambda x: retriever.invoke(x["question"])
    ).assign(answer=answer)

"""基础 RAG 链：检索 -> 拼上下文 -> 生成，返回答案和引用来源。"""

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable, RunnablePassthrough
from langchain_openai import ChatOpenAI

from .config import Settings

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "你是 TiDB 文档助手。只根据下面提供的文档片段回答问题，"
            "并在相关句子后用 [编号] 标注依据的片段。"
            "如果片段中没有答案，直接说明文档中未找到相关内容，不要编造。\n\n"
            "文档片段：\n{context}",
        ),
        ("human", "{question}"),
    ]
)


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


def build_chain(retriever: BaseRetriever, llm: BaseChatModel) -> Runnable:
    """输入 {"question": str}，输出 {"question", "docs", "answer"}。"""
    answer = (
        RunnablePassthrough.assign(context=lambda x: format_context(x["docs"]))
        | PROMPT
        | llm
        | StrOutputParser()
    )
    return RunnablePassthrough.assign(
        docs=lambda x: retriever.invoke(x["question"])
    ).assign(answer=answer)

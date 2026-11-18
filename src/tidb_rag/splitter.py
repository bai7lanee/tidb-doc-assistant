"""切分：先按 Markdown 标题切，再对过长的小节按长度切。"""

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from .config import Settings

_HEADERS = [("#", "h1"), ("##", "h2"), ("###", "h3")]


def split_documents(docs: list[Document], settings: Settings) -> list[Document]:
    header_splitter = MarkdownHeaderTextSplitter(_HEADERS, strip_headers=True)
    size_splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", "。", "；", " ", ""],
    )

    chunks: list[Document] = []
    for doc in docs:
        sections = header_splitter.split_text(doc.page_content)
        for i, piece in enumerate(size_splitter.split_documents(sections)):
            headers = [piece.metadata[k] for _, k in _HEADERS if k in piece.metadata]
            section = " > ".join(headers)
            # 把标题路径写回正文：小节正文往往不再出现主题词，缺了它向量检索容易丢上下文
            prefix = f"【{doc.metadata['title']}】{section}\n" if section else f"【{doc.metadata['title']}】\n"
            chunks.append(
                Document(
                    page_content=prefix + piece.page_content,
                    metadata={**doc.metadata, "section": section, "chunk_id": f"{doc.metadata['source']}#{i}"},
                )
            )
    return chunks

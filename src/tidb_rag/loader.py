"""加载 TiDB 文档：解析 front matter，生成带来源信息的 Document。"""

import re
from fnmatch import fnmatch
from pathlib import Path

from langchain_core.documents import Document

from .config import Settings

_FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_HTML_TAG = re.compile(r"</?(span|div|a|img|br|CustomContent|SimpleTab)[^>]*>")


def _parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    """只取 title / summary 两个字段，避免为此引入 YAML 依赖。"""
    match = _FRONT_MATTER.match(text)
    if not match:
        return {}, text
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        key, sep, value = line.partition(":")
        if sep and key.strip() in ("title", "summary"):
            meta[key.strip()] = value.strip().strip("'\"")
    return meta, text[match.end() :]


def _is_excluded(rel: Path, patterns: tuple[str, ...]) -> bool:
    """模式既可以匹配完整相对路径（releases/**），也可以只匹配文件名（TOC*.md）。"""
    return any(fnmatch(rel.as_posix(), p) or fnmatch(rel.name, p) for p in patterns)


def load_documents(settings: Settings, limit: int | None = None) -> list[Document]:
    root = settings.docs_dir
    if not root.exists():
        raise FileNotFoundError(f"找不到文档目录 {root}，请先运行 `tidb-rag fetch`")

    docs: list[Document] = []
    for path in sorted(root.rglob("*.md")):
        rel = path.relative_to(root)
        # 以 . 开头的目录（.git、.github、.agents 等）是仓库维护文件，不是产品文档
        if any(part.startswith(".") for part in rel.parts) or _is_excluded(rel, settings.exclude_globs):
            continue
        meta, body = _parse_front_matter(path.read_text(encoding="utf-8"))
        body = _HTML_TAG.sub("", body).strip()
        if not body:
            continue
        slug = rel.with_suffix("").as_posix()
        docs.append(
            Document(
                page_content=body,
                metadata={
                    "source": rel.as_posix(),
                    "title": meta.get("title", rel.stem),
                    "summary": meta.get("summary", ""),
                    # 官网 URL 只用文件名，不带目录
                    "url": f"{settings.docs_site}/{slug.rsplit('/', 1)[-1]}",
                },
            )
        )
        if limit and len(docs) >= limit:
            break
    return docs

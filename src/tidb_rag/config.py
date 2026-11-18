"""集中管理配置：全部从环境变量或项目根目录的 .env 读取。"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    # 对话模型（任何兼容 OpenAI 接口的服务都可以）
    llm_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    llm_api_key: str = ""
    llm_model: str = "qwen-plus"

    # 向量模型；key 留空时复用 llm_api_key
    embed_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    embed_api_key: str = ""
    embed_model: str = "text-embedding-v4"
    embed_batch_size: int = 10  # 通义的向量接口单次最多 10 条

    # 知识库
    docs_repo: str = "https://github.com/pingcap/docs-cn.git"
    docs_dir: Path = PROJECT_ROOT / "data" / "docs-cn"
    docs_site: str = "https://docs.pingcap.com/zh/tidb/stable"
    # 排除目录、贡献说明、文档模板等不是产品文档的文件。
    # 发版说明（releases/）起初也被排除，后来加了回来：它们和正式文档内容相近，
    # 是天然的干扰项，能让检索评测更接近真实难度。
    exclude_globs: tuple[str, ...] = (
        "resources/**",
        "TOC*.md",
        "README.md",
        "CONTRIBUTING.md",
        "_*.md",
        "credits.md",
    )

    # 切分
    chunk_size: int = 800
    chunk_overlap: int = 100

    # 索引与检索
    index_dir: Path = PROJECT_ROOT / "data" / "index" / "chroma"
    collection: str = "tidb_docs"
    # 给模型几条依据。从 5 改为 8：开发集答案正确率两遍平均从 0.847 提高到 0.892，
    # 跨文档题和真实问题提升最多（两遍一致变好 21 题、变差 1 题）
    top_k: int = 8
    retriever_mode: str = "hybrid"  # vector / bm25 / hybrid
    fetch_k: int = 20  # 混合检索时每一路先取多少候选
    bm25_path: Path = PROJECT_ROOT / "data" / "index" / "bm25.pkl"
    # 重排序：可选 qwen3-rerank、gte-rerank-v2（阿里云百炼，复用向量模型的 Key），设为空字符串表示不重排序。
    # 默认 qwen3-rerank：开发集上答案正确率两遍平均从 0.792 提高到 0.847（gte-rerank-v2 基本没有效果）。
    rerank_model: str = "qwen3-rerank"
    rerank_candidates: int = 20  # 先取多少条候选交给重排序模型
    # 回答提示词版本，见 chain.py 的 ANSWER_PROMPTS。v5 在真实问题上 0.520 -> 0.680，不可回答题保持全对
    answer_prompt: str = "v5"

    # 问题复杂度路由（见 routing.py）：复杂问题拆成子问题分别检索。默认开启（项目决定）。
    # 实测：在 top_k=8 的基础上答案正确率 0.888，与不路由的 0.892 无显著差别；检索延迟中位数从 0.6s 增加到 2.7s。
    # 需要低延迟时可设 ROUTE=false
    route: bool = True
    route_per_query: int = 3  # 复杂问题里，原问题和每个子问题各取几条
    route_max_chunks: int = 8  # 复杂问题合并后最多给模型几条依据

    # 可选的外部存储，不配置时项目照常运行（见 cache.py、db.py）
    redis_url: str = ""  # 向量缓存，例如 redis://localhost:6379/0
    mysql_url: str = ""  # 切片清单和评测结果，例如 mysql://user:pass@127.0.0.1:3306/tidb_rag

    # 评测：评测集和结果放在 eval/ 下并提交到 git，这样不同版本的指标可以对比
    eval_dir: Path = PROJECT_ROOT / "eval"
    eval_concurrency: int = 8

    testset_version: str = "v2"

    def testset_path(self, version: str | None = None) -> Path:
        return self.eval_dir / f"testset-{version or self.testset_version}.jsonl"

    def results_dir(self, version: str | None = None) -> Path:
        return self.eval_dir / "results" / (version or self.testset_version)

    @property
    def embed_key(self) -> str:
        return self.embed_api_key or self.llm_api_key


@lru_cache
def get_settings() -> Settings:
    return Settings()

"""MySQL：存切片清单（用于增量建索引）和评测结果（用于用 SQL 查询和对比）。

两件事都是“账本”，不参与检索和回答本身，所以不改变效果：
- 切片清单（chunks、documents 表）：记录当前索引里每个切片的内容哈希。重建索引时和新切出来的切片对比，
  只对新增或内容变化的切片向量化，删除已经不存在的切片。
- 评测结果（eval_runs、eval_results 表）：每次 `tidb-rag eval` 跑完自动写入，原来的 JSON 文件照常保留并提交到 git。

不配置 MYSQL_URL 时，这个模块完全不会被调用，项目行为和以前一样。
"""

import hashlib
import json
from contextlib import contextmanager
from datetime import datetime
from urllib.parse import unquote, urlparse

from langchain_core.documents import Document

SCHEMA = [
    """CREATE TABLE IF NOT EXISTS documents (
        source        VARCHAR(255) PRIMARY KEY COMMENT '文档相对路径',
        title         VARCHAR(512),
        url           VARCHAR(512),
        chunk_count   INT,
        docs_commit   CHAR(40) COMMENT '索引时的 docs-cn 提交',
        updated_at    DATETIME
    ) COMMENT='当前索引里的文档'""",
    """CREATE TABLE IF NOT EXISTS chunks (
        chunk_id      VARCHAR(300) PRIMARY KEY,
        source        VARCHAR(255) NOT NULL,
        section       TEXT,
        content_hash  CHAR(40) NOT NULL COMMENT '正文加元数据的 SHA-1，变了就要重新向量化',
        chars         INT,
        docs_commit   CHAR(40),
        indexed_at    DATETIME,
        INDEX idx_source (source)
    ) COMMENT='当前索引里的切片清单'""",
    """CREATE TABLE IF NOT EXISTS eval_runs (
        run_id          INT AUTO_INCREMENT PRIMARY KEY,
        testset         VARCHAR(16) NOT NULL,
        name            VARCHAR(128) NOT NULL,
        split           VARCHAR(16),
        types           VARCHAR(255) COMMENT '只跑了部分题型时记录题型，全量为空',
        retriever_mode  VARCHAR(16),
        rerank_model    VARCHAR(64),
        top_k           INT,
        route           TINYINT,
        answer_prompt   VARCHAR(16),
        judge_version   VARCHAR(16),
        docs_commit     CHAR(40),
        n               INT COMMENT '题数',
        accuracy        DOUBLE COMMENT '答案正确率，只测检索时为空',
        evidence_recall DOUBLE,
        config          JSON,
        summary         JSON,
        created_at      DATETIME,
        UNIQUE KEY uk_run (testset, name)
    ) COMMENT='每次评测一行'""",
    """CREATE TABLE IF NOT EXISTS eval_results (
        run_id          INT NOT NULL,
        question_id     VARCHAR(16) NOT NULL,
        type            VARCHAR(32),
        correct         TINYINT NULL COMMENT '1 对 0 错，只测检索或阅卷失败时为空',
        hit             DOUBLE NULL,
        doc_recall      DOUBLE NULL,
        mrr             DOUBLE NULL,
        evidence_recall DOUBLE NULL,
        retrieved       JSON COMMENT '检索到的文档路径，按排名',
        route           JSON COMMENT '路由结果：简单或复杂，以及拆出的子问题',
        answer          MEDIUMTEXT,
        judge_reason    TEXT,
        PRIMARY KEY (run_id, question_id),
        INDEX idx_question (question_id),
        CONSTRAINT fk_run FOREIGN KEY (run_id) REFERENCES eval_runs(run_id) ON DELETE CASCADE
    ) COMMENT='每次评测的逐题结果'""",
]


def chunk_hash(chunk: Document) -> str:
    """正文和元数据一起算哈希：标题、小节或链接变了，Chroma 里存的元数据也要更新。"""
    meta = json.dumps(chunk.metadata, ensure_ascii=False, sort_keys=True)
    return hashlib.sha1((chunk.page_content + "\n" + meta).encode("utf-8")).hexdigest()


class Database:
    def __init__(self, url: str):
        import pymysql

        u = urlparse(url)
        self._args = dict(
            host=u.hostname or "127.0.0.1",
            port=u.port or 3306,
            user=unquote(u.username or ""),
            password=unquote(u.password or ""),
            database=u.path.lstrip("/"),
            charset="utf8mb4",
            autocommit=False,
        )
        self._pymysql = pymysql

    @contextmanager
    def cursor(self):
        conn = self._pymysql.connect(**self._args)
        try:
            with conn.cursor() as cur:
                yield cur
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self.cursor() as cur:
            for sql in SCHEMA:
                cur.execute(sql)

    # ---------------------------------------------------------------- 切片清单

    def chunk_hashes(self) -> dict[str, str]:
        with self.cursor() as cur:
            cur.execute("SELECT chunk_id, content_hash FROM chunks")
            return dict(cur.fetchall())

    def apply_chunk_changes(
        self, upserts: list[Document], deletes: list[str], docs: list[Document], docs_commit: str
    ) -> None:
        """把本次同步的结果写进清单。文档表整体重写（只有一千多行），切片表按增删改更新。"""
        now = datetime.now()
        with self.cursor() as cur:
            for start in range(0, len(deletes), 1000):
                part = deletes[start : start + 1000]
                cur.execute(f"DELETE FROM chunks WHERE chunk_id IN ({','.join(['%s'] * len(part))})", part)
            rows = [
                (c.metadata["chunk_id"], c.metadata["source"], c.metadata.get("section", ""), chunk_hash(c),
                 len(c.page_content), docs_commit, now)
                for c in upserts
            ]
            cur.executemany(
                "INSERT INTO chunks (chunk_id, source, section, content_hash, chars, docs_commit, indexed_at) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s) AS new ON DUPLICATE KEY UPDATE source=new.source, "
                "section=new.section, content_hash=new.content_hash, chars=new.chars, "
                "docs_commit=new.docs_commit, indexed_at=new.indexed_at",
                rows,
            )
            cur.execute("SELECT source, COUNT(*) FROM chunks GROUP BY source")
            counts = dict(cur.fetchall())
            cur.execute("DELETE FROM documents")
            cur.executemany(
                "INSERT INTO documents (source, title, url, chunk_count, docs_commit, updated_at) "
                "VALUES (%s,%s,%s,%s,%s,%s)",
                [(d.metadata["source"], d.metadata["title"][:512], d.metadata["url"][:512],
                  counts.get(d.metadata["source"], 0), docs_commit, now) for d in docs],
            )

    def reset_chunks(self) -> None:
        with self.cursor() as cur:
            cur.execute("DELETE FROM chunks")
            cur.execute("DELETE FROM documents")

    # ---------------------------------------------------------------- 评测结果

    def save_eval_run(self, testset: str, name: str, config: dict, summary: dict, results: list[dict],
                      created_at: datetime | None = None) -> int:
        """同名的评测会被覆盖（与 --force 覆盖 JSON 文件的行为一致）。返回 run_id。"""
        overall = summary.get("all", {})
        types = config.get("types")
        with self.cursor() as cur:
            cur.execute("DELETE FROM eval_runs WHERE testset=%s AND name=%s", (testset, name))
            cur.execute(
                "INSERT INTO eval_runs (testset, name, split, types, retriever_mode, rerank_model, top_k, route, "
                "answer_prompt, judge_version, docs_commit, n, accuracy, evidence_recall, config, summary, created_at) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                (
                    testset, name, config.get("split"), ",".join(types) if types else None,
                    config.get("retriever_mode"), config.get("rerank_model"), config.get("top_k"),
                    None if config.get("route") is None else int(bool(config.get("route"))),
                    config.get("answer_prompt"), config.get("judge_version"), config.get("docs_commit"),
                    overall.get("n"), overall.get("correct"), overall.get("evidence_recall"),
                    json.dumps(config, ensure_ascii=False), json.dumps(summary, ensure_ascii=False),
                    created_at or datetime.now(),
                ),
            )
            run_id = cur.lastrowid
            rows = [
                (
                    run_id, r["id"], r["type"], r.get("correct"), r.get("hit"), r.get("recall"), r.get("mrr"),
                    r.get("evidence_recall"), json.dumps(r.get("retrieved_sources", []), ensure_ascii=False),
                    json.dumps(r["route"], ensure_ascii=False) if r.get("route") else None,
                    r.get("answer"), r.get("judge_reason"),
                )
                for r in results
            ]
            cur.executemany(
                "INSERT INTO eval_results (run_id, question_id, type, correct, hit, doc_recall, mrr, "
                "evidence_recall, retrieved, route, answer, judge_reason) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                rows,
            )
        return run_id

    def query(self, sql: str, args: tuple | None = None) -> tuple[list[str], list[tuple]]:
        with self.cursor() as cur:
            # 没有参数时传 None，pymysql 就不会把 SQL 里的 %（例如 LIKE 'a%'）当成占位符
            cur.execute(sql, args)
            cols = [d[0] for d in cur.description] if cur.description else []
            return cols, list(cur.fetchall())


def plan_sync(current: dict[str, str], known: dict[str, str]) -> tuple[list[str], list[str], int]:
    """对比新切出来的切片和清单：返回（需要写入的 chunk_id，需要删除的 chunk_id，未变化的数量）。"""
    upserts = [cid for cid, h in current.items() if known.get(cid) != h]
    deletes = [cid for cid in known if cid not in current]
    return upserts, deletes, len(current) - len(upserts)

"""命令行入口。运行 `tidb-rag -h` 查看全部子命令。"""

import argparse
import json
import subprocess
import sys
from collections import Counter
from statistics import mean

from .chain import build_chain, make_llm
from .config import get_settings
from .eval import build_v2
from .eval.compare import compare, format_comparison
from .eval import asktug, judge_check, real_questions, review
from .eval.dataset import load_testset, save_testset
from .eval.runner import JUDGE_VERSION, format_summary, run_eval, run_retrieval_eval, save_results, summarize
from .eval.split import assign_split, filter_split, split_counts, testset_meta
from .index import (
    adopt_index,
    build_index,
    docs_version,
    make_embeddings,
    read_index_meta,
    record_index_build,
    sync_index,
)
from .retrieval import MODES, BM25Index, make_retriever
from .loader import load_documents
from .splitter import split_documents


def cmd_fetch(_: argparse.Namespace) -> None:
    """只拉取 Markdown 文件（跳过图片），约 16 MB。"""
    s = get_settings()
    if (s.docs_dir / ".git").exists():
        before = docs_version(s)["commit"]
        subprocess.run(["git", "-C", str(s.docs_dir), "pull", "--depth", "1"], check=True)
        if docs_version(s)["commit"] != before:
            print(
                f"文档已从 {before[:8]} 更新到 {docs_version(s)['commit'][:8]}。"
                "索引需要重建；评测集是按旧版本文档出的题，部分标准答案可能失效，评测时会给出提醒。"
            )
        return
    s.docs_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", "--filter=blob:none", "--no-checkout", s.docs_repo, str(s.docs_dir)],
        check=True,
    )
    subprocess.run(["git", "-C", str(s.docs_dir), "sparse-checkout", "set", "--no-cone", "*.md"], check=True)
    subprocess.run(["git", "-C", str(s.docs_dir), "checkout"], check=True)


def _load_chunks(limit: int | None):
    s = get_settings()
    docs = load_documents(s, limit)
    return docs, split_documents(docs, s)


def cmd_stats(args: argparse.Namespace) -> None:
    docs, chunks = _load_chunks(args.limit)
    lengths = [len(c.page_content) for c in chunks]
    print(f"文档数：{len(docs)}")
    print(f"切片数：{len(chunks)}")
    print(f"切片长度：平均 {mean(lengths):.0f} 字符，最长 {max(lengths)}，总计 {sum(lengths):,}")


def _db():
    """配置了 MYSQL_URL 时返回数据库对象（并确保表已建好），否则返回 None。"""
    s = get_settings()
    if not s.mysql_url:
        return None
    from .db import Database

    db = Database(s.mysql_url)
    db.init_schema()
    return db


def _cache_report() -> str:
    from .cache import CachedEmbeddings

    total = CachedEmbeddings.total_hits + CachedEmbeddings.total_misses
    if not total:
        return ""
    return f"向量缓存：命中 {CachedEmbeddings.total_hits}/{total}，新调用接口 {CachedEmbeddings.total_misses} 条"


def cmd_index(args: argparse.Namespace) -> None:
    import time

    s = get_settings()
    docs, chunks = _load_chunks(args.limit)
    print(f"{len(docs)} 篇文档切成 {len(chunks)} 个切片")
    db = None if args.limit else _db()  # 试跑的小索引不碰清单
    commit = docs_version(s)["commit"]

    if args.adopt:
        if db is None:
            sys.exit("--adopt 需要配置 MYSQL_URL")
        embeddings = make_embeddings(s)
        report = adopt_index(chunks, s, getattr(embeddings, "kv", None) and embeddings)
        if report["missing"] or report["extra"] or report["differ"]:
            sys.exit(
                f"现有索引与当前切片不一致，不能接管：缺少 {len(report['missing'])} 条，多出 {len(report['extra'])} 条，"
                f"内容不同 {len(report['differ'])} 条（例如 {(report['missing'] + report['extra'] + report['differ'])[:3]}）。"
                "请用 `tidb-rag index --full` 重建"
            )
        db.reset_chunks()
        db.apply_chunk_changes(chunks, [], docs, commit)
        print(f"核对通过：索引里的 {report['indexed']} 个切片与当前切片逐条一致，已写入 MySQL 切片清单")
        if "warmed" in report:
            print(f"已把 {report['warmed']} 个切片向量写入 Redis 缓存")
        return

    if not args.bm25_only:
        start = time.perf_counter()
        embeddings = make_embeddings(s)
        progress = lambda d, t: print(f"\r  {d}/{t}", end="", flush=True)  # noqa: E731
        if db is not None and not args.full:
            if not db.chunk_hashes() and s.index_dir.exists():
                sys.exit("MySQL 里还没有切片清单。已有索引请先运行 `tidb-rag index --adopt` 接管，或用 --full 全量重建")
            print("增量更新向量索引（对比 MySQL 切片清单）…")
            stats = sync_index(chunks, s, embeddings, db, on_progress=progress)
            db.apply_chunk_changes(stats["upserts"], stats["deleted"], docs, commit)
            print(f"\n新增或修改 {len(stats['upserts'])} 个切片，删除 {len(stats['deleted'])} 个，未变化 {stats['unchanged']} 个")
        else:
            print(f"全量重建向量索引（模型 {s.embed_model}）…")
            build_index(chunks, s, embeddings, on_progress=progress)
            if db is not None:
                db.reset_chunks()
                db.apply_chunk_changes(chunks, [], docs, commit)
        if not args.limit:  # 试跑的小索引不记录，免得被当成正式索引
            record_index_build(s, "vector", len(docs), len(chunks))
        print(f"\n向量索引已写入 {s.index_dir}，耗时 {time.perf_counter() - start:.1f}s")
        if _cache_report():
            print(_cache_report())
    # BM25 索引在本地分词即可，不调用 API；放在向量索引之后，因为重建向量索引会清空整个目录
    print("构建 BM25 索引…")
    BM25Index(chunks).save(s.bm25_path)
    if not args.limit:
        record_index_build(s, "bm25", len(docs), len(chunks))
    print(f"BM25 索引已写入 {s.bm25_path}")


def _make_chain():
    s = get_settings()
    if not s.index_dir.exists():
        sys.exit("还没有索引，请先运行 `tidb-rag index`")
    return build_chain(make_retriever(s), make_llm(s), s.answer_prompt)


def _print_result(result: dict) -> None:
    print(result["answer"])
    print("\n参考来源：")
    for i, d in enumerate(result["docs"], 1):
        section = f" · {d.metadata['section']}" if d.metadata.get("section") else ""
        print(f"  [{i}] {d.metadata['title']}{section}  {d.metadata['url']}")


def cmd_ask(args: argparse.Namespace) -> None:
    _print_result(_make_chain().invoke({"question": args.question}))


def cmd_chat(_: argparse.Namespace) -> None:
    chain = _make_chain()
    print("输入问题开始提问，输入 q 退出。")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in ("q", "quit", "exit"):
            break
        if question:
            _print_result(chain.invoke({"question": question}))


def cmd_evalgen(args: argparse.Namespace) -> None:
    """生成第二版评测集，分三个阶段，说明见 eval/build_v2.py。"""
    s = get_settings()
    work = s.eval_dir / "work"
    generated, filtered, dropped = work / "v2-generated.jsonl", work / "v2-filtered.jsonl", work / "v2-dropped.jsonl"
    final = s.testset_path("v2")
    out = {"generate": generated, "filter": filtered, "finalize": final}[args.stage]
    if out.exists() and not args.force:
        sys.exit(f"{out} 已存在，确实要重新生成请加 --force")
    llm = make_llm(s)

    if args.stage == "generate":
        _, chunks = _load_chunks(None)
        print(f"阶段一：从 {len(chunks)} 个切片中抽样出题（模型 {s.llm_model}）…")
        save_testset(build_v2.generate(chunks, llm), generated)
    elif args.stage == "filter":
        items = load_testset(generated)
        print(f"阶段二：对 {len(items)} 道题做闭卷过滤…")
        kept, removed = build_v2.closed_book_filter(items, llm)
        save_testset(kept, filtered)
        save_testset(removed, dropped)
        for t in build_v2.ANSWERABLE_TYPES:
            print(f"  {t}: 保留 {sum(i['type'] == t for i in kept)}，删掉 {sum(i['type'] == t for i in removed)}")
    else:
        items = load_testset(filtered)
        print(f"阶段三：修正 {len(items)} 道题的标准答案，并补充不可回答题…")
        # 用纯向量和纯 BM25 各取 8 条作为候选池，两路互补，覆盖面比单用一路大
        pool_settings = s.model_copy(update={"top_k": 8})
        retrievers = [make_retriever(pool_settings, "vector"), make_retriever(pool_settings, "bm25")]
        items = build_v2.finalize(items, llm, retrievers)
        save_testset(items, final)
        print(f"共 {len(items)} 道题 {dict(Counter(i['type'] for i in items))}")
    print(f"已写入 {out}")


def cmd_eval(args: argparse.Namespace) -> None:
    s = get_settings()
    version = args.testset or s.testset_version
    if not s.testset_path(version).exists():
        sys.exit(f"找不到评测集 {s.testset_path(version)}")
    out = s.results_dir(version) / f"{args.name}.json"
    if out.exists() and not args.force:
        sys.exit(f"{out} 已存在。换一个 --name，或者加 --force 覆盖")
    testset = filter_split(load_testset(s.testset_path(version)), args.split)
    if args.types:  # 只跑指定题型，调提示词时用来快速看效果
        testset = [t for t in testset if t["type"] in args.types]
    if args.limit:
        testset = testset[: args.limit]
    versions = _check_versions(s, version)
    mode = args.mode or s.retriever_mode
    print(
        f"评测集 {version}（{args.split}），{len(testset)} 道题，检索模式 {mode}"
        f"{'，只测检索' if args.retrieval_only else ''}…"
    )
    rerank = s.rerank_model if args.rerank is None else args.rerank
    route = s.route if args.route is None else args.route == "on"
    if args.top_k:  # 对照实验用：不拆分，直接多给模型几条依据
        s = s.model_copy(update={"top_k": args.top_k})
    retriever = make_retriever(s, mode, rerank, route)
    if args.retrieval_only:
        results = run_retrieval_eval(testset, retriever, s.eval_concurrency)
    else:
        prompt = args.prompt or s.answer_prompt
        results = run_eval(testset, build_chain(retriever, make_llm(s), prompt), make_llm(s), s.eval_concurrency)
    plans = getattr(retriever, "plans", {})
    for row in results:  # 记下每道题走了哪条路由、拆出了哪些子问题，方便分析
        if row["question"] in plans:
            row["route"] = plans[row["question"]]
    summary = summarize(results)
    config = {
        "testset": version,
        "split": args.split,
        **versions,
        "llm_model": s.llm_model,
        "embed_model": s.embed_model,
        "chunk_size": s.chunk_size,
        "chunk_overlap": s.chunk_overlap,
        "top_k": s.top_k,
        "retriever_mode": mode,
        "fetch_k": s.fetch_k,
        "rerank_model": rerank or None,
        "rerank_candidates": s.rerank_candidates if rerank else None,
        "route": route,
        "route_per_query": s.route_per_query if route else None,
        "route_max_chunks": s.route_max_chunks if route else None,
        "avg_chunks": round(sum(len(r["retrieved_sources"]) for r in results) / len(results), 2),
        "answer_prompt": None if args.retrieval_only else (args.prompt or s.answer_prompt),
        "types": args.types,
        "judge_version": None if args.retrieval_only else JUDGE_VERSION,
    }
    save_results(results, summary, out, config)
    db = _db()
    if db is not None:
        run_id = db.save_eval_run(version, args.name, config, summary, results)
        print(f"评测结果已写入 MySQL（run_id={run_id}）")
    print(format_summary(summary))
    if _cache_report():
        print(_cache_report())
    if plans:
        n_complex = sum(r.get("route", {}).get("type") == "complex" for r in results)
        print(f"\n路由：{n_complex}/{len(results)} 道题判为复杂问题，平均每题 {config['avg_chunks']} 条依据")
    print(f"\n逐题结果已写入 {out}")


def _meta_path(s, version: str):
    return s.testset_path(version).with_suffix(".meta.json")


def _check_versions(s, version: str) -> dict:
    """比较评测集、索引和当前本地文档三者的文档版本，不一致时提醒。返回要写进结果文件的版本信息。"""
    current = docs_version(s)["commit"]
    meta_path = _meta_path(s, version)
    testset_commit = json.loads(meta_path.read_text(encoding="utf-8"))["docs"]["commit"] if meta_path.exists() else None
    index_meta = read_index_meta(s)
    index_commits = {kind: m["docs"]["commit"] for kind, m in index_meta.items()}

    if testset_commit and testset_commit != current:
        print(f"注意：评测集基于文档 {testset_commit[:8]}，当前本地文档是 {current[:8]}，部分标准答案可能已经失效。")
    for kind, commit in index_commits.items():
        if commit != current:
            print(f"注意：{kind} 索引基于文档 {commit[:8]}，当前本地文档是 {current[:8]}，请重建索引。")
    return {"docs_commit": current, "testset_docs_commit": testset_commit, "index_docs_commits": index_commits}


def cmd_evalreview(args: argparse.Namespace) -> None:
    s = get_settings()
    path = s.testset_path("v2")
    review_dir = s.eval_dir / "review"
    items = load_testset(path)
    if args.action == "export":
        n = len(list(review_dir.glob("review-v2-round*.xlsx"))) + 1
        out = review_dir / f"review-v2-round{n}.xlsx"
        picked = review.select_for_review(items, args.per_type, seed=n, types=args.types)
        if not picked:
            sys.exit("所有题都已经审过了")
        review.export_review(picked, out)
        print(f"已导出 {len(picked)} 道题 {dict(Counter(i['type'] for i in picked))}")
        print(f"请打开 {out} 标注，完成后运行：tidb-rag evalreview apply {out.name}")
        return

    if not args.file:
        sys.exit("请指定要应用的表格，例如：tidb-rag evalreview apply review-v2-round1.xlsx")
    sheet = review_dir / args.file
    decisions = review.read_decisions(sheet)
    backup = s.eval_dir / "work" / "testset-v2-before-review.jsonl"
    if not backup.exists():  # 第一次清理前留一份原始版本
        save_testset(items, backup)
    new_items, log = review.apply_decisions(items, decisions, source=sheet.name)
    if not log:
        print("没有需要应用的标注（表格里的决定都是空的，或者这个表格已经应用过了）")
        return
    save_testset(new_items, path)
    review.append_log(log, review_dir / "review-log-v2.jsonl")
    if _meta_path(s, "v2").exists():  # 已经划分过的话，同步更新元信息里的统计
        _write_meta(s, new_items)
    print(f"应用了 {len(log)} 条标注 {dict(Counter(e['decision'] for e in log))}")
    print(f"评测集剩 {len(new_items)} 道题；变更记录追加到 {review_dir / 'review-log-v2.jsonl'}")


def _write_meta(s, items: list[dict], split_cfg: dict | None = None) -> None:
    """split_cfg 只在第一次划分时传入；之后沿用元信息里记录的划分参数。"""
    old = json.loads(_meta_path(s, "v2").read_text(encoding="utf-8")) if _meta_path(s, "v2").exists() else {}
    _, chunks = _load_chunks(None)
    corpus = {"documents": len({c.metadata["source"] for c in chunks}), "chunks": len(chunks)}
    split = split_cfg or old["split"]
    meta = testset_meta(
        items,
        docs=old.get("docs") or docs_version(s),  # 文档版本以第一次记录的为准，之后不再改动
        corpus=corpus,
        settings=s,
        holdout_ratio=split["holdout_ratio"],
        seed=split["seed"],
    )
    _meta_path(s, "v2").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def cmd_evalsplit(args: argparse.Namespace) -> None:
    s = get_settings()
    path = s.testset_path("v2")
    items = load_testset(path)
    old = json.loads(_meta_path(s, "v2").read_text(encoding="utf-8")) if _meta_path(s, "v2").exists() else {}
    split_cfg = old.get("split", {"holdout_ratio": args.ratio, "seed": args.seed})
    n = assign_split(items, split_cfg["holdout_ratio"], split_cfg["seed"])
    save_testset(items, path)
    _write_meta(s, items, split_cfg)
    if n == 0:
        print("所有题都已划分过，没有变化")
    else:
        print(f"新划分了 {n} 道题（保留集比例 {split_cfg['holdout_ratio']}）")
    for split, counts in split_counts(items).items():
        print(f"  {split}: {sum(counts.values())} 道 {counts}")
    print(f"元信息写入 {_meta_path(s, 'v2')}")


def cmd_evalreal(args: argparse.Namespace) -> None:
    """从社区论坛采集真实用户问题，流程说明见 eval/real_questions.py。"""
    s = get_settings()
    raw_dir = s.index_dir.parents[1] / "asktug" / "raw"  # data/asktug/raw，原始帖子不提交到 git
    work = s.eval_dir / "work"
    built, dropped = work / "real-built.jsonl", work / "real-dropped.jsonl"

    if args.stage == "fetch":
        print(f"从论坛采集已解决的技术问题，最多 {args.max_topics} 个…")
        asktug.fetch_solved_topics(asktug.ForumClient(), raw_dir, args.max_topics)
        print(f"原始帖子保存在 {raw_dir}，共 {len(list(raw_dir.glob('*.json')))} 个")
        return

    if args.stage == "build":
        if built.exists() and not args.force:
            sys.exit(f"{built} 已存在，确实要重新生成请加 --force")
        llm = make_llm(s)
        topics = real_questions.load_topics(raw_dir)
        print(f"解析出 {len(topics)} 个带采纳回答的帖子，初筛…")
        kept, drop1 = real_questions.screen(topics, llm)
        print(f"  初筛保留 {len(kept)}，删掉 {len(drop1)}。标注标准答案…")
        pool_settings = s.model_copy(update={"top_k": 6})
        retrievers = [make_retriever(pool_settings, "vector"), make_retriever(pool_settings, "bm25")]
        all_chunks = BM25Index.load(s.bm25_path).chunks
        items, drop2 = real_questions.label(kept, retrievers, all_chunks, llm)
        print(f"  标注保留 {len(items)}，删掉 {len(drop2)}。闭卷过滤…")
        items, drop3 = build_v2.closed_book_filter(items, llm)
        print(f"  闭卷过滤保留 {len(items)}，删掉 {len(drop3)}")
        save_testset(items, built)
        save_testset(drop1 + drop2 + [{**d, "stage": "closed_book"} for d in drop3], dropped)
        print(f"结果写入 {built}，删掉的题和理由写入 {dropped}")
        return

    # append：追加到第二版评测集，编号接着已有的最大编号往后排
    items = load_testset(built)
    path = s.testset_path("v2")
    testset = load_testset(path)
    known = {i.get("origin", {}).get("url") for i in testset}
    new = [i for i in items if i["origin"]["url"] not in known]
    start = max(int(i["id"].split("-")[1]) for i in testset) + 1
    for n, item in enumerate(new, start):
        item["id"] = f"v2-{n:04d}"
    save_testset(testset + new, path)
    print(f"追加了 {len(new)} 道真实问题（{new[0]['id'] if new else '-'} 起），评测集共 {len(testset) + len(new)} 道")
    print("接下来运行 tidb-rag evalsplit 给新题分配开发集或保留集")


def cmd_evaljudge(args: argparse.Namespace) -> None:
    """校验阅卷模型，说明见 eval/judge_check.py。"""
    s = get_settings()
    review_dir = s.eval_dir / "review"
    if args.action == "export":
        results = judge_check.load_results(s.results_dir() / f"{args.name}.json")
        rows = judge_check.select(results, args.correct_sample)
        out = review_dir / f"judge-{args.name}.xlsx"
        judge_check.export(rows, out)
        print(f"导出 {len(rows)} 道题（判为错误的全部 {sum(r['correct'] == 0 for r in rows)} 道，加抽样的判为正确的题），写入 {out}")
    else:
        print(json.dumps(judge_check.summarize(review_dir / f"judge-{args.name}.xlsx"), ensure_ascii=False, indent=2))


def cmd_latency(args: argparse.Namespace) -> None:
    """逐题串行测延迟（不并发，否则测到的是排队时间）。分别记录检索耗时和端到端耗时。"""
    import random
    import time
    from statistics import median, quantiles

    s = get_settings()
    rerank = s.rerank_model if args.rerank is None else args.rerank
    route = s.route if args.route is None else args.route == "on"
    testset = filter_split(load_testset(s.testset_path()), "dev")
    picked = random.Random(0).sample(testset, min(args.n, len(testset)))
    retriever = make_retriever(s, None, rerank, route)
    chain = build_chain(retriever, make_llm(s), s.answer_prompt)
    t_ret, t_all = [], []
    for n, item in enumerate(picked, 1):
        start = time.perf_counter()
        retriever.invoke(item["question"])
        t_ret.append(time.perf_counter() - start)
        start = time.perf_counter()
        chain.invoke({"question": item["question"]})
        t_all.append(time.perf_counter() - start)
        print(f"\r  {n}/{len(picked)}", end="", flush=True)

    def fmt(xs):
        return f"中位数 {median(xs):.2f}s，P90 {quantiles(xs, n=10)[-1]:.2f}s，平均 {sum(xs) / len(xs):.2f}s"

    print(f"\n配置：rerank={rerank or '无'}，route={'开' if route else '关'}，{len(picked)} 道开发集题目")
    print(f"  检索耗时：{fmt(t_ret)}")
    print(f"  端到端耗时（检索加生成）：{fmt(t_all)}")


def cmd_evaldb(args: argparse.Namespace) -> None:
    """评测结果数据库：导入已有的 JSON 结果、列出评测、执行只读 SQL。"""
    from datetime import datetime

    db = _db()
    if db is None:
        sys.exit("需要先在 .env 里配置 MYSQL_URL")
    s = get_settings()
    if args.action == "import":
        n = 0
        for path in sorted((s.eval_dir / "results").glob("*/*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            version = data["config"].get("testset") or path.parent.name
            db.save_eval_run(version, path.stem, data["config"], data["summary"], data["results"],
                             created_at=datetime.fromtimestamp(path.stat().st_mtime))
            n += 1
        print(f"导入了 {n} 个评测结果文件")
        return
    if args.action == "runs":
        sql = ("SELECT run_id, testset, name, split, n, ROUND(accuracy,3) AS acc, ROUND(evidence_recall,3) AS er, "
               "rerank_model, top_k, route, answer_prompt, judge_version, created_at FROM eval_runs ORDER BY created_at")
    else:
        sql = args.sql or ""
        if not sql.strip().lower().startswith(("select", "with", "show", "desc", "explain")):
            sys.exit("这里只执行只读查询（SELECT、WITH、SHOW、DESC、EXPLAIN）")
    cols, rows = db.query(sql)
    print(" | ".join(cols))
    for row in rows:
        print(" | ".join("" if v is None else str(v) for v in row))
    print(f"（{len(rows)} 行）")


def cmd_evalcmp(args: argparse.Namespace) -> None:
    s = get_settings()
    version = args.testset or s.testset_version
    paths = [s.results_dir(version) / f"{name}.json" for name in (args.base, args.new)]
    for path in paths:
        if not path.exists():
            sys.exit(f"找不到结果文件 {path}")
    base, new = (json.loads(path.read_text(encoding="utf-8"))["results"] for path in paths)
    print(f"{args.base} → {args.new}（评测集 {version}）")
    print(format_comparison(compare(base, new)))


def main() -> None:
    for stream in (sys.stdout, sys.stderr):  # Windows 控制台默认 GBK，统一成 UTF-8
        stream.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(prog="tidb-rag", description="TiDB 文档问答助手")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("fetch", help="拉取或更新 TiDB 中文文档").set_defaults(func=cmd_fetch)

    p = sub.add_parser("stats", help="查看文档和切片统计（不调用任何 API）")
    p.add_argument("--limit", type=int, help="只处理前 N 篇文档")
    p.set_defaults(func=cmd_stats)

    p = sub.add_parser("index", help="重建向量索引")
    p.add_argument("--limit", type=int, help="只索引前 N 篇文档，用于低成本试跑")
    p.add_argument("--bm25-only", action="store_true", help="只重建 BM25 索引，不重新向量化")
    p.add_argument("--full", action="store_true", help="配置了 MySQL 时默认增量更新，加这个参数强制全量重建")
    p.add_argument("--adopt", action="store_true", help="核对现有索引与当前切片一致后，写入 MySQL 切片清单（只需一次）")
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("ask", help="单次提问")
    p.add_argument("question")
    p.set_defaults(func=cmd_ask)

    sub.add_parser("chat", help="交互式提问").set_defaults(func=cmd_chat)

    p = sub.add_parser("evalgen", help="生成第二版评测集（分三个阶段，只需做一次）")
    p.add_argument("--stage", required=True, choices=("generate", "filter", "finalize"), help="按顺序各运行一次")
    p.add_argument("--force", action="store_true", help="覆盖这一阶段已有的产物")
    p.set_defaults(func=cmd_evalgen)

    p = sub.add_parser("eval", help="在评测集上跑当前系统并打分")
    p.add_argument("--name", default="baseline", help="结果文件名，用来区分不同版本")
    p.add_argument("--limit", type=int, help="只评测前 N 道题")
    p.add_argument("--mode", choices=MODES, help="临时指定检索模式，不指定则用配置里的 RETRIEVER_MODE")
    p.add_argument("--retrieval-only", action="store_true", help="只算检索指标，不生成答案也不阅卷（快且不花对话模型的钱）")
    p.add_argument("--testset", choices=("v1", "v2"), help="用哪一版评测集，默认 v2")
    p.add_argument("--rerank", help="临时指定重排序模型，传空字符串表示不重排序；不指定则用配置里的 RERANK_MODEL")
    p.add_argument("--route", choices=("on", "off"), help="临时开关问题复杂度路由；不指定则用配置里的 ROUTE")
    p.add_argument("--top-k", type=int, help="临时指定给模型的依据条数（简单问题）")
    p.add_argument("--prompt", help="临时指定回答提示词版本，见 chain.py 的 ANSWER_PROMPTS")
    p.add_argument("--types", nargs="+", help="只跑这些题型，例如 --types real unanswerable_near unanswerable_far")
    p.add_argument(
        "--split", default="dev", choices=("dev", "holdout", "all"), help="跑哪部分题，默认开发集；保留集只在阶段收尾时跑"
    )
    p.add_argument("--force", action="store_true", help="覆盖同名的结果文件")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("evalreview", help="人工抽查评测集：导出 Excel 表格，或应用标注结果")
    p.add_argument("action", choices=("export", "apply"))
    p.add_argument("file", nargs="?", help="apply 时填 eval/review/ 下的表格文件名")
    p.add_argument("--per-type", type=int, default=25, help="export 时每种题型抽几道，默认 25")
    p.add_argument("--types", nargs="+", help="export 时只抽这些题型，例如 --types real")
    p.set_defaults(func=cmd_evalreview)

    p = sub.add_parser("evalreal", help="从社区论坛采集真实用户问题：fetch、build、append 三步")
    p.add_argument("--stage", required=True, choices=("fetch", "build", "append"))
    p.add_argument("--max-topics", type=int, default=500, help="fetch 时最多采集多少个已解决的帖子")
    p.add_argument("--force", action="store_true", help="build 时覆盖已有结果")
    p.set_defaults(func=cmd_evalreal)

    p = sub.add_parser("evalsplit", help="划分开发集和保留集，并记录评测集对应的文档版本")
    p.add_argument("--ratio", type=float, default=0.3, help="保留集比例，只在第一次划分时生效")
    p.add_argument("--seed", type=int, default=20261117, help="随机种子，只在第一次划分时生效")
    p.set_defaults(func=cmd_evalsplit)

    p = sub.add_parser("evaljudge", help="校验阅卷模型：导出阅卷结果供复核，或统计复核结论")
    p.add_argument("action", choices=("export", "summary"))
    p.add_argument("name", help="评测结果名，例如 baseline-run1")
    p.add_argument("--correct-sample", type=int, default=40, help="export 时抽多少道判为正确的题，默认 40")
    p.set_defaults(func=cmd_evaljudge)

    p = sub.add_parser("latency", help="串行测量检索和端到端延迟")
    p.add_argument("--n", type=int, default=30, help="测多少道题，默认 30")
    p.add_argument("--rerank", help="重排序模型，传空字符串表示不重排序")
    p.add_argument("--route", choices=("on", "off"), help="开关问题复杂度路由")
    p.set_defaults(func=cmd_latency)

    p = sub.add_parser("evaldb", help="评测结果数据库（MySQL）：import 导入已有结果，runs 列出评测，sql 执行只读查询")
    p.add_argument("action", choices=("import", "runs", "sql"))
    p.add_argument("sql", nargs="?", help="action 为 sql 时要执行的查询")
    p.set_defaults(func=cmd_evaldb)

    p = sub.add_parser("evalcmp", help="逐题对比两次评测结果：几题变好、几题变差")
    p.add_argument("base", help="作为基准的结果名")
    p.add_argument("new", help="要比较的结果名")
    p.add_argument("--testset", choices=("v1", "v2"), help="哪一版评测集的结果，默认 v2")
    p.set_defaults(func=cmd_evalcmp)

    args = parser.parse_args()
    try:
        args.func(args)
    except (RuntimeError, FileNotFoundError) as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()

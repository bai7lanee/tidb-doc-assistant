"""从 TiDB 中文社区论坛采集真实用户问题。

论坛原地址 asktug.com 现在整体 301 跳转到 https://pingkai.cn/tidbcommunity/forum/ 。
它是 Discourse 论坛，公开帖子可以通过 JSON 接口读取（在页面地址后加 .json），不需要登录。

采集规矩：
- 同时遵守站点根目录和论坛目录下的两份 robots.txt（论坛目录那份禁止访问 /search，所以用帖子列表翻页）。
- 每两次请求之间至少间隔 1.5 秒；被限流时按服务端要求退避。
- 只读公开帖子，不登录；不保存用户名、头像等个人信息，只保存帖子标题、正文和采纳的回答。
"""

import json
import time
import urllib.robotparser
from pathlib import Path

import httpx

SITE = "https://pingkai.cn"
FORUM = "/tidbcommunity/forum"
USER_AGENT = "Mozilla/5.0 (compatible; doc-qa-eval/0.1)"


class ForumClient:
    def __init__(self, min_interval: float = 1.5):
        self.min_interval = min_interval
        self._last = 0.0
        self._http = httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=30, follow_redirects=False)
        self._robots: list[urllib.robotparser.RobotFileParser] = []

    def _get(self, path: str) -> httpx.Response:
        for attempt in range(5):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            resp = self._http.get(SITE + path)
            self._last = time.monotonic()
            if resp.status_code == 429:
                time.sleep(float(resp.headers.get("Retry-After") or 2 ** (attempt + 2)))
                continue
            return resp
        raise RuntimeError(f"{path} 连续被限流，已放弃")

    def allowed(self, path: str) -> bool:
        if not self._robots:
            for robots_path in ("/robots.txt", f"{FORUM}/robots.txt"):
                parser = urllib.robotparser.RobotFileParser()
                resp = self._get(robots_path)
                parser.parse(resp.text.splitlines() if resp.status_code == 200 else [])
                self._robots.append(parser)
        return all(p.can_fetch(USER_AGENT, SITE + path) for p in self._robots)

    def get_json(self, path: str) -> dict:
        path = FORUM + path
        if not self.allowed(path):
            raise RuntimeError(f"robots.txt 不允许访问 {path}")
        resp = self._get(path)
        if resp.status_code != 200:
            raise RuntimeError(f"{path} 返回 {resp.status_code}")
        return resp.json()


def _strip_personal(topic: dict) -> dict:
    """只留出题需要的字段，丢掉用户名、头像、用户 ID 等个人信息。"""
    posts = topic.get("post_stream", {}).get("posts", [])
    return {
        "id": topic["id"],
        "title": topic["title"],
        "url": f"{SITE}{FORUM}/t/{topic['slug']}/{topic['id']}",
        "category_id": topic.get("category_id"),
        "tags": topic.get("tags", []),
        "created_at": topic.get("created_at"),
        "accepted_answer_post_number": (topic.get("accepted_answer") or {}).get("post_number"),
        "posts": [
            {"post_number": p["post_number"], "cooked": p["cooked"], "accepted_answer": p.get("accepted_answer", False)}
            for p in posts
        ],
    }


# 只从“TiDB 技术问题”分类采集：其他分类多是活动、交流、建议反馈，不是技术提问
TECH_CATEGORY = "/c/tidb/30022"


def fetch_solved_topics(client: ForumClient, out_dir: Path, max_topics: int, max_pages: int = 60) -> list[int]:
    """按时间从新到旧翻“已解决”的技术问题列表，逐个下载帖子。已经下载过的跳过，可以断点续采。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    ids: list[int] = []
    for page in range(max_pages):
        data = client.get_json(f"{TECH_CATEGORY}/l/latest.json?solved=yes&page={page}")
        topics = data.get("topic_list", {}).get("topics", [])
        if not topics:
            break
        ids += [t["id"] for t in topics if t.get("has_accepted_answer") and t["id"] not in ids]
        print(f"\r  列表第 {page + 1} 页，已解决的帖子累计 {len(ids)} 个", end="", flush=True)
        if len(ids) >= max_topics:
            break
    print()
    ids = ids[:max_topics]
    for n, tid in enumerate(ids, 1):
        path = out_dir / f"{tid}.json"
        if not path.exists():
            topic = client.get_json(f"/t/{tid}.json")
            path.write_text(json.dumps(_strip_personal(topic), ensure_ascii=False), encoding="utf-8")
        print(f"\r  下载帖子 {n}/{len(ids)}", end="", flush=True)
    print()
    return ids

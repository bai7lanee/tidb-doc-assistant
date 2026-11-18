from tidb_rag.eval.asktug import _strip_personal
from tidb_rag.eval.real_questions import html_to_text, parse_topic


def test_html_to_text_drops_code_and_quotes():
    cooked = (
        "<p>【TiDB 版本】v8.5<br>问题：怎么设置 &lt;超时&gt;？</p>"
        "<pre><code>很长的日志\n第二行</code></pre>"
        '<aside class="quote">别人的帖子</aside><p>谢谢</p>'
    )
    text = html_to_text(cooked)
    assert "问题：怎么设置 <超时>？" in text
    assert "[代码或日志略]" in text and "很长的日志" not in text and "别人的帖子" not in text


def raw_topic(accepted_post: int):
    return {
        "id": 7,
        "title": "标题",
        "slug": "slug",
        "category_id": 30022,
        "created_at": "2026-11-01",
        "accepted_answer": {"post_number": accepted_post, "username": "someone"},
        "post_stream": {
            "posts": [
                {"post_number": 1, "cooked": "<p>提问</p>", "username": "asker", "avatar_template": "x"},
                {
                    "post_number": 2,
                    "cooked": '<p>参考 <a href="https://docs.pingcap.com/zh/tidb/stable/auto-random#限制">文档</a></p>',
                    "accepted_answer": accepted_post == 2,
                    "username": "helper",
                },
            ]
        },
    }


def test_strip_personal_keeps_no_usernames():
    stripped = _strip_personal(raw_topic(2))
    assert "someone" not in str(stripped) and "asker" not in str(stripped) and "helper" not in str(stripped)
    assert stripped["url"].endswith("/t/slug/7")


def test_parse_topic_extracts_answer_and_doc_links():
    parsed = parse_topic(_strip_personal(raw_topic(2)))
    assert parsed["body"] == "提问" and parsed["answer"] == "参考 文档"
    assert parsed["doc_slugs"] == ["auto-random"]
    # 采纳的是首帖本身（自问自答），或者没有采纳：都跳过
    assert parse_topic(_strip_personal(raw_topic(1))) is None

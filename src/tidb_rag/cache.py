"""向量缓存（Redis）：同一个模型对同一段文本算出的向量是固定的，算过一次就存起来。

用在两处：
- 查询：评测时同一批问题要反复检索，命中缓存就不再调用向量接口。
- 切片：增量建索引时，文档里插入了一节导致后面的切片编号整体后移，切片内容其实没变，命中缓存就不用重新向量化。

不改变效果：向量按 8 字节双精度原样存取，读出来的和接口返回的逐位相同。
不强依赖 Redis：没配置 REDIS_URL 或者连不上时，自动退化为直接调用接口，只在第一次失败时提示一次。
"""

import hashlib
import sys
from array import array
from collections.abc import Iterable

from langchain_core.embeddings import Embeddings


def _key(model: str, text: str) -> str:
    return f"emb:{model}:{hashlib.sha1(text.encode('utf-8')).hexdigest()}"


def _pack(vector: Iterable[float]) -> bytes:
    return array("d", vector).tobytes()


def _unpack(raw: bytes) -> list[float]:
    values = array("d")
    values.frombytes(raw)
    return values.tolist()


class RedisKV:
    """对 Redis 的最小封装：批量读、批量写。连接失败时自动停用。"""

    def __init__(self, url: str):
        import redis

        self._client = redis.Redis.from_url(url, socket_connect_timeout=2, socket_timeout=10)
        self._errors = (redis.exceptions.ConnectionError, redis.exceptions.TimeoutError)
        self.enabled = True

    def _disable(self, e: Exception) -> None:
        if self.enabled:
            print(f"[缓存] Redis 不可用，本次运行跳过缓存：{e}", file=sys.stderr)
        self.enabled = False

    def get_many(self, keys: list[str]) -> list[bytes | None]:
        if not self.enabled or not keys:
            return [None] * len(keys)
        try:
            out: list[bytes | None] = []
            for start in range(0, len(keys), 500):
                out += self._client.mget(keys[start : start + 500])
            return out
        except self._errors as e:
            self._disable(e)
            return [None] * len(keys)

    def set_many(self, items: dict[str, bytes]) -> None:
        if not self.enabled or not items:
            return
        try:
            pipe = self._client.pipeline(transaction=False)
            for k, v in items.items():
                pipe.set(k, v)
            pipe.execute()
        except self._errors as e:
            self._disable(e)


class DictKV:
    """内存版，测试用。"""

    def __init__(self):
        self.data: dict[str, bytes] = {}
        self.enabled = True

    def get_many(self, keys):
        return [self.data.get(k) for k in keys]

    def set_many(self, items):
        self.data.update(items)


class CachedEmbeddings(Embeddings):
    total_hits = 0  # 所有实例的累计，命令结束时打印
    total_misses = 0

    def __init__(self, inner: Embeddings, kv, model: str):
        self.inner = inner
        self.kv = kv
        self.model = model
        self.hits = 0
        self.misses = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        keys = [_key(self.model, t) for t in texts]
        cached = self.kv.get_many(keys)
        missing = [i for i, raw in enumerate(cached) if raw is None]
        self.hits += len(texts) - len(missing)
        self.misses += len(missing)
        CachedEmbeddings.total_hits += len(texts) - len(missing)
        CachedEmbeddings.total_misses += len(missing)
        out: list[list[float] | None] = [None if raw is None else _unpack(raw) for raw in cached]
        if missing:
            # 同一批里可能有重复文本，只算一次
            unique = list(dict.fromkeys(texts[i] for i in missing))
            vectors = dict(zip(unique, self.inner.embed_documents(unique)))
            self.kv.set_many({_key(self.model, t): _pack(v) for t, v in vectors.items()})
            for i in missing:
                out[i] = vectors[texts[i]]
        return out  # type: ignore[return-value]

    def embed_query(self, text: str) -> list[float]:
        # 向量接口对查询和文档用的是同一个模型、同一个调用方式（见 index.make_embeddings），所以共用缓存
        return self.embed_documents([text])[0]

    def warm(self, texts: list[str], vectors: list[list[float]]) -> int:
        """把已有的向量（例如从现有索引里读出来的）直接写进缓存，返回写入条数。"""
        self.kv.set_many({_key(self.model, t): _pack(v) for t, v in zip(texts, vectors)})
        return len(texts)

import redis.asyncio as redis
import json
from src.superclass.abstract import CacheBase


class RedisCache(CacheBase):
    def __init__(self, redis_url: str):
        self.r = redis.from_url(redis_url, decode_responses=True)

    async def get(self, key: str) -> list[str] | None:
        val = await self.r.get(key)
        return json.loads(val) if val else None

    async def set(self, key: str, docs: list[str], ttl: int = 600) -> None:
        await self.r.setex(key, ttl, json.dumps(docs))

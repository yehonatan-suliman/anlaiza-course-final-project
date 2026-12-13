"""Redis: which interaction (graph run) each customer is in now.

One key per customer per channel:  interaction:<channel>:<user> -> interaction id
The graph itself is saved by the checkpointer (database/checkpointer.py); this only says which
of the customer's runs a typed message continues. Keys expire after REDIS_INTERACTION_TTL, so an
abandoned order is forgotten and the next message starts a new interaction.
Later (several topics per customer): a hash per customer, one field per topic.
"""
import redis.asyncio as redis

from my_init import settings

_redis = redis.from_url(settings.redis_url, decode_responses=True)


def _key(base: str) -> str:
    return f"interaction:{base}"


async def get_active(base: str) -> str | None:
    """The customer's active interaction id, or None."""
    return await _redis.get(_key(base))


async def set_active(base: str, interaction_id: str) -> None:
    await _redis.set(_key(base), interaction_id, ex=settings.redis_interaction_ttl)


async def clear_active(base: str, interaction_id: str) -> None:
    """Forget the active interaction, only if it is still this one."""
    key = _key(base)
    if await _redis.get(key) == interaction_id:
        await _redis.delete(key)

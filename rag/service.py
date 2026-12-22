"""Bounded process-local caches and operational metrics for one workspace."""

import asyncio
import logging
import math
import threading
from collections import OrderedDict, deque
from time import monotonic
from uuid import uuid4

from fastapi import HTTPException

from rag.pipeline import Pipeline

logger = logging.getLogger(__name__)


class RateLimiter:
    def __init__(self, limit):
        self.limit = limit
        self.clients = OrderedDict()

    def allow(self, address):
        now = monotonic()
        requests = self.clients.setdefault(address, deque())
        self.clients.move_to_end(address)
        if len(self.clients) > 4096:
            self.clients.popitem(last=False)
        while requests and requests[0] <= now - 60:
            requests.popleft()
        if len(requests) >= self.limit:
            return False
        requests.append(now)
        return True


class Service:
    def __init__(self, pipeline: Pipeline):
        self.pipeline = pipeline
        self.slots = threading.BoundedSemaphore(3)
        self.ingest = threading.BoundedSemaphore(1)
        self.cache = OrderedDict()
        self.history = deque(maxlen=500)
        self.errors = 0

    async def run(self, fn, *args, upload=False):
        # A timed-out native call keeps its slot until the worker actually exits.
        slots = self.ingest if upload else self.slots

        def bounded():
            if not slots.acquire(blocking=False):
                raise HTTPException(503, "Server busy. Retry in a moment.")
            try:
                return fn(*args)
            finally:
                slots.release()

        try:
            return await asyncio.wait_for(
                asyncio.to_thread(bounded), 60 if upload else 25
            )
        except TimeoutError as exc:
            raise HTTPException(504, "Processing timed out.") from exc
        except HTTPException:
            raise
        except ValueError as exc:
            if upload:
                raise HTTPException(422, str(exc)) from exc
            raise HTTPException(503, "Model unavailable. Please retry.") from exc
        except Exception as exc:
            logger.error("Worker failed (%s)", type(exc).__name__)
            raise HTTPException(503, "Processing unavailable. Please retry.") from exc

    async def ask(self, body):
        start = monotonic()
        revision = self.pipeline.revision
        cache_key = (revision, body)
        shareable = not getattr(body, "uploads", ())
        entry = self.cache.get(cache_key) if shareable else None
        cached = entry is not None and start - entry[0] < 300
        try:
            if cached:
                result = entry[1]
                self.cache.move_to_end(cache_key)
            else:
                result = await self.run(lambda: self.pipeline.ask(**dict(body)))
                if revision != self.pipeline.revision:
                    raise HTTPException(409, "Library changed. Ask again.")
                if (
                    shareable
                    and not result["trace"]["fallback"]
                    and result["trace"]["mode"] != "field"
                ):
                    self.cache[cache_key] = (monotonic(), result)
                    if len(self.cache) > 128:
                        self.cache.popitem(last=False)
        except HTTPException:
            self.errors += 1
            raise
        trace = dict(result["trace"])
        if cached:
            trace.update(
                cost_usd=0, retrieval_ms=0, answer_ms=0, input_tokens=0, output_tokens=0
            )
        trace.update(
            cached=cached,
            latency_ms=round((monotonic() - start) * 1000, 2),
            id=uuid4().hex,
        )
        self.history.append(
            {
                k: trace[k]
                for k in ("id", "cached", "latency_ms", "cost_usd", "fallback")
            }
            | {"abstained": result["abstained"], "helpful": None}
        )
        logger.info(
            "Answer %s %s ms cached=%s", trace["id"], trace["latency_ms"], cached
        )
        return {**result, "trace": trace}

    def feedback(self, request_id, helpful):
        for row in reversed(self.history):
            if row["id"] == request_id:
                row["helpful"] = helpful
                return
        raise HTTPException(404, "Answer no longer in history.")

    def metrics(self):
        times = sorted(h["latency_ms"] for h in self.history)
        costs = [h["cost_usd"] for h in self.history]
        n = len(times)
        return {
            "questions": n,
            "errors": self.errors,
            "p95_ms": times[math.ceil(0.95 * n) - 1] if n else None,
            "cache_rate": sum(h["cached"] for h in self.history) / n if n else None,
            "cost_per_query": sum(costs) / n if n and None not in costs else None,
            "abstentions": sum(h["abstained"] for h in self.history),
            "fallbacks": sum(h["fallback"] for h in self.history),
            "positive": sum(h["helpful"] is True for h in self.history),
            "negative": sum(h["helpful"] is False for h in self.history),
        }

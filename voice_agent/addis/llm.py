"""Addis AI streaming LLM plugin for LiveKit Agents.

Wraps the official ``addisai`` Python SDK (``addis.chat.completions.create(..., stream=True)``). The SDK is
synchronous, so the stream is consumed in a worker thread and bridged to asyncio; setting the stop flag
(on interruption / cancellation) ends the thread's iteration at the next chunk.
Note: Addis chat streaming cannot be combined with tool calls; actions are routed by ``router.py`` (see hybrid mode).
"""
from __future__ import annotations

import asyncio
import logging
import threading
import time
import uuid
from typing import Any

from livekit.agents import DEFAULT_API_CONNECT_OPTIONS, APIConnectionError, APIConnectOptions, APIStatusError, llm
from livekit.agents.types import NOT_GIVEN, NotGivenOr

from ._messages import chat_items_to_addis, extract_delta

log = logging.getLogger("voice_agent.addis.llm")

_DONE = object()


def make_client(api_key: str, base_url: str | None = None):
    try:
        from addisai import AddisAI
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("The Addis AI SDK is missing. Run: pip install addisai") from exc
    kwargs: dict[str, Any] = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
    try:
        return AddisAI(**kwargs)
    except TypeError:       # SDK variant that only reads credentials from the environment
        import os
        os.environ.setdefault("ADDIS_API_KEY", api_key)
        return AddisAI()


class LLM(llm.LLM):
    def __init__(self, *, api_key: str, language: str = "am", temperature: float = 0.3, max_tokens: int = 220,
                 base_url: str | None = None, client: Any = None) -> None:
        super().__init__()
        if client is None and not api_key:
            raise ValueError("Addis LLM requires an API key (ADDIS_API_KEY)")
        self._client = client or make_client(api_key, base_url)
        self._language = language
        self._temperature = temperature
        self._max_tokens = max_tokens

    @property
    def model(self) -> str:
        return "addis-chat"

    @property
    def provider(self) -> str:
        return "addis-ai"

    def update_options(self, *, language: str) -> None:
        self._language = language

    def chat(self, *, chat_ctx: llm.ChatContext, tools: list | None = None,
             conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS, **_: Any) -> "LLMStream":
        return LLMStream(self, chat_ctx=chat_ctx, tools=tools or [], conn_options=conn_options)

    async def iter_text(self, system: str, messages: list[dict]):
        """Async generator of streamed text pieces. Cancelling the consumer stops the worker thread."""
        request_id = uuid.uuid4().hex
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        stop = threading.Event()

        def worker() -> None:
            stream = None
            try:
                kwargs = dict(system=system, messages=messages, stream=True,
                              temperature=self._temperature, max_tokens=self._max_tokens)
                try:
                    stream = self._client.chat.completions.create(target_language=self._language, **kwargs)
                except TypeError:        # older SDK without target_language
                    stream = self._client.chat.completions.create(**kwargs)
                for chunk in stream:
                    if stop.is_set():
                        break
                    text = extract_delta(chunk)
                    if text:
                        loop.call_soon_threadsafe(queue.put_nowait, text)
                loop.call_soon_threadsafe(queue.put_nowait, _DONE)
            except Exception as exc:  # noqa: BLE001
                loop.call_soon_threadsafe(queue.put_nowait, exc)
            finally:
                close = getattr(stream, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:  # noqa: BLE001
                        pass

        t_start = time.monotonic()
        first = True
        thread = threading.Thread(target=worker, name="addis-llm-stream", daemon=True)
        thread.start()
        try:
            while True:
                item = await queue.get()
                if item is _DONE:
                    break
                if isinstance(item, Exception):
                    status = getattr(item, "status_code", None) or getattr(item, "status", None)
                    if isinstance(status, int):
                        raise APIStatusError(message=f"Addis chat error: {item}", status_code=status, body=None,
                                             retryable=status in (429, 500, 502, 503, 504)) from item
                    raise APIConnectionError(f"Addis chat failed: {item}") from item
                if first:
                    first = False
                    log.info("Addis LLM first token after %.0f ms (req %s)", (time.monotonic() - t_start) * 1000,
                             request_id[:6])
                yield item
        finally:
            stop.set()


class LLMStream(llm.LLMStream):
    def __init__(self, llm_: LLM, *, chat_ctx: llm.ChatContext, tools: list, conn_options: APIConnectOptions) -> None:
        super().__init__(llm_, chat_ctx=chat_ctx, tools=tools, conn_options=conn_options)
        self._addis = llm_

    async def _run(self) -> None:
        system, messages = chat_items_to_addis(self._chat_ctx.items)
        if not messages:
            messages = [{"role": "user", "content": "(the caller connected)"}]
        request_id = uuid.uuid4().hex
        async for text in self._addis.iter_text(system, messages):
            self._event_ch.send_nowait(llm.ChatChunk(
                id=request_id, delta=llm.ChoiceDelta(role="assistant", content=text)))
"""Addis Scribe live-transcription protocol (no LiveKit imports; websocket is injected, so it is testable).

Flow (Addis docs: Speech-to-text > Live transcription):
  1. POST {base}/api/v1/scribe/sessions  {backend, chunk, request_id, [language]}   (x-api-key)
       -> data.websocket_url + one-use ticket (valid 60 s)
  2. open websocket, first text frame {"type":"session.authenticate","token":<ticket>}
  3. wait for {"type":"session.created"}
  4. send binary frames: raw PCM16 LE, 16 kHz, mono (~100 ms = 3200 bytes each)
  5. server emits transcript.partial {text: <running text>} ...
  6. send {"type":"audio.finish"} -> server emits transcript.completed {data:{text,usage}}
Limits: 15 min / session, 3 concurrent live sessions per account (the caller falls back to batch on 429).
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Awaitable, Callable, Protocol

from ._audio import PCM_CHUNK_BYTES

log = logging.getLogger("voice_agent.addis.scribe")


class ScribeError(RuntimeError):
    def __init__(self, message: str, *, status: int | None = None, retryable: bool = True):
        super().__init__(message)
        self.status = status
        self.retryable = retryable


class WebSocketLike(Protocol):
    async def send_str(self, data: str) -> None: ...
    async def send_bytes(self, data: bytes) -> None: ...
    async def receive_json(self) -> dict | None: ...   # None => closed
    async def close(self) -> None: ...


def session_body(*, backend: str, chunk: str, request_id: str, language: str) -> dict:
    body = {"backend": backend, "chunk": chunk, "request_id": request_id}
    if language and language != "am":   # Amharic is the default; omit as the docs show
        body["language"] = language
    return body


def extract_ticket(session_response: dict) -> tuple[str, str]:
    """Return (websocket_url, ticket). The docs name data.websocket_url; the ticket field is `token`
    in the sibling realtime-voice API, so accept `token` or `ticket`."""
    data = session_response.get("data", session_response)
    url = data.get("websocket_url") or data.get("websocketUrl")
    ticket = data.get("token") or data.get("ticket")
    if not url or not ticket:
        raise ScribeError(f"Unexpected Scribe session response keys: {sorted(data)}", retryable=False)
    return url, ticket


class LiveUtterance:
    """One live transcription session covering exactly one spoken utterance."""

    def __init__(self, ws: WebSocketLike, *, on_partial: Callable[[str], None] | None = None) -> None:
        self._ws = ws
        self._on_partial = on_partial
        self._pending = bytearray()
        self._final: str | None = None
        self._partial = ""
        self._done = asyncio.Event()
        self._error: Exception | None = None
        self._created = asyncio.Event()
        self._reader: asyncio.Task | None = None
        self._seen: set[str] = set()

    @property
    def partial_text(self) -> str:
        return self._partial

    @property
    def alive(self) -> bool:
        """False once the reader stopped (socket closed / error / completed)."""
        return self._reader is not None and not self._reader.done()

    def set_on_partial(self, cb: Callable[[str], None] | None) -> None:
        self._on_partial = cb

    async def open(self, ticket: str, *, timeout: float = 8.0) -> None:
        await self._ws.send_str(json.dumps({"type": "session.authenticate", "token": ticket}))
        self._reader = asyncio.create_task(self._read_loop(), name="addis-scribe-reader")
        try:
            await asyncio.wait_for(self._created.wait(), timeout)
        except asyncio.TimeoutError as exc:
            await self.abort()
            raise ScribeError("Timed out waiting for session.created") from exc
        if self._error:
            raise ScribeError(str(self._error))

    async def _read_loop(self) -> None:
        try:
            while True:
                event = await self._ws.receive_json()
                if event is None:
                    break
                etype = event.get("type", "")
                self._seen.add(etype)
                if etype not in ("transcript.partial",):
                    log.info("scribe event: %s", etype)
                if etype == "session.created":
                    self._created.set()
                elif etype == "transcript.partial":
                    self._partial = event.get("text", self._partial)
                    if self._on_partial:
                        self._on_partial(self._partial)
                elif etype == "transcript.completed":
                    self._final = (event.get("data") or {}).get("text", self._partial)
                    self._done.set()
                    break
                elif etype == "error":
                    self._error = ScribeError(json.dumps(event), retryable=False)
                    self._created.set()
                    self._done.set()
                    break
        except Exception as exc:  # noqa: BLE001
            self._error = exc
            self._created.set()
            self._done.set()
        finally:
            self._created.set()
            self._done.set()

    async def push(self, pcm: bytes) -> None:
        """Buffer PCM and send in ~100 ms binary frames."""
        self._pending.extend(pcm)
        while len(self._pending) >= PCM_CHUNK_BYTES:
            chunk = bytes(self._pending[:PCM_CHUNK_BYTES])
            del self._pending[:PCM_CHUNK_BYTES]
            await self._ws.send_bytes(chunk)

    async def finish(self, *, timeout: float = 2.5) -> str:
        """Flush remaining audio, request the final transcript, and wait for it.

        If ``transcript.completed`` does not arrive in time but partial transcripts did, the last partial is
        used (better than losing the utterance). With neither, ScribeError is raised so the caller can fall back
        to the batch endpoint."""
        if self._pending:
            await self._ws.send_bytes(bytes(self._pending))
            self._pending.clear()
        await self._ws.send_str(json.dumps({"type": "audio.finish"}))
        try:
            await asyncio.wait_for(self._done.wait(), timeout)
        except asyncio.TimeoutError as exc:
            if self._partial.strip():
                log.warning("transcript.completed not received in %.1fs (events seen: %s); using last partial",
                            timeout, sorted(self._seen))
                await self.abort()
                return self._partial.strip()
            log.warning("transcript.completed not received in %.1fs and no partials (events seen: %s)",
                        timeout, sorted(self._seen))
            await self.abort()
            raise ScribeError("Timed out waiting for transcript.completed") from exc
        await self.abort()
        if self._error and self._final is None:
            raise ScribeError(str(self._error))
        return (self._final if self._final is not None else self._partial).strip()

    async def abort(self) -> None:
        if self._reader and not self._reader.done():
            self._reader.cancel()
        try:
            await self._ws.close()
        except Exception:  # noqa: BLE001
            pass


WsFactory = Callable[[str], Awaitable[WebSocketLike]]
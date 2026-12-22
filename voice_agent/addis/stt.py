"""Addis AI Scribe STT plugin for LiveKit Agents.

Streaming strategy (utterance-level, because a phone call is a continuous stream but Scribe live sessions
are short-lived and capped at 3 concurrent per account):

  VAD detects speech start  -> open a Scribe live WebSocket, replay ~300 ms pre-roll, stream audio
                               (interim transcripts -> INTERIM_TRANSCRIPT)
  VAD detects speech end    -> audio.finish -> transcript.completed -> FINAL_TRANSCRIPT
  any live failure / busy   -> transparently fall back to batch ``/scribe/transcribe`` on the buffered audio

``mode="batch"`` skips the live session entirely (higher concurrency: 10 vs 3, slightly higher latency).
"""
from __future__ import annotations

import asyncio
import collections
import json
import logging
import time
import uuid
from dataclasses import dataclass

import aiohttp
from livekit import rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    APITimeoutError,
    stt,
    utils,
    vad as vad_lib,
)
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.utils import is_given

from ._audio import pcm16_to_wav
from ._scribe import LiveUtterance, ScribeError, extract_ticket, session_body

log = logging.getLogger("voice_agent.addis.stt")

SAMPLE_RATE = 16000
PRE_ROLL_SECONDS = 0.3
SPARE_MAX_AGE = 45.0   # seconds an idle spare session is trusted before being replaced
BATCH_CHUNK = "1120ms"   # HTTP default; allowed: 320ms | 1120ms


@dataclass
class _Options:
    api_key: str
    base_url: str
    language: str
    backend: str
    chunk: str
    mode: str


class _AiohttpWs:
    """Adapts aiohttp's websocket to scribe.WebSocketLike."""

    def __init__(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        self._ws = ws

    async def send_str(self, data: str) -> None:
        await self._ws.send_str(data)

    async def send_bytes(self, data: bytes) -> None:
        await self._ws.send_bytes(data)

    async def receive_json(self) -> dict | None:
        while True:
            msg = await self._ws.receive()
            if msg.type == aiohttp.WSMsgType.TEXT:
                return json.loads(msg.data)
            if msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.CLOSING,
                            aiohttp.WSMsgType.ERROR):
                return None

    async def close(self) -> None:
        await self._ws.close()


class STT(stt.STT):
    def __init__(self, *, api_key: str, language: str = "am", base_url: str = "https://api.addisassistant.com",
                 backend: str = "turbo", mode: str = "live", chunk: str = "320ms",
                 vad: vad_lib.VAD | None = None, http_session: aiohttp.ClientSession | None = None) -> None:
        super().__init__(capabilities=stt.STTCapabilities(streaming=True, interim_results=True))
        if not api_key:
            raise ValueError("Addis STT requires an API key (ADDIS_API_KEY)")
        self._opts = _Options(api_key=api_key, base_url=base_url.rstrip("/"), language=language,
                              backend=backend, chunk=chunk, mode=mode)
        self._vad = vad
        self._session = http_session
        self._spare: tuple[LiveUtterance, str, float] | None = None
        self._spare_task: asyncio.Task | None = None

    @property
    def model(self) -> str:
        return f"scribe-{self._opts.backend}"

    @property
    def provider(self) -> str:
        return "addis-ai"

    def update_options(self, *, language: str) -> None:
        """Switch language mid-call; new utterances use it immediately."""
        self._opts.language = language

    def _http(self) -> aiohttp.ClientSession:
        if self._session is None:
            self._session = utils.http_context.http_session()
        return self._session

    # ---- batch (also the live fallback) -------------------------------------------------------
    async def _transcribe_pcm(self, pcm: bytes, sample_rate: int, language: str, conn_options: APIConnectOptions) -> str:
        form = aiohttp.FormData()
        form.add_field("audio", pcm16_to_wav(pcm, sample_rate), filename="utterance.wav", content_type="audio/wav")
        # Addis takes these as QUERY parameters (not form fields): backend, chunk, request_id, language.
        params = {"backend": self._opts.backend, "chunk": BATCH_CHUNK, "language": language,
                  "request_id": f"lk-{uuid.uuid4().hex}"}
        try:
            async with self._http().post(
                f"{self._opts.base_url}/api/v1/scribe/transcribe", data=form, params=params,
                headers={"x-api-key": self._opts.api_key},
                timeout=aiohttp.ClientTimeout(total=conn_options.timeout),
            ) as resp:
                body = await resp.json(content_type=None)
                if resp.status >= 400 or resp.status == 202:
                    raise APIStatusError(message=f"Addis STT {resp.status}: {json.dumps(body)[:300]}",
                                         status_code=resp.status, body=body,
                                         retryable=resp.status in (202, 409, 429, 500, 502, 503, 504))
                return ((body.get("data") or {}).get("text") or "").strip()
        except asyncio.TimeoutError as exc:
            raise APITimeoutError() from exc
        except aiohttp.ClientError as exc:
            raise APIConnectionError(str(exc)) from exc

    async def _recognize_impl(self, buffer, *, language: NotGivenOr[str] = NOT_GIVEN,
                              conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS) -> stt.SpeechEvent:
        lang = language if is_given(language) else self._opts.language
        frame = rtc.combine_audio_frames(buffer)
        text = await self._transcribe_pcm(bytes(frame.data), frame.sample_rate, lang, conn_options)
        return _final_event(text, lang)

    # ---- streaming -------------------------------------------------------------------------------
    def stream(self, *, language: NotGivenOr[str] = NOT_GIVEN,
               conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS) -> "SpeechStream":
        if self._vad is None:
            raise ValueError("addis.STT.stream() needs a VAD (pass vad=silero.VAD.load()) to segment utterances")
        return SpeechStream(stt=self, conn_options=conn_options,
                            language=language if is_given(language) else self._opts.language)

    async def _open_live(self, language: str, on_partial=None) -> LiveUtterance:
        o = self._opts
        try:
            async with self._http().post(
                f"{o.base_url}/api/v1/scribe/sessions",
                json=session_body(backend=o.backend, chunk=o.chunk, request_id=f"lk-{uuid.uuid4().hex}", language=language),
                headers={"x-api-key": o.api_key}, timeout=aiohttp.ClientTimeout(total=5),
            ) as resp:
                body = await resp.json(content_type=None)
                if resp.status >= 400:
                    raise ScribeError(f"session create {resp.status}: {json.dumps(body)[:200]}", status=resp.status)
            url, ticket = extract_ticket(body)
            ws = await self._http().ws_connect(url, heartbeat=20)
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            raise ScribeError(f"live session unavailable: {exc}") from exc
        lu = LiveUtterance(_AiohttpWs(ws), on_partial=on_partial)
        await lu.open(ticket)          # session.authenticate -> wait for session.created (~1-4 s)
        return lu

    # ---- warm spare session: opening takes seconds, so keep one ready between utterances -------
    def prewarm_live(self, language: str | None = None) -> None:
        """Open a spare live session in the background (no-op if one is fresh or already opening)."""
        if self._opts.mode != "live":
            return
        lang = language or self._opts.language
        sp = self._spare
        if sp and sp[0].alive and sp[1] == lang and time.monotonic() - sp[2] < SPARE_MAX_AGE:
            return
        if self._spare_task and not self._spare_task.done():
            return
        self._spare_task = asyncio.create_task(self._warm(lang), name="addis-scribe-warm")

    async def _warm(self, lang: str) -> None:
        try:
            lu = await self._open_live(lang)
        except Exception as exc:  # noqa: BLE001
            log.warning("Addis live STT pre-warm failed: %s", exc)
            return
        old, self._spare = self._spare, (lu, lang, time.monotonic())
        if old:
            await old[0].abort()
        log.info("Addis live STT spare session ready")

    async def _take_live(self, language: str, on_partial=None) -> LiveUtterance:
        sp, self._spare = self._spare, None
        if sp and sp[0].alive and sp[1] == language and time.monotonic() - sp[2] < SPARE_MAX_AGE:
            sp[0].set_on_partial(on_partial)
            return sp[0]
        if sp:
            await sp[0].abort()
        if self._spare_task and not self._spare_task.done():     # one is already opening: reuse it, don't open a 2nd
            await asyncio.wait({self._spare_task}, timeout=6)
            sp, self._spare = self._spare, None
            if sp and sp[0].alive and sp[1] == language:
                sp[0].set_on_partial(on_partial)
                return sp[0]
        log.info("No warm Addis live session; opening one now (slow path)")
        return await self._open_live(language, on_partial=on_partial)


def _final_event(text: str, language: str) -> stt.SpeechEvent:
    return stt.SpeechEvent(type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                           alternatives=[stt.SpeechData(language=language, text=text)])


class SpeechStream(stt.RecognizeStream):
    def __init__(self, *, stt: STT, conn_options: APIConnectOptions, language: str) -> None:
        super().__init__(stt=stt, conn_options=conn_options, sample_rate=SAMPLE_RATE)
        self._addis = stt
        self._language = language

    def update_language(self, language: str) -> None:
        self._language = language

    async def _run(self) -> None:
        vad_stream = self._addis._vad.stream()
        speaking = False
        pre_roll: collections.deque[bytes] = collections.deque()
        pre_roll_bytes = 0
        pre_roll_cap = int(SAMPLE_RATE * 2 * PRE_ROLL_SECONDS)
        live: LiveUtterance | None = None
        live_failed = False
        pending_live: asyncio.Task | None = None
        utter_buf: list[bytes] = []   # audio captured while the live socket is still connecting

        def interim(text: str) -> None:
            if text:
                self._event_ch.send_nowait(stt.SpeechEvent(
                    type=stt.SpeechEventType.INTERIM_TRANSCRIPT,
                    alternatives=[stt.SpeechData(language=self._language, text=text)]))

        async def start_live() -> None:
            nonlocal live, live_failed, pre_roll_bytes
            if self._addis._opts.mode != "live":
                return
            snapshot = list(pre_roll)
            pre_roll.clear()
            pre_roll_bytes = 0
            try:
                lu = await self._addis._take_live(self._language, on_partial=interim)
                for chunk in snapshot:
                    await lu.push(chunk)
                while utter_buf:                      # drain audio that arrived while connecting
                    await lu.push(utter_buf.pop(0))
                live = lu                             # no await between the empty check and this line
            except ScribeError as exc:
                live_failed = True
                log.warning("Addis live STT unavailable, using batch for this utterance: %s", exc)

        async def forward_input() -> None:
            nonlocal pre_roll_bytes
            async for item in self._input_ch:
                if isinstance(item, rtc.AudioFrame):
                    vad_stream.push_frame(item)
                    pcm = bytes(item.data)
                    if speaking:
                        if live is not None:
                            try:
                                await live.push(pcm)
                            except Exception as exc:  # noqa: BLE001 - socket died mid-utterance
                                _mark_failed(exc)
                        elif not live_failed and self._addis._opts.mode == "live":
                            utter_buf.append(pcm)
                    else:
                        pre_roll.append(pcm)
                        pre_roll_bytes += len(pcm)
                        while pre_roll_bytes > pre_roll_cap and pre_roll:
                            pre_roll_bytes -= len(pre_roll.popleft())
                elif isinstance(item, self._FlushSentinel):
                    vad_stream.flush()
            vad_stream.end_input()

        def _mark_failed(exc: Exception) -> None:
            nonlocal live_failed
            live_failed = True
            log.warning("Addis live STT failed mid-utterance, will use batch: %s", exc)

        async def consume_vad() -> None:
            nonlocal speaking, live, live_failed, pending_live
            async for ev in vad_stream:
                if ev.type == vad_lib.VADEventType.START_OF_SPEECH:
                    speaking = True
                    live, live_failed = None, False
                    utter_buf.clear()
                    self._event_ch.send_nowait(stt.SpeechEvent(type=stt.SpeechEventType.START_OF_SPEECH))
                    pending_live = asyncio.create_task(start_live())
                elif ev.type == vad_lib.VADEventType.END_OF_SPEECH:
                    speaking = False
                    if pending_live:
                        await asyncio.gather(pending_live, return_exceptions=True)
                        pending_live = None
                    text = ""
                    if live is not None and not live_failed:
                        try:
                            t0 = time.monotonic()
                            text = await live.finish()
                            log.info("live STT finish took %.0f ms -> %r", (time.monotonic() - t0) * 1000, text[:60])
                        except Exception as exc:  # noqa: BLE001
                            _mark_failed(exc)
                    if live is not None and live_failed:
                        await live.abort()                # don't leak a half-dead socket
                    if (not text) and (live is None or live_failed) and ev.frames:
                        merged = rtc.combine_audio_frames(ev.frames)
                        try:
                            text = await self._addis._transcribe_pcm(
                                bytes(merged.data), merged.sample_rate, self._language, self._conn_options)
                        except Exception as exc:  # noqa: BLE001
                            # Never let one failed utterance end the call: log it and keep listening.
                            log.error("Addis batch STT failed for one utterance (call continues): %s", exc)
                            text = ""
                    live = None
                    self._addis.prewarm_live(self._language)      # ready before the caller's next turn
                    self._event_ch.send_nowait(stt.SpeechEvent(type=stt.SpeechEventType.END_OF_SPEECH))
                    if text:
                        self._event_ch.send_nowait(_final_event(text, self._language))

        async def keep_warm() -> None:
            while True:
                self._addis.prewarm_live(self._language)
                await asyncio.sleep(15)

        tasks = [asyncio.create_task(forward_input()), asyncio.create_task(consume_vad()),
                 asyncio.create_task(keep_warm())]
        try:
            await asyncio.gather(*tasks[:2])
        finally:
            await utils.aio.cancel_and_wait(*tasks)
            if live is not None:
                await live.abort()
            await vad_stream.aclose()
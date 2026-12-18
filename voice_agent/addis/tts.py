"""Addis AI streaming TTS plugin for LiveKit Agents.

Uses ``POST /api/v1/voice/generations/stream`` (HTTP stream, length-prefixed MP3 frames). Text from the
streaming LLM is cut into sentences at ``።`` ``፧`` ``?`` ``!`` ``.`` and each sentence is synthesized as soon
as it is complete, so the caller hears the first sentence while the LLM is still writing the rest.
Addis TTS languages: am, om, ti, sid (also sw, ha, wal). Voices are listed at GET /api/v1/voice/voices.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import uuid
from dataclasses import dataclass

import aiohttp
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    APITimeoutError,
    tts,
    utils,
)

from ._framing import FrameDecoder
from ._text import SentenceBuffer, clean_for_speech

log = logging.getLogger("voice_agent.addis.tts")

SAMPLE_RATE = 44100   # output_format mp3_44100 (the only format offered on the HTTP stream)
NUM_CHANNELS = 1


@dataclass
class _Options:
    api_key: str
    base_url: str
    language: str
    voice_id: str
    output_format: str = "mp3_44100"


class TTS(tts.TTS):
    def __init__(self, *, api_key: str, language: str = "am", voice_id: str = "am-hamen",
                 base_url: str = "https://api.addisassistant.com",
                 http_session: aiohttp.ClientSession | None = None) -> None:
        super().__init__(capabilities=tts.TTSCapabilities(streaming=True),
                         sample_rate=SAMPLE_RATE, num_channels=NUM_CHANNELS)
        if not api_key:
            raise ValueError("Addis TTS requires an API key (ADDIS_API_KEY)")
        self._opts = _Options(api_key=api_key, base_url=base_url.rstrip("/"), language=language, voice_id=voice_id)
        self._session = http_session

    @property
    def model(self) -> str:
        return "addis-voices-2"

    @property
    def provider(self) -> str:
        return "addis-ai"

    def update_options(self, *, language: str | None = None, voice_id: str | None = None) -> None:
        if language:
            self._opts.language = language
        if voice_id:
            self._opts.voice_id = voice_id

    def _http(self) -> aiohttp.ClientSession:
        if self._session is None:
            self._session = utils.http_context.http_session()
        return self._session

    def synthesize(self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS) -> "ChunkedStream":
        return ChunkedStream(tts=self, input_text=text, conn_options=conn_options)

    def stream(self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS) -> "SynthesizeStream":
        return SynthesizeStream(tts=self, conn_options=conn_options)

    async def _speak_sentence(self, text: str, emitter: tts.AudioEmitter, conn_options: APIConnectOptions) -> None:
        text = clean_for_speech(text)
        if not text:
            return
        o = self._opts
        body = {"text": text, "language": o.language, "voice_id": o.voice_id,
                "output_format": o.output_format, "client_request_id": uuid.uuid4().hex}
        try:
            async with self._http().post(
                f"{o.base_url}/api/v1/voice/generations/stream", json=body,
                headers={"x-api-key": o.api_key},
                timeout=aiohttp.ClientTimeout(total=conn_options.timeout, sock_connect=conn_options.timeout),
            ) as resp:
                if resp.status >= 400:
                    detail = (await resp.text())[:300]
                    raise APIStatusError(message=f"Addis TTS {resp.status}: {detail}", status_code=resp.status,
                                         body=detail, retryable=resp.status in (409, 429, 500, 502, 503, 504))
                protocol = resp.headers.get("X-Addis-Audio-Protocol")
                if protocol is None and "json" in resp.headers.get("Content-Type", ""):
                    await self._push_json_reply(await resp.json(content_type=None), emitter)
                    return
                decoder = FrameDecoder() if protocol else None
                async for chunk in resp.content.iter_any():
                    if decoder is None:
                        emitter.push(chunk)
                    else:
                        for audio in decoder.feed(chunk):
                            if audio:
                                emitter.push(audio)
        except asyncio.TimeoutError as exc:
            raise APITimeoutError() from exc
        except aiohttp.ClientError as exc:
            raise APIConnectionError(str(exc)) from exc

    async def _push_json_reply(self, data: dict, emitter: tts.AudioEmitter) -> None:
        """Idempotent replay / non-streamed reply: inline data URL or signed audio_url."""
        payload = data.get("data", data)
        url = payload.get("audio_url") or payload.get("audioUrl") or ""
        if url.startswith("data:") and "," in url:
            emitter.push(base64.b64decode(url.split(",", 1)[1]))
            return
        if url.startswith("http"):
            async with self._http().get(url) as r:
                if r.status >= 400:
                    raise APIStatusError(message=f"audio download {r.status}", status_code=r.status, body=None)
                emitter.push(await r.read())
            return
        raise APIStatusError(message=f"Addis TTS returned no audio: {json.dumps(data)[:200]}", status_code=502, body=data)


class ChunkedStream(tts.ChunkedStream):
    def __init__(self, *, tts: TTS, input_text: str, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._addis = tts

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        output_emitter.initialize(request_id=uuid.uuid4().hex, sample_rate=SAMPLE_RATE,
                                  num_channels=NUM_CHANNELS, mime_type="audio/mp3")
        buf = SentenceBuffer()
        for sentence in buf.push(self._input_text) + buf.flush():
            await self._addis._speak_sentence(sentence, output_emitter, self._conn_options)
        output_emitter.flush()


class SynthesizeStream(tts.SynthesizeStream):
    def __init__(self, *, tts: TTS, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, conn_options=conn_options)
        self._addis = tts

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        output_emitter.initialize(request_id=uuid.uuid4().hex, sample_rate=SAMPLE_RATE,
                                  num_channels=NUM_CHANNELS, mime_type="audio/mp3", stream=True)
        buf = SentenceBuffer()
        in_segment = False

        async def speak(sentences: list[str]) -> None:
            nonlocal in_segment
            for sentence in sentences:
                if not in_segment:
                    output_emitter.start_segment(segment_id=uuid.uuid4().hex)
                    in_segment = True
                await self._addis._speak_sentence(sentence, output_emitter, self._conn_options)

        async for item in self._input_ch:
            if isinstance(item, self._FlushSentinel):
                await speak(buf.flush())
                if in_segment:
                    output_emitter.end_segment()
                    in_segment = False
            else:
                await speak(buf.push(item))

        await speak(buf.flush())
        if in_segment:
            output_emitter.end_segment()

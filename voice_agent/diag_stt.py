"""Diagnose Addis live (Scribe WebSocket) transcription, independent of LiveKit.

    python -m voice_agent.diag_stt --seconds 5            # records your microphone, then streams it
    python -m voice_agent.diag_stt --wav hello.wav        # mono 16 kHz 16-bit WAV instead

Prints EVERY message the server sends (type, timing, content) so we can see exactly what Addis does.
Never prints your API key or the one-use ticket.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid
import wave

import aiohttp

from .addis._audio import PCM_CHUNK_BYTES
from .addis._scribe import extract_ticket, session_body
from .settings import load_settings, require_addis_key


def record(seconds: float) -> bytes:
    import sounddevice as sd
    print(f"Recording {seconds:.0f}s from the default microphone... speak now (Amharic).")
    audio = sd.rec(int(seconds * 16000), samplerate=16000, channels=1, dtype="int16")
    sd.wait()
    return audio.tobytes()


def read_wav(path: str) -> bytes:
    with wave.open(path, "rb") as w:
        if (w.getnchannels(), w.getsampwidth(), w.getframerate()) != (1, 2, 16000):
            raise SystemExit("WAV must be mono, 16-bit PCM, 16000 Hz")
        return w.readframes(w.getnframes())


async def run(pcm: bytes, language: str, backend: str, chunk: str, realtime: bool) -> None:
    s = load_settings(require_livekit=False)
    key = require_addis_key(s)
    base = s.addis.base_url
    t0 = time.monotonic()

    def stamp() -> str:
        return f"[{time.monotonic() - t0:6.2f}s]"

    async with aiohttp.ClientSession() as http:
        body = session_body(backend=backend, chunk=chunk, request_id=f"diag-{uuid.uuid4().hex[:8]}", language=language)
        print(stamp(), "POST /api/v1/scribe/sessions", body)
        async with http.post(f"{base}/api/v1/scribe/sessions", json=body, headers={"x-api-key": key}) as r:
            data = await r.json(content_type=None)
            safe = json.loads(json.dumps(data))
            for k in ("token", "ticket"):
                if isinstance(safe.get("data"), dict) and k in safe["data"]:
                    safe["data"][k] = "<hidden>"
            print(stamp(), "status", r.status, "response", json.dumps(safe)[:500])
            if r.status >= 400:
                return
        url, ticket = extract_ticket(data)
        ws = await http.ws_connect(url, heartbeat=20)
        print(stamp(), "websocket connected")
        await ws.send_str(json.dumps({"type": "session.authenticate", "token": ticket}))

        created = asyncio.Event()
        done = asyncio.Event()

        async def reader() -> None:
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    print(stamp(), "<- TEXT  ", msg.data[:300])
                    try:
                        t = json.loads(msg.data).get("type")
                    except ValueError:
                        t = None
                    if t == "session.created":
                        created.set()
                    if t in ("transcript.completed", "error"):
                        done.set()
                elif msg.type == aiohttp.WSMsgType.BINARY:
                    print(stamp(), "<- BINARY", len(msg.data), "bytes", msg.data[:80])
                else:
                    print(stamp(), "<-", msg.type.name, getattr(msg, "data", ""))
            done.set()

        rd = asyncio.create_task(reader())
        try:
            await asyncio.wait_for(created.wait(), 8)
        except asyncio.TimeoutError:
            print(stamp(), "!! no session.created within 8 s")
            await ws.close()
            return

        sent = 0
        for i in range(0, len(pcm), PCM_CHUNK_BYTES):
            await ws.send_bytes(pcm[i:i + PCM_CHUNK_BYTES])
            sent += 1
            if realtime:
                await asyncio.sleep(0.1)          # 100 ms of audio per frame, like a live call
        print(stamp(), f"-> sent {sent} audio frames; sending audio.finish")
        await ws.send_str(json.dumps({"type": "audio.finish"}))
        try:
            await asyncio.wait_for(done.wait(), 20)
        except asyncio.TimeoutError:
            print(stamp(), "!! no transcript.completed / error within 20 s after audio.finish")
        await ws.close()
        rd.cancel()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seconds", type=float, default=5.0)
    p.add_argument("--wav")
    p.add_argument("--language", default="am")
    p.add_argument("--backend", default="turbo")
    p.add_argument("--chunk", default="320ms")
    p.add_argument("--fast", action="store_true", help="send audio as fast as possible instead of real time")
    a = p.parse_args()
    pcm = read_wav(a.wav) if a.wav else record(a.seconds)
    asyncio.run(run(pcm, a.language, a.backend, a.chunk, realtime=not a.fast))


if __name__ == "__main__":
    main()
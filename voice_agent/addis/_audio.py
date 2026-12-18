"""PCM helpers (stdlib only)."""
from __future__ import annotations

import io
import wave

PCM_CHUNK_BYTES = 3200  # 100 ms of 16 kHz mono PCM16, the frame size Addis Scribe recommends


def pcm16_to_wav(pcm: bytes, sample_rate: int, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return buf.getvalue()


def chunk_pcm(pcm: bytes, size: int = PCM_CHUNK_BYTES):
    for i in range(0, len(pcm), size):
        yield pcm[i:i + size]

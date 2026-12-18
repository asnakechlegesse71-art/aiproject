"""Decoder for the Addis streaming-TTS HTTP framing.

Per the Addis docs (Streaming speech, HTTP stream): each frame is a 4-byte big-endian length followed by
that many bytes. A zero-length frame comes before a final JSON completion record. Errors and idempotent
replays come back as ordinary JSON (not framed). Saving the raw framed body as .mp3 is NOT valid.
"""
from __future__ import annotations

import base64
import json
import struct
from typing import Iterator


class FrameDecoder:
    def __init__(self) -> None:
        self._buf = bytearray()
        self.finished = False        # saw the zero-length terminator
        self.trailer = bytearray()   # bytes after terminator (JSON completion record)

    def feed(self, data: bytes) -> Iterator[bytes]:
        if self.finished:
            self.trailer.extend(data)
            return
        self._buf.extend(data)
        while True:
            if len(self._buf) < 4:
                return
            (length,) = struct.unpack(">I", self._buf[:4])
            if length == 0:
                del self._buf[:4]
                self.finished = True
                self.trailer.extend(self._buf)
                self._buf.clear()
                return
            if len(self._buf) < 4 + length:
                return
            payload = bytes(self._buf[4:4 + length])
            del self._buf[:4 + length]
            yield _unwrap(payload)

    def completion_record(self) -> dict | None:
        if not self.trailer:
            return None
        try:
            return json.loads(bytes(self.trailer).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None


def _unwrap(payload: bytes) -> bytes:
    """Frames are raw audio bytes. Be tolerant if a frame is a JSON event carrying base64 audio."""
    if payload[:1] == b"{":  # MP3/WAV never start with '{'
        try:
            event = json.loads(payload.decode("utf-8"))
            audio = event.get("audio") or event.get("data", {}).get("audio")
            if isinstance(audio, str):
                return base64.b64decode(audio)
            return b""
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
            pass
    return payload


def encode_frames(chunks: list[bytes], trailer: dict | None = None) -> bytes:
    """Test helper: build a framed body."""
    out = bytearray()
    for c in chunks:
        out += struct.pack(">I", len(c)) + c
    out += struct.pack(">I", 0)
    if trailer is not None:
        out += json.dumps(trailer).encode("utf-8")
    return bytes(out)

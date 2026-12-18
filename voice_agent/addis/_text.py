"""Sentence chunking for streaming TTS (Ge'ez-aware). No third-party imports."""
from __future__ import annotations

import re

# Ethiopic full stop (።), question mark (፧), double colon stop (፨), plus Latin terminators.
_TERMINATORS = "።፧!?\n"
_DOT = "."
MIN_CHUNK_CHARS = 8


def _find_boundary(text: str) -> int:
    """Index just after the first sentence boundary, or -1."""
    for i, ch in enumerate(text):
        if ch in _TERMINATORS:
            return i + 1
        if ch == _DOT:
            nxt = text[i + 1] if i + 1 < len(text) else ""
            prev = text[i - 1] if i > 0 else ""
            # '3.5' or 'Dr.' mid-token is not a boundary; '. ' / end-of-text is
            if nxt == "" or nxt.isspace():
                if not (prev.isdigit() and nxt == ""):
                    return i + 1
    return -1


class SentenceBuffer:
    """Accumulates streamed LLM text and yields complete sentences."""

    def __init__(self, min_chars: int = MIN_CHUNK_CHARS) -> None:
        self._buf = ""
        self._min = min_chars

    def push(self, text: str) -> list[str]:
        self._buf += text
        out: list[str] = []
        while True:
            cut = _find_boundary(self._buf)
            if cut == -1:
                break
            piece, rest = self._buf[:cut], self._buf[cut:]
            # A '.' at the very end of the buffer may be mid-number ("3." then "5"); wait for more text.
            if piece.endswith(_DOT) and rest == "" and len(piece) > 1 and piece[-2].isdigit():
                break
            if len(piece.strip()) < self._min and rest.strip() == "":
                break  # too short to speak alone; wait for more text or flush()
            self._buf = rest
            if piece.strip():
                out.append(piece.strip())
        return out

    def flush(self) -> list[str]:
        rest, self._buf = self._buf.strip(), ""
        return [rest] if rest else []


def clean_for_speech(text: str) -> str:
    """Strip markdown/emoji-ish noise that TTS would read aloud."""
    text = re.sub(r"[*_`#>~]+", "", text)
    text = re.sub(r"\[(.*?)\]\((.*?)\)", r"\1", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

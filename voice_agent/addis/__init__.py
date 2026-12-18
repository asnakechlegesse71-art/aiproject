"""Addis AI plugins for LiveKit Agents (STT / streaming LLM / streaming TTS).

Imports are lazy so the pure helpers (``_text``, ``_framing``, ``_scribe``, ``_messages``) can be used and
tested without the LiveKit SDK installed.
"""
from __future__ import annotations

__all__ = ["STT", "TTS", "LLM"]


def __getattr__(name: str):
    if name == "STT":
        from .stt import STT
        return STT
    if name == "TTS":
        from .tts import TTS
        return TTS
    if name == "LLM":
        from .llm import LLM
        return LLM
    raise AttributeError(name)

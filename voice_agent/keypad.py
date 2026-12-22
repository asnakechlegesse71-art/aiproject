"""Keypad (DTMF) helpers that tolerate differences between livekit-agents / livekit-rtc releases. No hard LiveKit imports."""
from __future__ import annotations

import asyncio
import inspect
import logging
from typing import Any

log = logging.getLogger("voice_agent.keypad")

# RFC 4733 / 2833 event codes: 0-9 digits, 10 '*', 11 '#', 12-15 'A'-'D'
_CODE_TO_DIGIT = {**{i: str(i) for i in range(10)}, 10: "*", 11: "#", 12: "A", 13: "B", 14: "C", 15: "D"}


def digit_from_event(ev: Any) -> str | None:
    """Digit of a ``sip_dtmf_received`` event: use ``.digit`` when present, else map the numeric ``.code``."""
    digit = getattr(ev, "digit", None)
    if isinstance(digit, str) and digit.strip():
        return digit.strip()[:1]
    code = getattr(ev, "code", None)
    if isinstance(code, int):
        return _CODE_TO_DIGIT.get(code)
    return None


def event_participant_identity(ev: Any) -> str | None:
    who = getattr(ev, "participant", None)
    return getattr(who, "identity", None) if who is not None else None


async def _call_interrupt(obj: Any) -> bool:
    """Call ``obj.interrupt`` passing ``force=True`` only if this release's signature has it."""
    fn = getattr(obj, "interrupt", None)
    if not callable(fn):
        return False
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        params = {}
    kwargs = {"force": True} if "force" in params else {}
    result = fn(**kwargs)
    if inspect.isawaitable(result):
        await asyncio.wait_for(result, 2.0)
    return True


async def interrupt_speech(session: Any) -> bool:
    """Stop whatever the agent is saying (e.g. the language menu). Never raises; returns True if a call was made.

    Tries ``session.interrupt`` first, then the current speech handle. If neither exists the confirmation is simply
    queued behind the current speech by ``session.say``.
    """
    for target in (session, getattr(session, "current_speech", None)):
        if target is None:
            continue
        try:
            if await _call_interrupt(target):
                return True
        except Exception as exc:  # noqa: BLE001
            log.debug("interrupt on %s failed: %s", type(target).__name__, exc)
    return False
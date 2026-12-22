"""Call-level state machine for one inbound call. No LiveKit imports: all I/O is injected.

Responsibilities: resolve the dialed number via the Django backend, create/update the call record,
language switching, emergency/human escalation, goodbye (all triggered by the LLM through function tools),
silence and max-duration hangups, and exactly-once finalisation. Every backend call is best-effort: a backend outage never drops a call.
"""
from __future__ import annotations

import asyncio
import inspect
import logging
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable

from . import intents, languages
from .backend_client import BackendClient, BackendError
from .logging_setup import mask_number
from .settings import Settings
from .sip_info import CallerInfo

log = logging.getLogger("voice_agent.call")

DEFAULT_GREETING = {
    # The Amharic greeting doubles as the language menu (keypad). No key pressed -> the call simply continues in Amharic.
    "am": "ሰላም፣ ወደ አዲስ ኬር ሆስፒታል እንኳን ደህና መጡ። በአማርኛ ለመቀጠል አንድ፣ በአፋን ኦሮሞ ሁለት፣ በእንግሊዝኛ ሦስት፣ "
          "በትግርኛ አራት፣ በሲዳምኛ አምስት ይጫኑ። ወይም በአማርኛ ይናገሩ።",
    "en": "Hello, welcome to Addis Care Hospital. How can I help you today?",
    "om": "Akkam, gara Hospitaala Addis Care baga nagaan dhuftan. Akkamittan isin gargaaru?",
    "ti": "ሰላም፣ ናብ ሆስፒታል ኣዲስ ኬር እንቋዕ ደሓን መጻእኩም። ከመይ ክሕግዘኩም?",
}

# Spoken right after the caller presses a language key (in that language's own voice). Sidama has no reviewed text yet.
LANGUAGE_CHOSEN = {
    "am": "እሺ፣ በአማርኛ እንቀጥል። እንዴት ልርዳዎት?",
    "om": "Tole, Afaan Oromootiin itti fufna. Akkamittan isin gargaaru?",
    "ti": "ሕራይ፣ ብትግርኛ ንቕጽል። ከመይ ክሕግዘኩም?",
    "en": "Okay, let's continue in English. How can I help you?",
    "sid": "እሺ፣ እንቀጥል። እንዴት ልርዳዎት?",
}


@dataclass
class StartDecision:
    action: str                       # START_AGENT | PLAY_MESSAGE
    message: str = ""                 # PLAY_MESSAGE text
    greeting: str = ""
    language: str = "am"
    agent_config: dict = field(default_factory=dict)


def default_greeting(language: str) -> str:
    return DEFAULT_GREETING.get(language) or DEFAULT_GREETING["am"]   # no reviewed Sidama text yet


Say = Callable[[str], Awaitable[None]]


class CallController:
    def __init__(self, *, settings: Settings, backend: BackendClient, caller: CallerInfo, room_name: str,
                 say: Say, apply_language: Callable[[str], Awaitable[None] | None], end_room: Callable[[], Awaitable[None]],
                 transfer: Callable[[str], Awaitable[None]], is_test: bool = False) -> None:
        self.s = settings
        self.backend = backend
        self.caller = caller
        self.room_name = room_name
        self._say = say
        self._apply_language = apply_language
        self._end_room = end_room
        self._transfer = transfer
        self.is_test = is_test

        self.language = languages.normalize(settings.call.fallback_language)
        self.org_id: str | None = None
        self.call_id: str | None = None
        self.config: dict = {}
        self.turns = 0
        self.resolution: str = "ABANDONED"     # becomes RESOLVED when the call completes normally
        self.escalation_reason: str | None = None
        self.transfer_outcome: str | None = None
        self.fallback_count = 0
        self._started_at = time.monotonic()
        self._finalised = False
        self._ending = False
        self._prompted_silence = False
        self._silence_task: asyncio.Task | None = None
        self._max_task: asyncio.Task | None = None
        self._bg: set[asyncio.Task] = set()

    @property
    def ending(self) -> bool:
        return self._ending

    # ---- start ---------------------------------------------------------------------------------
    async def initialize(self) -> StartDecision:
        """Resolve the dialed number and open the call record. Never raises."""
        c = self.caller
        decision = StartDecision(action="START_AGENT", language=self.language,
                                 greeting=default_greeting(self.language))
        if not self.s.backend.service_key:
            log.warning("INTERNAL_SERVICE_KEY not set: running standalone with the default greeting")
            return decision
        try:
            res = await self.backend.resolve_inbound(
                dialed_number=c.dialed_number or "unknown", caller_number=c.caller_number or "unknown",
                is_test=self.is_test)
        except BackendError as exc:
            log.error("Backend resolve failed (%s). Answering with the default greeting so the call is not dropped.", exc)
            return decision

        if res.get("action") != "START_AGENT":
            msg = res.get("message") or "This number is not available right now."
            log.info("Backend refused call: %s", msg)
            return StartDecision(action="PLAY_MESSAGE", message=msg, language="en")

        cfg = res.get("agent_config") or {}
        self.config = cfg
        self.org_id = res.get("organization_id")
        self.language = languages.normalize(cfg.get("primary_language"), self.language)
        greeting = (cfg.get("greeting_message") or "").strip() or default_greeting(self.language)
        decision = StartDecision(action="START_AGENT", language=self.language, greeting=greeting, agent_config=cfg)

        try:
            rec = await self.backend.create_call(
                self.org_id, dialed_number=res.get("dialed_number") or c.dialed_number or "unknown",
                caller_number=c.caller_number or "unknown", config_version=cfg.get("config_version") or 1,
                language=languages.to_db_language(self.language), phone_number_id=res.get("phone_number_id"),
                sip_call_id=c.sip_call_id, livekit_room=self.room_name, is_test=bool(res.get("is_test")))
            self.call_id = rec.get("id")
        except BackendError as exc:
            log.error("Could not create call record: %s", exc)
        return decision

    def start_timers(self) -> None:
        self._max_task = asyncio.create_task(self._max_duration(), name="max-duration")

    async def _max_duration(self) -> None:
        await asyncio.sleep(self.s.call.max_call_seconds)
        log.info("Max call duration reached (%ss)", self.s.call.max_call_seconds)
        await self.hang_up("max-duration")

    # ---- language ------------------------------------------------------------------------------
    async def set_language(self, code: str) -> None:
        code = languages.normalize(code, self.language)
        if code == self.language:
            return
        log.info("Language %s -> %s", self.language, code)
        self.language = code
        result = self._apply_language(code)
        if inspect.isawaitable(result):
            await result
        if self.call_id and self.org_id:
            await self._safe_update(language=languages.to_db_language(code))

    async def choose_language(self, code: str) -> None:
        """Caller pressed a language key: switch STT, voice and prompt, then confirm in that language."""
        if self._ending:
            return
        code = languages.normalize(code, self.language)
        await self.set_language(code)                 # no-op when the language is already active
        await self._say(LANGUAGE_CHOSEN.get(code) or LANGUAGE_CHOSEN["am"])

    # ---- user turns / LLM-triggered call control -----------------------------------------------
    def note_user_turn(self) -> None:
        self.turns += 1
        self.user_active()

    def schedule(self, coro) -> None:
        """Run call control in the background (a function tool must return before the caller hears the result)."""
        task = asyncio.create_task(coro, name="call-control")
        self._bg.add(task)
        task.add_done_callback(self._bg.discard)

    async def request_staff(self) -> bool:
        """Caller asked for a person. Speaks the hand-off itself (transfer, or callback when no number)."""
        ok = await self.escalate("USER_REQUESTED", note="Caller asked for a person")
        if not ok and not self._ending:
            await self._say(intents.phrase(intents.NO_STAFF, self.language))
        return ok

    async def emergency_handoff(self) -> bool:
        await self._say(intents.emergency_note(self.language, self.s.call.emergency_number))
        return await self.escalate("KEYWORD_TRIGGER", note="Emergency reported by caller")

    async def caller_goodbye(self) -> None:
        self.resolution = "RESOLVED"
        await self.hang_up("caller-goodbye")

    # ---- escalation ----------------------------------------------------------------------------
    async def escalate(self, reason: str, note: str | None = None) -> bool:
        if not (self.org_id and self.call_id):
            log.warning("Escalation requested but no backend call record exists; continuing with the assistant")
            return False
        self.escalation_reason = reason
        try:
            res = await self.backend.escalate(self.org_id, self.call_id, reason=reason, note=note)
        except BackendError as exc:
            log.error("Escalation failed: %s", exc)
            return False
        self.resolution = "ESCALATED"
        if res.get("action") == "TRANSFER" and res.get("escalation_number"):
            await self._say(intents.phrase(intents.TRANSFERRING, self.language))
            try:
                await self._transfer(res["escalation_number"])
                self.transfer_outcome = "ANSWERED"
                await self._end_after_transfer()
            except Exception as exc:  # noqa: BLE001
                log.error("SIP transfer failed: %s", exc)
                self.transfer_outcome = "FAILED"
                try:
                    await self.backend.create_callback(self.org_id, self.call_id,
                                                       caller_number=self.caller.caller_number or "unknown",
                                                       note=f"Transfer failed ({reason}); please call back")
                except BackendError:
                    pass
                await self._say(intents.phrase(intents.CALLBACK, self.language))
                await self.hang_up("transfer-failed")
        else:
            await self._say(intents.phrase(intents.CALLBACK, self.language))
            await self.hang_up("callback-created")
        return True

    async def _end_after_transfer(self) -> None:
        # After a successful REFER the caller is no longer our participant; just finalise.
        self._ending = True

    # ---- silence / termination -----------------------------------------------------------------
    async def on_user_away(self) -> None:
        if self._ending:
            return
        if not self._prompted_silence:
            self._prompted_silence = True
            await self._say(intents.phrase(intents.STILL_THERE, self.language))
            self._silence_task = asyncio.create_task(self._silence_timeout(), name="silence-timeout")

    async def _silence_timeout(self) -> None:
        await asyncio.sleep(self.s.call.silence_hangup_seconds)
        log.info("No response after prompt; ending call")
        await self.hang_up("silence")

    def user_active(self) -> None:
        self._prompted_silence = False
        if self._silence_task and not self._silence_task.done():
            self._silence_task.cancel()
            self._silence_task = None

    async def hang_up(self, reason: str) -> None:
        """Agent-initiated termination: farewell, then delete the room (LiveKit SIP sends BYE)."""
        if self._ending:
            return
        self._ending = True
        log.info("Hanging up (%s)", reason)
        if reason in ("silence", "max-duration", "caller-goodbye"):
            try:
                await self._say(intents.phrase(intents.GOODBYE, self.language))
            except Exception:  # noqa: BLE001
                log.exception("Could not play goodbye")
        try:
            await self._end_room()
        except Exception:  # noqa: BLE001
            log.exception("Could not delete room %s", self.room_name)

    # ---- finalisation --------------------------------------------------------------------------
    async def _safe_update(self, **fields) -> None:
        if not (self.org_id and self.call_id):
            return
        try:
            await self.backend.update_call(self.org_id, self.call_id, **fields)
        except BackendError as exc:
            log.error("Could not update call record: %s", exc)

    async def finish(self, reason: str = "ended") -> None:
        """Idempotent. Called on session close / participant disconnect / worker shutdown."""
        if self._finalised:
            return
        self._finalised = True
        for t in (self._silence_task, self._max_task):
            if t and not t.done():
                t.cancel()
        duration = int(time.monotonic() - self._started_at)
        if self.resolution == "ABANDONED" and self.turns >= 1 and reason in ("agent-hangup", "caller-hangup", "ended"):
            self.resolution = "RESOLVED"      # the caller had a conversation and then hung up normally
        log.info("Call finished: reason=%s turns=%d duration=%ss resolution=%s caller=%s", reason, self.turns,
                 duration, self.resolution, mask_number(self.caller.caller_number))
        fields = {"resolution_status": self.resolution, "turn_count": self.turns, "duration_seconds": duration,
                  "fallback_count": self.fallback_count}
        if self.escalation_reason:
            fields["escalation_reason"] = self.escalation_reason
        if self.transfer_outcome:
            fields["transfer_outcome"] = self.transfer_outcome
        await self._safe_update(**fields)
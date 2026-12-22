"""Executes router decisions. Pure asyncio: the call controller and backend client are injected.

``ActionResult.note`` is a short authoritative English note appended to the Addis prompt so the Addis model can tell
the caller, in the caller's own language, exactly what happened (and nothing more). ``speak=False`` means the system
already announces the outcome itself (transfer, emergency, goodbye), so the model must stay silent.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from .backend_client import BackendError
from .languages import LANGUAGES, normalize

log = logging.getLogger("voice_agent.actions")

REQUIRED_APPOINTMENT_FIELDS = ("patient_name", "department", "preferred_date")
_LABEL = {"patient_name": "the patient's full name", "department": "the department or doctor",
          "preferred_date": "the preferred date"}
_SIDE_EFFECT = {"book_appointment", "cancel_appointment", "transfer_staff", "emergency", "end_call"}


@dataclass
class Decision:
    action: str = "none"
    args: dict = field(default_factory=dict)


@dataclass
class ActionResult:
    note: str = ""
    speak: bool = True


class ActionHandler:
    def __init__(self, *, controller, backend) -> None:
        self.c = controller
        self.backend = backend
        self._last_turn: int | None = None
        self._last_result: ActionResult | None = None

    async def run(self, decision: Decision) -> ActionResult:
        act = decision.action
        # A side-effecting action runs at most once per caller turn (LiveKit may regenerate a reply).
        if act in _SIDE_EFFECT and self._last_turn == self.c.turns and self._last_result is not None:
            return self._last_result
        try:
            result = await self._dispatch(decision)
        except Exception as exc:  # noqa: BLE001
            log.exception("Action %s failed", act)
            result = ActionResult("The system had a problem. Apologise briefly and do not claim anything was done.")
        if act in _SIDE_EFFECT:
            self._last_turn, self._last_result = self.c.turns, result
        return result

    async def _dispatch(self, d: Decision) -> ActionResult:
        a, args = d.action, d.args
        if a == "set_language":
            code = normalize(args.get("language"), self.c.language)
            await self.c.set_language(code)
            return ActionResult(f"The call language is now {LANGUAGES[code].name}. Answer the caller in {LANGUAGES[code].name}.")
        if a == "transfer_staff":
            self.c.schedule(self.c.request_staff())
            return ActionResult(speak=False)
        if a == "emergency":
            self.c.schedule(self.c.emergency_handoff())
            return ActionResult(speak=False)
        if a == "end_call":
            self.c.schedule(self.c.caller_goodbye())
            return ActionResult(speak=False)
        if a == "book_appointment":
            return await self._book(args)
        if a == "lookup_appointments":
            return await self._lookup()
        if a == "cancel_appointment":
            return await self._cancel(args)
        return ActionResult(speak=True)

    # ---- appointments --------------------------------------------------------------------------
    def _unavailable(self) -> ActionResult:
        return ActionResult("The appointment system is not available right now. Apologise, do NOT say anything was "
                            "booked or cancelled, and suggest calling the hospital's main number.")

    def _ready(self) -> bool:
        return bool(self.c.org_id and self.c.call_id and self.c.s.backend.service_key)

    async def _book(self, args: dict) -> ActionResult:
        if args.get("preferred_date_text") and not args.get("preferred_date"):
            args = {**args, "preferred_date": args["preferred_date_text"]}
        missing = [f for f in REQUIRED_APPOINTMENT_FIELDS if not args.get(f)]
        if missing:
            return ActionResult("Appointment booking is in progress but NOT done. Still needed: "
                                + ", ".join(_LABEL[m] for m in missing)
                                + f". Ask the caller ONLY for {_LABEL[missing[0]]}. Do not say anything is booked.")
        if not self._ready():
            return self._unavailable()
        payload = {"call_id": self.c.call_id, "caller_number": self.c.caller.caller_number or "unknown",
                   "patient_name": args["patient_name"], "department": args["department"],
                   "preferred_date": args.get("preferred_date") if _is_iso(args.get("preferred_date")) else None,
                   "preferred_date_text": args.get("preferred_date_text") or args.get("preferred_date"),
                   "preferred_time": args.get("preferred_time"), "reason": args.get("reason"),
                   "language": self.c.language}
        try:
            appt = await self.backend.create_appointment(self.c.org_id, payload)
        except BackendError as exc:
            log.error("create_appointment failed: %s", exc)
            return self._unavailable()
        status = str((appt or {}).get("status") or "PENDING").upper()
        ref = str((appt or {}).get("reference") or (appt or {}).get("id") or "")[-6:]
        when = (appt or {}).get("scheduled_at") or payload["preferred_date_text"]
        if status == "CONFIRMED":
            return ActionResult(f"Appointment CONFIRMED for {payload['patient_name']} at {payload['department']} on "
                                f"{when}. Reference {ref}. Tell the caller exactly this and ask if they need anything else.")
        return ActionResult(f"Appointment REQUEST recorded (NOT yet confirmed) for {payload['patient_name']} at "
                            f"{payload['department']}, preferred {when}. Reference {ref}. Tell the caller the request "
                            "was recorded and the hospital will confirm it; do not say it is confirmed.")

    async def _upcoming(self) -> list | None:
        if not self._ready():
            return None
        try:
            return list(await self.backend.find_appointments(self.c.org_id, caller_number=self.c.caller.caller_number or "unknown"))
        except BackendError as exc:
            log.error("find_appointments failed: %s", exc)
            return None

    @staticmethod
    def _describe(a: dict) -> str:
        return (f"{a.get('department', '?')} on {a.get('scheduled_at') or a.get('preferred_date_text') or a.get('preferred_date') or '?'}"
                f" ({str(a.get('status', '')).lower()})")

    async def _lookup(self) -> ActionResult:
        items = await self._upcoming()
        if items is None:
            return self._unavailable()
        if not items:
            return ActionResult("No upcoming appointments were found for this phone number. Tell the caller that.")
        return ActionResult("Upcoming appointments for this phone number: "
                            + "; ".join(self._describe(a) for a in items[:3]) + ". Tell the caller.")

    async def _cancel(self, args: dict) -> ActionResult:
        items = await self._upcoming()
        if items is None:
            return self._unavailable()
        if not items:
            return ActionResult("No upcoming appointments were found for this phone number, so nothing can be cancelled.")
        target = None
        wanted = str(args.get("appointment_id") or "")
        if wanted:
            target = next((a for a in items if str(a.get("id")) == wanted or str(a.get("reference", "")) == wanted), None)
        elif len(items) == 1:
            target = items[0]
        if target is None:
            return ActionResult("Several appointments exist: " + "; ".join(self._describe(a) for a in items[:3])
                                + ". Ask the caller which one to cancel. Nothing is cancelled yet.")
        if not args.get("confirmed"):
            return ActionResult(f"Ask the caller to confirm cancelling the {self._describe(target)} appointment. "
                                "Nothing is cancelled yet.")
        try:
            await self.backend.cancel_appointment(self.c.org_id, str(target.get("id")), call_id=self.c.call_id)
        except BackendError as exc:
            log.error("cancel_appointment failed: %s", exc)
            return self._unavailable()
        return ActionResult(f"The {self._describe(target)} appointment is CANCELLED. Tell the caller.")


def _is_iso(value) -> bool:
    import re
    return bool(value) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(value)) is not None
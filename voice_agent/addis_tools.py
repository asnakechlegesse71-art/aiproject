"""Addis AI function calling for the voice agent (no LiveKit imports).

Addis tool calling is NON-streaming (docs: "Tool calling is currently non-streaming"), so a turn is:
  create(messages, tools) -> if the answer has tool_calls: run them, append the assistant message UNCHANGED (it carries
  an opaque ``addis_tool_state``) plus a ``role: tool`` result, call again -> final text.
Tools are executed by ``actions.ActionHandler`` (appointments, staff transfer, language, goodbye).
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Callable

from .actions import ActionResult, Decision

log = logging.getLogger("voice_agent.addis.tools")

LANG_ENUM = ["am", "en", "om", "ti", "sid"]


def _fn(name: str, description: str, properties: dict, required: list[str] | None = None) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required or [],
                       "additionalProperties": False}}}


STR = {"type": "string"}
TOOLS: list[dict] = [
    _fn("book_appointment",
        "Request an appointment for the caller. Call once you know the patient's name, the department or doctor and "
        "the preferred date; the system says what is still missing otherwise.",
        {"patient_name": {"type": "string", "description": "Patient's full name"},
         "department": {"type": "string", "description": "Department or doctor"},
         "preferred_date": {"type": "string", "description": "YYYY-MM-DD only if you are certain (Gregorian)"},
         "preferred_date_text": {"type": "string", "description": "The date exactly as the caller said it"},
         "preferred_time": STR, "reason": STR}),
    _fn("lookup_appointments", "List the caller's upcoming appointments (matched by their phone number).", {}),
    _fn("cancel_appointment",
        "Cancel one of the caller's appointments. Set confirmed=true only after the caller explicitly agreed.",
        {"appointment_id": STR, "confirmed": {"type": "boolean"}}),
    _fn("transfer_to_staff", "Hand the call to a staff member (reason human) or for a medical emergency.",
        {"reason": {"type": "string", "enum": ["human", "emergency"]}}, ["reason"]),
    _fn("end_call", "End the call after the caller says goodbye or has nothing more to ask.", {}),
    _fn("set_language", "Switch the call language (speech recognition, voice and answers).",
        {"language": {"type": "string", "enum": LANG_ENUM,
                      "description": "am Amharic, en English, om Afaan Oromo, ti Tigrinya, sid Sidama"}},
        ["language"]),
]


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def first_message(resp: Any) -> Any:
    choices = _get(resp, "choices") or []
    return _get(choices[0], "message") if choices else None


def to_decision(name: str, args: dict) -> Decision:
    if name == "transfer_to_staff":
        return Decision("emergency" if args.get("reason") == "emergency" else "transfer_staff", {})
    if name in ("book_appointment", "lookup_appointments", "cancel_appointment", "end_call", "set_language"):
        return Decision(name, {k: v for k, v in args.items() if v not in (None, "")})
    return Decision("none", {})


async def complete(*, create: Callable[[list[dict], list[dict] | None], Any], messages: list[dict],
                   run_tool: Callable[[Decision], Any], max_rounds: int = 3) -> str:
    """Run the tool loop and return the final spoken text ('' = say nothing). ``create`` is a blocking SDK call."""
    msgs = list(messages)
    for round_no in range(max_rounds + 1):
        use_tools = TOOLS if round_no < max_rounds else None      # last round: force a plain answer
        resp = await asyncio.to_thread(create, msgs, use_tools)
        msg = first_message(resp)
        calls = list(_get(msg, "tool_calls") or []) if msg is not None else []
        if not calls:
            return ((_get(msg, "content") or "") if msg is not None else "").strip()
        if hasattr(msg, "model_dump") and not isinstance(msg, dict):
            msg = msg.model_dump()
        msgs.append(msg)                     # unchanged: carries addis_tool_state
        silent = True
        for call in calls:
            fn = _get(call, "function") or {}
            name = _get(fn, "name") or ""
            try:
                args = json.loads(_get(fn, "arguments") or "{}")
                if not isinstance(args, dict):
                    args = {}
            except ValueError:
                args = {}
            log.info("Tool call: %s %s", name, {k: v for k, v in args.items() if k != "patient_name"})
            result: ActionResult = await run_tool(to_decision(name, args))
            silent = silent and not result.speak
            msgs.append({"role": "tool", "tool_call_id": _get(call, "id"), "name": name,
                         "content": result.note or "Done. The system announces this to the caller itself."})
        if silent:
            return ""
    return ""
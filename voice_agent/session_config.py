"""Build AgentSession / session.start keyword arguments that work across livekit-agents 1.x releases.

Newer releases group turn settings in ``turn_handling=``; older ones use flat kwargs. We inspect the
installed signature instead of pinning to one shape. Pure functions (take the parameter-name set), testable.

Turn detection is VAD-based on purpose: LiveKit's turn-detector model does not cover Amharic, Afaan Oromo,
Tigrinya or Sidama, and VAD endpointing is language-agnostic.
"""
from __future__ import annotations

import inspect
from typing import Any, Iterable


def session_kwargs(param_names: Iterable[str], *, user_away_timeout: float) -> dict[str, Any]:
    names = set(param_names)
    out: dict[str, Any] = {}
    if "turn_handling" in names:
        out["turn_handling"] = {
            "turn_detection": "vad",
            "endpointing": {"min_delay": 0.3, "max_delay": 3.0},
            "interruption": {
                "enabled": True,
                "mode": "vad",
                "min_duration": 0.4,
                "resume_false_interruption": True,
                "false_interruption_timeout": 1.5,
            },
        }
    else:  # legacy flat kwargs
        legacy = {
            "turn_detection": "vad",
            "allow_interruptions": True,
            "min_interruption_duration": 0.4,
            "min_endpointing_delay": 0.3,
            "max_endpointing_delay": 3.0,
            "resume_false_interruption": True,
            "false_interruption_timeout": 1.5,
        }
        out.update({k: v for k, v in legacy.items() if k in names})
    # Preemptive generation must be OFF: LiveKit enables it by default, and replies here can trigger real actions
    # (booking, transfer) which must only ever run on the final, confirmed caller turn.
    if "turn_handling" in names:
        out["turn_handling"]["preemptive_generation"] = {"enabled": False}
    elif "preemptive_generation" in names:
        out["preemptive_generation"] = False
    if "user_away_timeout" in names:
        out["user_away_timeout"] = user_away_timeout
    return out


def start_kwargs(*, has_room_options: bool, participant_identity: str, agent: Any, room: Any, room_io: Any) -> dict[str, Any]:
    """session.start() kwargs: close with the caller, and delete the room (=> SIP BYE) when the session ends."""
    kwargs: dict[str, Any] = {"agent": agent, "room": room}
    if has_room_options:
        kwargs["room_options"] = room_io.RoomOptions(
            participant_identity=participant_identity, close_on_disconnect=True, delete_room_on_close=True)
    else:
        kwargs["room_input_options"] = room_io.RoomInputOptions(
            participant_identity=participant_identity, close_on_disconnect=True)
    return kwargs


def signature_params(callable_: Any) -> set[str]:
    return set(inspect.signature(callable_).parameters)
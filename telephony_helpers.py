"""Telephony helpers for transferring active SIP participants via LiveKit."""

from __future__ import annotations

import logging

from livekit import api
from livekit.agents import JobContext
from livekit.protocol import sip as proto_sip

logger = logging.getLogger(__name__)


async def transfer_call(
    ctx: JobContext,
    participant_identity: str,
    escalation_number: str,
) -> bool:
    """Transfer the active SIP caller to the organization's escalation number."""
    if not escalation_number or not escalation_number.strip():
        return False

    cleaned = escalation_number.strip()
    target = cleaned if cleaned.startswith("+") else f"+{cleaned}"
    lk_api = api.LiveKitAPI()
    try:
        await lk_api.sip.transfer_sip_participant(
            proto_sip.TransferSIPParticipantRequest(
                room_name=ctx.room.name,
                participant_identity=participant_identity,
                transfer_to=f"tel:{target}",
                play_dialtone=False,
            )
        )
        return True
    except Exception:
        logger.exception("SIP transfer failed to %s", target)
        return False
    finally:
        await lk_api.aclose()

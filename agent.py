"""LiveKit Voice Agent worker entrypoint wired to aiprojectsecrate backend."""

from __future__ import annotations

import logging
import os
import time
from typing import Callable, Awaitable

from dotenv import load_dotenv
from livekit import rtc
from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    RunContext,
    WorkerOptions,
    cli,
    function_tool,
)

from backend_client import (
    VALID_ESCALATION_REASONS,
    create_call,
    create_callback_request,
    escalate_call,
    log_completed_call,
    log_unanswered_question,
    resolve_inbound_call,
    search_knowledge,
)
from telephony_helpers import transfer_call

load_dotenv()
logger = logging.getLogger(__name__)

# Plug in a 1024-dim embedding function matching aiprojectsecrate's EMBEDDING_PROVIDER.
# Signature: async def embed(text: str) -> list[float]
QueryEmbedder = Callable[[str], Awaitable[list[float]]]
_QUERY_EMBEDDER: QueryEmbedder | None = None


def register_query_embedder(fn: QueryEmbedder) -> None:
    """Register the 1024-dim query embedder used by `search_hospital_info`."""
    global _QUERY_EMBEDDER
    _QUERY_EMBEDDER = fn


def _normalize_escalation_reason(reason: str) -> str:
    upper = (reason or "").strip().upper()
    if upper in VALID_ESCALATION_REASONS:
        return upper
    if "EMERGENCY" in upper or "KEYWORD" in upper:
        return "KEYWORD_TRIGGER"
    if "CONFIDENCE" in upper or "UNKNOWN" in upper:
        return "LOW_CONFIDENCE"
    if "ERROR" in upper or "FAIL" in upper:
        return "ERROR"
    return "USER_REQUESTED"


async def entrypoint(ctx: JobContext) -> None:
    start_time = time.monotonic()
    await ctx.connect()
    participant = await ctx.wait_for_participant()

    if participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP:
        dialed_number = participant.attributes.get("sip.trunkPhoneNumber", "")
        caller_number = participant.attributes.get("sip.phoneNumber", "")
        sip_call_id = participant.attributes.get("sip.callID")
    else:
        dialed_number = os.getenv("FALLBACK_TEST_NUMBER", "")
        caller_number = "console-test"
        sip_call_id = None

    # 1. Fetch tenant-scoped configuration from POST /api/v1/internal/sip/inbound
    resolved = await resolve_inbound_call(dialed_number, caller_number)
    if resolved.get("action") != "START_AGENT":
        logger.warning(
            "Inbound call rejected by backend (action=%s, message=%s)",
            resolved.get("action"),
            resolved.get("message"),
        )
        return

    org_id: str = resolved["organization_id"]
    phone_number_id: str | None = resolved.get("phone_number_id")
    is_test: bool = bool(resolved.get("is_test", False))
    agent_cfg: dict = resolved.get("agent_config") or {}

    persona_name: str = agent_cfg.get("persona_name") or "AI Receptionist"
    greeting: str = agent_cfg.get("greeting_message") or "Hello, how can I help you today?"
    primary_language: str = agent_cfg.get("primary_language") or "am-ET"
    fallback_language: str = agent_cfg.get("fallback_language") or "en-US"
    tone: str = agent_cfg.get("tone") or "PROFESSIONAL"
    topics_to_avoid: str = agent_cfg.get("topics_to_avoid") or ""
    behavior_notes: str = agent_cfg.get("behavior_notes") or ""
    emergency_keywords: list[str] = agent_cfg.get("emergency_keywords") or []
    escalation_number: str = agent_cfg.get("escalation_number") or ""
    rag_threshold: float = float(
        agent_cfg["fallback_threshold"]
        if agent_cfg.get("fallback_threshold") is not None
        else 0.5
    )
    config_version: int = int(agent_cfg.get("config_version") or 1)

    # Create IN_PROGRESS call row so call_id is available for telemetry and escalations
    created_call = await create_call(
        organization_id=org_id,
        dialed_number=resolved.get("dialed_number") or dialed_number,
        caller_number=resolved.get("caller_number") or caller_number,
        config_version=config_version,
        phone_number_id=phone_number_id,
        language=primary_language,
        sip_call_id=sip_call_id,
        livekit_room=ctx.room.name,
        is_test=is_test,
    )
    call_id: str | None = created_call.get("id") if created_call else None

    stats: dict = {
        "turn_count": 0,
        "fallback_count": 0,
        "resolution_status": "RESOLVED",
        "escalation_reason": None,
        "transfer_outcome": None,
        "language": primary_language,
    }

    # 2. Dynamic system prompt
    keywords_text = ", ".join(emergency_keywords) if emergency_keywords else "none specified"
    avoid_section = f"\nTopics to avoid: {topics_to_avoid}" if topics_to_avoid else ""
    notes_section = f"\nBehavior notes: {behavior_notes}" if behavior_notes else ""
    instructions = (
        f"You are {persona_name}, a hospital AI receptionist. "
        f"Tone: {tone}. Primary language: {primary_language} (fallback: {fallback_language})."
        f"{notes_section}"
        f"{avoid_section}\n"
        "Never provide medical diagnoses. Always call `search_hospital_info` before answering "
        "questions about hospital services, hours, doctors, or policies.\n"
        f"If the caller mentions any emergency keyword ({keywords_text}) or asks to speak to a human, "
        "immediately call `escalate_to_human`."
    )

    # 3. Tools bound to this tenant's call
    @function_tool()
    async def search_hospital_info(context: RunContext, query: str) -> str:
        """Search the hospital's knowledge base for verified information."""
        if _QUERY_EMBEDDER is None:
            logger.warning("No 1024-dim query embedder registered; logging question as unanswered.")
            stats["fallback_count"] += 1
            await log_unanswered_question(
                org_id,
                query,
                call_id,
                language=stats["language"],
                top_similarity=None,
            )
            return (
                "Knowledge search embedding is not configured yet. "
                "Politely let the caller know and offer to take a callback request or transfer them."
            )

        query_embedding = await _QUERY_EMBEDDER(query)
        result = await search_knowledge(
            org_id,
            query_embedding,
            top_k=5,
            min_similarity=rag_threshold,
        )
        matches = result.get("matches") or []
        below_threshold = bool(result.get("below_threshold", not matches))
        top_similarity = result.get("top_similarity")

        if below_threshold or not matches:
            stats["fallback_count"] += 1
            await log_unanswered_question(
                org_id,
                query,
                call_id,
                language=stats["language"],
                top_similarity=top_similarity,
            )
            return (
                "No sufficiently confident answer was found in the hospital knowledge base. "
                "Politely let the caller know and offer to take a callback request or transfer them."
            )
        return "\n".join(m.get("content", "") for m in matches)

    @function_tool()
    async def escalate_to_human(context: RunContext, reason: str) -> str:
        """Transfer the caller to a human receptionist or create a callback request."""
        escalation_reason = _normalize_escalation_reason(reason)
        stats["resolution_status"] = "ESCALATED"
        stats["escalation_reason"] = escalation_reason

        backend_action = None
        target_number = escalation_number
        if call_id:
            esc = await escalate_call(org_id, call_id, reason=escalation_reason, note=reason)
            if esc:
                backend_action = esc.get("action")
                target_number = esc.get("escalation_number") or target_number

        if target_number:
            transferred = await transfer_call(ctx, participant.identity, target_number)
            if transferred:
                stats["transfer_outcome"] = "ANSWERED"
                return "Transferring the caller to a human receptionist now."
            stats["transfer_outcome"] = "FAILED"

        if backend_action != "CALLBACK_CREATED":
            await create_callback_request(org_id, caller_number, note=reason, call_id=call_id)

        return (
            "I could not connect the transfer right now, so I have logged a callback request "
            "for the hospital team to reach back out shortly."
        )

    # 4. Shutdown callback to finalize call telemetry in Calls History
    async def on_shutdown() -> None:
        duration_seconds = max(0, round(time.monotonic() - start_time))
        await log_completed_call(
            org_id,
            call_id,
            {
                "language": stats["language"],
                "resolution_status": stats["resolution_status"],
                "escalation_reason": stats["escalation_reason"],
                "transfer_outcome": stats["transfer_outcome"],
                "fallback_count": stats["fallback_count"],
                "turn_count": stats["turn_count"],
                "duration_seconds": duration_seconds,
            },
        )

    ctx.add_shutdown_callback(on_shutdown)

    # 5. Wire `instructions`, `greeting`, and tools into Agent + AgentSession with your STT/LLM/TTS/VAD.
    _agent = Agent(
        instructions=instructions,
        tools=[search_hospital_info, escalate_to_human],
    )
    # Example once STT/LLM/TTS/VAD plugins are configured:
    # session = AgentSession(stt=..., llm=..., tts=..., vad=...)
    # await session.start(room=ctx.room, agent=_agent)
    # await session.generate_reply(instructions=f"Greet the caller with: {greeting}")
    logger.info(
        "Voice agent ready for org=%s call_id=%s persona=%s (configure STT/LLM/TTS/VAD on AgentSession).",
        org_id,
        call_id,
        persona_name,
    )
    _ = AgentSession, greeting, _agent


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))

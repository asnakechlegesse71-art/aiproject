"""Async HTTP client for internal LiveKit voice-worker <-> Django backend APIs."""

from __future__ import annotations

import logging
import os
from typing import Any

import httpx

logger = logging.getLogger(__name__)

VALID_LANGUAGES = {"am-ET", "en-US"}
VALID_RESOLUTION_STATUSES = {"RESOLVED", "ESCALATED", "ABANDONED", "FAILED", "IN_PROGRESS"}
VALID_ESCALATION_REASONS = {"USER_REQUESTED", "LOW_CONFIDENCE", "KEYWORD_TRIGGER", "ERROR"}
VALID_TRANSFER_OUTCOMES = {"ANSWERED", "NO_ANSWER", "BUSY", "FAILED"}


def _get_base_url() -> str:
    url = os.environ.get("BACKEND_BASE_URL", "").strip().rstrip("/")
    if not url:
        raise RuntimeError("BACKEND_BASE_URL environment variable is not set.")
    return url


def _get_headers() -> dict[str, str]:
    service_key = os.environ.get("INTERNAL_SERVICE_KEY", "").strip()
    if not service_key:
        raise RuntimeError("INTERNAL_SERVICE_KEY environment variable is not set.")
    return {
        "X-Service-Key": service_key,
        "Content-Type": "application/json",
    }


def _unwrap_data(resp: httpx.Response) -> dict[str, Any]:
    body = resp.json()
    if isinstance(body, dict) and "data" in body:
        return body["data"]
    return body


async def resolve_inbound_call(
    dialed_number: str,
    caller_number: str | None = None,
    is_test: bool = False,
) -> dict[str, Any]:
    """Resolve tenant and agent configuration via POST /api/v1/internal/sip/inbound."""
    payload = {
        "dialed_number": dialed_number,
        "caller_number": (caller_number or "").strip() or "unknown",
        "is_test": is_test,
    }
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.post(
            f"{_get_base_url()}/api/v1/internal/sip/inbound",
            json=payload,
            headers=_get_headers(),
        )
        resp.raise_for_status()
        return _unwrap_data(resp)


async def resolve_phone_number(dialed_number: str) -> dict[str, Any]:
    """Lightweight number lookup via POST /api/v1/internal/numbers/resolve."""
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.post(
            f"{_get_base_url()}/api/v1/internal/numbers/resolve",
            json={"dialed_number": dialed_number},
            headers=_get_headers(),
        )
        resp.raise_for_status()
        return _unwrap_data(resp)


async def create_call(
    organization_id: str,
    dialed_number: str,
    caller_number: str,
    config_version: int,
    *,
    phone_number_id: str | None = None,
    language: str = "am-ET",
    sip_call_id: str | None = None,
    livekit_room: str | None = None,
    is_test: bool = False,
) -> dict[str, Any] | None:
    """Create an IN_PROGRESS call row via POST /api/v1/internal/organizations/{org_id}/calls."""
    lang = language if language in VALID_LANGUAGES else "am-ET"
    payload: dict[str, Any] = {
        "dialed_number": dialed_number,
        "caller_number": caller_number,
        "config_version": max(1, int(config_version)),
        "language": lang,
        "is_test": is_test,
    }
    if phone_number_id:
        payload["phone_number_id"] = phone_number_id
    if sip_call_id:
        payload["sip_call_id"] = sip_call_id
    if livekit_room:
        payload["livekit_room"] = livekit_room

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                f"{_get_base_url()}/api/v1/internal/organizations/{organization_id}/calls",
                json=payload,
                headers=_get_headers(),
            )
            resp.raise_for_status()
            return _unwrap_data(resp)
    except Exception:
        logger.exception("Failed to create call record for org=%s", organization_id)
        return None


async def search_knowledge(
    organization_id: str,
    query_embedding: list[float],
    *,
    top_k: int = 5,
    min_similarity: float | None = None,
) -> dict[str, Any]:
    """Query tenant-scoped 1024-dim pgvector retrieval via POST /api/v1/internal/organizations/{org_id}/retrieval/search."""
    payload: dict[str, Any] = {
        "query_embedding": query_embedding,
        "top_k": max(1, min(20, int(top_k))),
    }
    if min_similarity is not None:
        payload["min_similarity"] = float(min_similarity)

    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.post(
            f"{_get_base_url()}/api/v1/internal/organizations/{organization_id}/retrieval/search",
            json=payload,
            headers=_get_headers(),
        )
        resp.raise_for_status()
        return _unwrap_data(resp)


async def log_unanswered_question(
    organization_id: str,
    question_text: str,
    call_id: str | None = None,
    *,
    language: str = "am-ET",
    top_similarity: float | None = None,
) -> dict[str, Any] | None:
    """Log low-confidence questions via POST /api/v1/internal/organizations/{org_id}/unanswered-questions."""
    if not call_id:
        logger.warning("Skipping unanswered question log because call_id is missing (org=%s).", organization_id)
        return None

    lang = language if language in VALID_LANGUAGES else "am-ET"
    payload: dict[str, Any] = {
        "call_id": call_id,
        "question_text": question_text,
        "language": lang,
    }
    if top_similarity is not None:
        payload["top_similarity"] = float(top_similarity)

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                f"{_get_base_url()}/api/v1/internal/organizations/{organization_id}/unanswered-questions",
                json=payload,
                headers=_get_headers(),
            )
            resp.raise_for_status()
            return _unwrap_data(resp)
    except Exception:
        logger.exception("Failed to log unanswered question for org=%s call_id=%s", organization_id, call_id)
        return None


async def escalate_call(
    organization_id: str,
    call_id: str,
    reason: str = "USER_REQUESTED",
    note: str | None = None,
) -> dict[str, Any] | None:
    """Mark call ESCALATED via POST /api/v1/internal/organizations/{org_id}/calls/{call_id}/escalate."""
    normalized_reason = reason if reason in VALID_ESCALATION_REASONS else "USER_REQUESTED"
    payload: dict[str, Any] = {"reason": normalized_reason}
    if note is not None:
        payload["note"] = note

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                f"{_get_base_url()}/api/v1/internal/organizations/{organization_id}/calls/{call_id}/escalate",
                json=payload,
                headers=_get_headers(),
            )
            resp.raise_for_status()
            return _unwrap_data(resp)
    except Exception:
        logger.exception("Failed to escalate call for org=%s call_id=%s", organization_id, call_id)
        return None


async def create_callback_request(
    organization_id: str,
    caller_number: str,
    note: str | None = None,
    call_id: str | None = None,
) -> dict[str, Any] | None:
    """Create a Callback Request via POST /api/v1/internal/organizations/{org_id}/callback-requests."""
    if not call_id:
        logger.warning("Skipping callback request creation because call_id is missing (org=%s).", organization_id)
        return None

    payload: dict[str, Any] = {
        "call_id": call_id,
        "caller_number": (caller_number or "").strip() or "unknown",
        "note": note,
    }
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                f"{_get_base_url()}/api/v1/internal/organizations/{organization_id}/callback-requests",
                json=payload,
                headers=_get_headers(),
            )
            resp.raise_for_status()
            return _unwrap_data(resp)
    except Exception:
        logger.exception("Failed to create callback request for org=%s call_id=%s", organization_id, call_id)
        return None


async def log_completed_call(
    organization_id: str,
    call_id: str | None,
    payload: dict[str, Any],
) -> dict[str, Any] | None:
    """Finalize call telemetry via PATCH /api/v1/internal/organizations/{org_id}/calls/{call_id}."""
    if not call_id:
        logger.warning("Skipping completed call update because call_id is missing (org=%s).", organization_id)
        return None

    clean_payload: dict[str, Any] = {}
    if payload.get("language") in VALID_LANGUAGES:
        clean_payload["language"] = payload["language"]
    if payload.get("resolution_status") in VALID_RESOLUTION_STATUSES:
        clean_payload["resolution_status"] = payload["resolution_status"]
    if "escalation_reason" in payload:
        er = payload["escalation_reason"]
        if er is None or er in VALID_ESCALATION_REASONS:
            clean_payload["escalation_reason"] = er
    if "transfer_outcome" in payload:
        to = payload["transfer_outcome"]
        if to is None or to in VALID_TRANSFER_OUTCOMES:
            clean_payload["transfer_outcome"] = to
    for int_field in ("fallback_count", "turn_count", "duration_seconds"):
        if payload.get(int_field) is not None:
            clean_payload[int_field] = int(payload[int_field])
    for opt_int_field in ("avg_response_ms", "max_response_ms"):
        if opt_int_field in payload:
            val = payload[opt_int_field]
            clean_payload[opt_int_field] = int(val) if val is not None else None
    if payload.get("ended_at") is not None:
        clean_payload["ended_at"] = payload["ended_at"]

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.patch(
                f"{_get_base_url()}/api/v1/internal/organizations/{organization_id}/calls/{call_id}",
                json=clean_payload,
                headers=_get_headers(),
            )
            resp.raise_for_status()
            return _unwrap_data(resp)
    except Exception:
        logger.exception("Failed to log completed call for org=%s call_id=%s", organization_id, call_id)
        return None

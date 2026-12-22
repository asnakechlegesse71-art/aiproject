"""Client for the existing Django internal (X-Service-Key) endpoints.

Re-uses what the project already exposes:
  POST /internal/sip/inbound                                  -> resolve dialed number + agent config
  POST /internal/organizations/{org}/calls                    -> create call record
  PATCH /internal/organizations/{org}/calls/{call}            -> update call record
  POST /internal/organizations/{org}/calls/{call}/escalate    -> escalate (transfer or callback)
  POST /internal/organizations/{org}/unanswered-questions
Stdlib only (urllib in a worker thread), so it works anywhere and is easy to test against a local server.
All methods degrade gracefully: a backend outage must never drop a patient's call.
"""
from __future__ import annotations

import asyncio
import json
import logging
import urllib.error
import urllib.request
from typing import Any

from .settings import BackendSettings

log = logging.getLogger("voice_agent.backend")


class BackendError(RuntimeError):
    def __init__(self, message: str, status: int | None = None, code: str | None = None):
        super().__init__(message)
        self.status = status
        self.code = code


class BackendClient:
    def __init__(self, settings: BackendSettings):
        self._s = settings

    # ---- low level -------------------------------------------------------------------------
    def _request_sync(self, method: str, path: str, payload: dict | None) -> Any:
        if not self._s.service_key:
            raise BackendError("INTERNAL_SERVICE_KEY is not configured", code="NOT_CONFIGURED")
        url = f"{self._s.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(url, data=data, method=method, headers={
            "Content-Type": "application/json",
            "X-Service-Key": self._s.service_key,
        })
        try:
            with urllib.request.urlopen(req, timeout=self._s.timeout_seconds) as resp:  # noqa: S310 - configured URL
                body = resp.read().decode("utf-8") or "{}"
                return json.loads(body).get("data")
        except urllib.error.HTTPError as exc:
            code = None
            message = exc.reason
            try:
                err = json.loads(exc.read().decode("utf-8")).get("error", {})
                code, message = err.get("code"), err.get("message", message)
            except Exception:  # noqa: BLE001
                pass
            raise BackendError(f"{method} {path} -> {exc.code} {code}: {message}", status=exc.code, code=code) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise BackendError(f"{method} {path} failed: {exc}") from exc

    async def _request(self, method: str, path: str, payload: dict | None = None) -> Any:
        return await asyncio.to_thread(self._request_sync, method, path, payload)

    # ---- endpoints -------------------------------------------------------------------------
    async def resolve_inbound(self, *, dialed_number: str, caller_number: str, is_test: bool = False) -> dict:
        return await self._request("POST", "/internal/sip/inbound", {
            "dialed_number": dialed_number, "caller_number": caller_number, "is_test": is_test})

    async def create_call(self, org_id: str, *, dialed_number: str, caller_number: str, config_version: int,
                          language: str, phone_number_id: str | None, sip_call_id: str | None,
                          livekit_room: str | None, is_test: bool) -> dict:
        payload = {"dialed_number": dialed_number, "caller_number": caller_number,
                   "config_version": max(1, int(config_version or 1)), "language": language,
                   "sip_call_id": sip_call_id or None, "livekit_room": livekit_room, "is_test": is_test}
        if phone_number_id:
            payload["phone_number_id"] = phone_number_id
        return await self._request("POST", f"/internal/organizations/{org_id}/calls", payload)

    async def update_call(self, org_id: str, call_id: str, **fields: Any) -> dict:
        return await self._request("PATCH", f"/internal/organizations/{org_id}/calls/{call_id}", fields)

    async def escalate(self, org_id: str, call_id: str, *, reason: str, note: str | None = None) -> dict:
        return await self._request("POST", f"/internal/organizations/{org_id}/calls/{call_id}/escalate",
                                   {"reason": reason, "note": note})

    async def unanswered_question(self, org_id: str, call_id: str, *, text: str, language: str) -> dict:
        return await self._request("POST", f"/internal/organizations/{org_id}/unanswered-questions",
                                   {"call_id": call_id, "question_text": text, "language": language})

    async def create_callback(self, org_id: str, call_id: str, *, caller_number: str, note: str | None = None) -> dict:
        return await self._request("POST", f"/internal/organizations/{org_id}/callback-requests",
                                   {"call_id": call_id, "caller_number": caller_number, "note": note})

    # ---- appointments (NEW endpoints that the Django backend must provide: see APPOINTMENTS_API.md) ----
    async def create_appointment(self, org_id: str, payload: dict) -> dict:
        return await self._request("POST", f"/internal/organizations/{org_id}/appointments", payload)

    async def find_appointments(self, org_id: str, *, caller_number: str) -> list:
        from urllib.parse import quote
        path = f"/internal/organizations/{org_id}/appointments?caller_number={quote(caller_number)}&status=upcoming"
        return await self._request("GET", path) or []

    async def cancel_appointment(self, org_id: str, appointment_id: str, *, call_id: str | None) -> dict:
        return await self._request("POST", f"/internal/organizations/{org_id}/appointments/{appointment_id}/cancel",
                                   {"call_id": call_id})
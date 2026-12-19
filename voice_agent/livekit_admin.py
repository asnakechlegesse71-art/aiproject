"""LiveKit Server + LiveKit SIP administration (official ``livekit-api`` SDK only).

* verify_connectivity()  - proves URL / API key / secret work and the SIP service API is reachable
* ensure_inbound_trunk() - idempotent inbound SIP trunk (auth, allowed addresses/numbers, numbers)
* ensure_dispatch_rule() - idempotent "individual" dispatch rule -> one new room per call + explicit
                           agent dispatch (RoomAgentDispatch) so our agent joins automatically
* list / teardown helpers
Docs: https://docs.livekit.io/telephony/accepting-calls/  (trunk, dispatch rule, workflow)
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

from .settings import Settings

log = logging.getLogger("voice_agent.livekit_admin")


class LiveKitAdminError(RuntimeError):
    pass


def _api():
    try:
        from livekit import api
    except ImportError as exc:  # pragma: no cover - exercised only on machines without the SDK
        raise LiveKitAdminError("livekit-api is not installed. Run: pip install -r requirements-voice.txt") from exc
    return api


def new_client(settings: Settings):
    api = _api()
    return api.LiveKitAPI(settings.livekit.http_url, settings.livekit.api_key, settings.livekit.api_secret)


# ---------------------------------------------------------------------------------------------
# Connectivity
# ---------------------------------------------------------------------------------------------
@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""
    required: bool = True      # optional checks (SIP, agent dispatch) never fail the report


@dataclass
class ConnectivityReport:
    checks: list[Check] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.checks if c.required)

    def add(self, name: str, ok: bool, detail: str = "", required: bool = True) -> None:
        self.checks.append(Check(name, ok, detail, required))


async def verify_connectivity(settings: Settings) -> ConnectivityReport:
    """Run each check independently so one failure does not hide the others."""
    api = _api()
    report = ConnectivityReport()

    # 1. credentials can mint a token (pure local; catches empty / malformed key+secret)
    try:
        token = (api.AccessToken(settings.livekit.api_key, settings.livekit.api_secret)
                 .with_identity("connectivity-check")
                 .with_grants(api.VideoGrants(room_join=True, room="connectivity-check"))
                 .to_jwt())
        report.add("access token", bool(token), "token minted locally")
    except Exception as exc:  # noqa: BLE001
        report.add("access token", False, str(exc))

    lk = new_client(settings)
    try:
        # 2. server reachable + key/secret accepted (authenticated RoomService call)
        try:
            rooms = await lk.room.list_rooms(api.ListRoomsRequest())
            report.add("server + credentials", True,
                       f"{settings.livekit.url} reachable, {len(rooms.rooms)} active room(s)")
        except Exception as exc:  # noqa: BLE001
            report.add("server + credentials", False, _explain(exc, settings))

        # 3. SIP API reachable (needs the SIP service connected to the same Redis as the server)
        try:
            trunks = await lk.sip.list_sip_inbound_trunk(api.ListSIPInboundTrunkRequest())
            rules = await lk.sip.list_sip_dispatch_rule(api.ListSIPDispatchRuleRequest())
            report.add("sip api", True, f"{len(trunks.items)} inbound trunk(s), {len(rules.items)} dispatch rule(s)")
        except Exception as exc:  # noqa: BLE001
            report.add("sip api", False, _explain(exc, settings), required=False)

        # 4. agent dispatch API reachable
        try:
            await lk.agent_dispatch.list_dispatch(room_name="connectivity-check-nonexistent")
            report.add("agent dispatch api", True, "reachable")
        except Exception as exc:  # noqa: BLE001
            report.add("agent dispatch api", False, _explain(exc, settings), required=False)
    finally:
        await lk.aclose()
    return report


def _explain(exc: Exception, settings: Settings) -> str:
    text = str(exc)
    low = text.lower()
    if "redis" in low or "sip not connected" in low:
        return ("the SIP service is not running (LiveKit SIP + Redis are needed for real phone calls). "
                "Not needed for the simulated-call test.")
    if "no response from servers" in low or "unavailable" in low:
        return "no agent worker is registered yet (start `python -m voice_agent.agent dev`) - not an error by itself."
    if "401" in low or "unauthorized" in low or "invalid token" in low or "signature" in low:
        return f"credentials rejected - check LIVEKIT_API_KEY/LIVEKIT_API_SECRET match the server's keys ({text})"
    if "connect" in low or "refused" in low or "resolve" in low or "timeout" in low:
        return f"cannot reach {settings.livekit.http_url} - is livekit-server running? ({text})"
    return text


# ---------------------------------------------------------------------------------------------
# Inbound trunk
# ---------------------------------------------------------------------------------------------
async def _find_trunk(lk, name: str):
    api = _api()
    res = await lk.sip.list_sip_inbound_trunk(api.ListSIPInboundTrunkRequest())
    return next((t for t in res.items if t.name == name), None)


async def ensure_inbound_trunk(settings: Settings, *, replace: bool = True) -> str:
    """Create (or recreate) the inbound trunk and return its id.

    * ``numbers``          - the hospital number(s) callers dial (SIP_INBOUND_NUMBERS)
    * ``allowed_addresses``- only these provider/PBX IPs may send INVITEs (SIP_ALLOWED_ADDRESSES)
    * ``allowed_numbers``  - optional allow-list of caller numbers (SIP_ALLOWED_NUMBERS)
    * ``auth_username/password`` - digest auth the provider/PBX must present
    """
    api = _api()
    sip = settings.sip
    if not sip.inbound_numbers:
        raise LiveKitAdminError("SIP_INBOUND_NUMBERS is empty - set the hospital phone number(s) in E.164, e.g. +251111234567")
    if not (sip.allowed_addresses or sip.auth_username):
        log.warning("Trunk has neither SIP_ALLOWED_ADDRESSES nor SIP auth - it will accept INVITEs from anyone "
                    "who can reach your SIP port. Set at least one before exposing it to the internet.")

    lk = new_client(settings)
    try:
        existing = await _find_trunk(lk, sip.trunk_name)
        if existing is not None:
            if not replace:
                return existing.sip_trunk_id
            await lk.sip.delete_sip_trunk(api.DeleteSIPTrunkRequest(sip_trunk_id=existing.sip_trunk_id))
            log.info("Deleted previous trunk %s", existing.sip_trunk_id)

        info = api.SIPInboundTrunkInfo(
            name=sip.trunk_name,
            numbers=sip.inbound_numbers,
            allowed_addresses=sip.allowed_addresses,
            allowed_numbers=sip.allowed_numbers,
            krisp_enabled=sip.krisp_enabled,
        )
        if sip.auth_username:
            info.auth_username = sip.auth_username
            info.auth_password = sip.auth_password
        created = await lk.sip.create_sip_inbound_trunk(api.CreateSIPInboundTrunkRequest(trunk=info))
        log.info("Created inbound trunk %s (%s)", created.sip_trunk_id, sip.trunk_name)
        return created.sip_trunk_id
    except LiveKitAdminError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise LiveKitAdminError(f"Could not create inbound trunk: {_explain(exc, settings)}") from exc
    finally:
        await lk.aclose()


# ---------------------------------------------------------------------------------------------
# Dispatch rule
# ---------------------------------------------------------------------------------------------
async def ensure_dispatch_rule(settings: Settings, *, trunk_ids: list[str] | None = None, replace: bool = True) -> str:
    """Create (or recreate) the inbound dispatch rule and return its id.

    ``SIPDispatchRuleIndividual(room_prefix=...)`` creates a *new room per call* (automatic room creation),
    and ``room_config.agents`` explicitly dispatches our named agent when the room is created.
    An empty ``trunk_ids`` list matches *every* inbound trunk - this is what lets the per-organisation
    trunks created by ``api.modules.telephony`` route to the same agent.
    """
    api = _api()
    sip = settings.sip
    lk = new_client(settings)
    try:
        res = await lk.sip.list_sip_dispatch_rule(api.ListSIPDispatchRuleRequest())
        existing = next((r for r in res.items if r.name == sip.dispatch_rule_name), None)
        if existing is not None:
            if not replace:
                return existing.sip_dispatch_rule_id
            await lk.sip.delete_sip_dispatch_rule(
                api.DeleteSIPDispatchRuleRequest(sip_dispatch_rule_id=existing.sip_dispatch_rule_id))
            log.info("Deleted previous dispatch rule %s", existing.sip_dispatch_rule_id)

        rule = api.SIPDispatchRule(
            dispatch_rule_individual=api.SIPDispatchRuleIndividual(room_prefix=sip.room_prefix))
        room_config = api.RoomConfiguration(agents=[
            api.RoomAgentDispatch(agent_name=sip.agent_name, metadata=json.dumps({"source": "sip-inbound"}))])
        request = api.CreateSIPDispatchRuleRequest(dispatch_rule=api.SIPDispatchRuleInfo(
            name=sip.dispatch_rule_name,
            rule=rule,
            trunk_ids=trunk_ids or [],
            hide_phone_number=sip.hide_phone_number,
            room_config=room_config,
        ))
        created = await lk.sip.create_sip_dispatch_rule(request)
        log.info("Created dispatch rule %s -> agent %r (room prefix %r)",
                 created.sip_dispatch_rule_id, sip.agent_name, sip.room_prefix)
        return created.sip_dispatch_rule_id
    except Exception as exc:  # noqa: BLE001
        raise LiveKitAdminError(f"Could not create dispatch rule: {_explain(exc, settings)}") from exc
    finally:
        await lk.aclose()


async def setup_inbound_sip(settings: Settings, *, skip_trunk: bool = False) -> dict[str, Any]:
    """Provision everything needed to receive calls. Safe to run repeatedly."""
    trunk_id = None
    if not skip_trunk:
        trunk_id = await ensure_inbound_trunk(settings)
    rule_id = await ensure_dispatch_rule(settings, trunk_ids=[trunk_id] if trunk_id else [])
    return {"trunk_id": trunk_id, "dispatch_rule_id": rule_id, "agent_name": settings.sip.agent_name,
            "room_prefix": settings.sip.room_prefix}


async def teardown_inbound_sip(settings: Settings) -> dict[str, int]:
    api = _api()
    lk = new_client(settings)
    removed = {"trunks": 0, "rules": 0}
    try:
        rules = await lk.sip.list_sip_dispatch_rule(api.ListSIPDispatchRuleRequest())
        for r in rules.items:
            if r.name == settings.sip.dispatch_rule_name:
                await lk.sip.delete_sip_dispatch_rule(
                    api.DeleteSIPDispatchRuleRequest(sip_dispatch_rule_id=r.sip_dispatch_rule_id))
                removed["rules"] += 1
        trunk = await _find_trunk(lk, settings.sip.trunk_name)
        if trunk is not None:
            await lk.sip.delete_sip_trunk(api.DeleteSIPTrunkRequest(sip_trunk_id=trunk.sip_trunk_id))
            removed["trunks"] += 1
    finally:
        await lk.aclose()
    return removed


async def list_inbound_sip(settings: Settings) -> dict[str, list[dict]]:
    api = _api()
    lk = new_client(settings)
    try:
        trunks = await lk.sip.list_sip_inbound_trunk(api.ListSIPInboundTrunkRequest())
        rules = await lk.sip.list_sip_dispatch_rule(api.ListSIPDispatchRuleRequest())
        return {
            "trunks": [{"id": t.sip_trunk_id, "name": t.name, "numbers": list(t.numbers),
                        "allowed_addresses": list(t.allowed_addresses)} for t in trunks.items],
            "rules": [{"id": r.sip_dispatch_rule_id, "name": r.name, "trunk_ids": list(r.trunk_ids)}
                      for r in rules.items],
        }
    finally:
        await lk.aclose()


# ---------------------------------------------------------------------------------------------
# Call control used by the agent
# ---------------------------------------------------------------------------------------------
async def end_call(settings: Settings, room_name: str) -> None:
    """Terminate the call for everyone by deleting the room (LiveKit SIP sends BYE to the caller)."""
    api = _api()
    lk = new_client(settings)
    try:
        await lk.room.delete_room(api.DeleteRoomRequest(room=room_name))
    finally:
        await lk.aclose()


async def transfer_call(settings: Settings, room_name: str, participant_identity: str, transfer_to: str) -> None:
    """Hand the live call to another number (SIP REFER). ``transfer_to`` like ``tel:+251911000000``."""
    api = _api()
    if not transfer_to.startswith(("tel:", "sip:")):
        transfer_to = f"tel:{transfer_to}"
    lk = new_client(settings)
    try:
        await lk.sip.transfer_sip_participant(api.TransferSIPParticipantRequest(
            participant_identity=participant_identity, room_name=room_name, transfer_to=transfer_to,
            play_dialtone=False))
    finally:
        await lk.aclose()
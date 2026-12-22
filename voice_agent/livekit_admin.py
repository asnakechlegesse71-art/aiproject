"""LiveKit Server + LiveKit SIP administration (official ``livekit-api`` SDK only).

* verify_connectivity()  - proves URL / API key / secret work and the SIP service API is reachable
* ensure_inbound_trunk() - idempotent inbound SIP trunk (auth, allowed addresses/numbers, numbers)
* ensure_dispatch_rule() - idempotent "individual" dispatch rule -> one new room per call + explicit
                           agent dispatch (RoomAgentDispatch) so our agent joins automatically
* list / teardown helpers
Docs: https://docs.livekit.io/telephony/accepting-calls/  (trunk, dispatch rule, workflow)
"""
from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import re
import secrets
import time
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

from .settings import Settings
from .sip_info import to_e164_et

log = logging.getLogger("voice_agent.livekit_admin")


class LiveKitAdminError(RuntimeError):
    pass


def _api():
    try:
        from livekit import api
    except ImportError as exc:  # pragma: no cover - exercised only on machines without the SDK
        raise LiveKitAdminError("livekit-api is not installed. Run: pip install -r requirements-voice.txt") from exc
    return api


def livekit_urls(url: str) -> tuple[str, str]:
    """(websocket_url, http_url) derived from ONE configured LIVEKIT_URL, so the two can never disagree.

    Accepts ws://, wss://, http:// or https:// (what the LiveKit Cloud dashboard shows is wss://<project>.livekit.cloud).
    Realtime (rtc / agent worker) needs ws(s); the REST/Twirp admin API needs http(s).
    """
    parsed = urlparse((url or "").strip())
    if parsed.scheme not in {"ws", "wss", "http", "https"} or not parsed.netloc:
        raise LiveKitAdminError(f"LIVEKIT_URL must look like wss://<project>.livekit.cloud or ws://localhost:7880, got {url!r}")
    secure = parsed.scheme in {"wss", "https"}
    host = parsed.netloc
    if host.endswith(".livekit.cloud") and not secure:
        secure = True                        # LiveKit Cloud only speaks TLS
    return (f"{'wss' if secure else 'ws'}://{host}", f"{'https' if secure else 'http'}://{host}")


def ws_url(settings: Settings) -> str:
    return livekit_urls(settings.livekit.url)[0]


def http_url(settings: Settings) -> str:
    return livekit_urls(settings.livekit.url)[1]


def new_client(settings: Settings):
    api = _api()
    return api.LiveKitAPI(http_url(settings), settings.livekit.api_key, settings.livekit.api_secret)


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

    try:
        ws, http = livekit_urls(settings.livekit.url)
        cloud = urlparse(http).netloc.endswith(".livekit.cloud")
        report.add("url", True, f"realtime {ws} | admin API {http}" + (" (LiveKit Cloud)" if cloud else " (self-hosted)"))
    except LiveKitAdminError as exc:
        report.add("url", False, str(exc))
        return report

    lk = new_client(settings)
    try:
        # 2. server reachable + key/secret accepted (authenticated RoomService call)
        try:
            rooms = await lk.room.list_rooms(api.ListRoomsRequest())
            report.add("server + credentials", True,
                       f"{http} reachable, {len(rooms.rooms)} active room(s)")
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
        return f"cannot reach {http_url(settings)} - is livekit-server running / is LIVEKIT_URL right? ({text})"
    return text


# ---------------------------------------------------------------------------------------------
# Inbound trunk
# ---------------------------------------------------------------------------------------------
def validate_trunk_settings(sip) -> list[str]:
    """Problems that LiveKit would reject (or silently ignore). Pure; returns human-readable messages."""
    problems: list[str] = []
    if not sip.inbound_numbers:
        problems.append("SIP_INBOUND_NUMBERS is empty - set the number(s) callers dial, E.164 (+251111234567) or a SIP "
                        "username; an empty list would accept any number and then REQUIRES auth or allowed addresses")
    for n in sip.inbound_numbers:
        if n.lower().startswith(("sip:", "sips:")):
            problems.append(f"SIP_INBOUND_NUMBERS entry {n!r}: a full SIP URI never matches - use only the number or username")
    for a in sip.allowed_addresses:
        try:
            ipaddress.ip_network(a, strict=False)
        except ValueError:
            problems.append(f"SIP_ALLOWED_ADDRESSES entry {a!r} is not an IP or CIDR (hostnames and quotes do not match)")
    if bool(sip.auth_username) != bool(sip.auth_password):
        problems.append("set BOTH SIP_AUTH_USERNAME and SIP_AUTH_PASSWORD, or neither")
    return problems


def _trunk_info(settings: Settings):
    api = _api()
    sip = settings.sip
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
    return info


async def _find_trunk(lk, name: str):
    api = _api()
    res = await lk.sip.list_sip_inbound_trunk(api.ListSIPInboundTrunkRequest())
    return next((t for t in res.items if t.name == name), None)


async def _try_update(lk, kind: str, item_id: str, info) -> bool:
    """Replace an existing trunk/rule IN PLACE (LiveKit recommends this over delete + create: calls can be rejected
    while a new trunk propagates). Returns False only when this SDK has no usable update method; a real failure
    from the server raises, leaving the old object untouched."""
    api = _api()
    if kind == "trunk":
        attempts = [("update_inbound_trunk", lambda f: f(item_id, info)),
                    ("update_sip_inbound_trunk",
                     lambda f: f(api.UpdateSIPInboundTrunkRequest(sip_trunk_id=item_id, replace=info)))]
    else:
        attempts = [("update_dispatch_rule", lambda f: f(item_id, info)),
                    ("update_sip_dispatch_rule",
                     lambda f: f(api.UpdateSIPDispatchRuleRequest(sip_dispatch_rule_id=item_id, replace=info)))]
    for name, call in attempts:
        fn = getattr(lk.sip, name, None)
        if fn is None:
            continue
        try:
            await call(fn)
            return True
        except (TypeError, AttributeError):        # signature differs in this SDK version: try the next form
            continue
    return False


async def ensure_inbound_trunk(settings: Settings, *, replace: bool = True) -> str:
    """Create or update the inbound trunk and return its id. NEVER deletes the old trunk before the new one exists.

    * ``numbers``          - the hospital number(s) callers dial (SIP_INBOUND_NUMBERS)
    * ``allowed_addresses``- only these IPs/CIDRs may send INVITEs (SIP_ALLOWED_ADDRESSES)
    * ``allowed_numbers``  - optional allow-list of caller numbers (SIP_ALLOWED_NUMBERS)
    * ``auth_username/password`` - digest auth the provider/softphone must present
    """
    api = _api()
    sip = settings.sip
    problems = validate_trunk_settings(sip)
    if problems:
        raise LiveKitAdminError("Invalid SIP trunk settings:\n  - " + "\n  - ".join(problems))
    if not (sip.allowed_addresses or sip.auth_username):
        log.warning("Trunk has neither SIP_ALLOWED_ADDRESSES nor SIP auth - it accepts INVITEs from anyone who can reach "
                    "your SIP endpoint. Set at least one before real use.")

    lk = new_client(settings)
    try:
        info = _trunk_info(settings)
        existing = await _find_trunk(lk, sip.trunk_name)
        if existing is None:
            created = await lk.sip.create_sip_inbound_trunk(api.CreateSIPInboundTrunkRequest(trunk=info))
            log.info("Created inbound trunk %s (%s)", created.sip_trunk_id, sip.trunk_name)
            return created.sip_trunk_id
        if not replace:
            return existing.sip_trunk_id
        if await _try_update(lk, "trunk", existing.sip_trunk_id, info):
            log.info("Updated inbound trunk %s in place", existing.sip_trunk_id)
            return existing.sip_trunk_id
        # SDK without an update call: create the new trunk FIRST; delete the old one only if that worked.
        created = await lk.sip.create_sip_inbound_trunk(api.CreateSIPInboundTrunkRequest(trunk=info))
        log.info("Created replacement trunk %s", created.sip_trunk_id)
        try:
            await lk.sip.delete_sip_trunk(api.DeleteSIPTrunkRequest(sip_trunk_id=existing.sip_trunk_id))
            log.info("Deleted previous trunk %s", existing.sip_trunk_id)
        except Exception as exc:  # noqa: BLE001 - the new trunk exists; an extra old one is safer than no trunk
            log.warning("New trunk created but the old trunk %s could not be deleted: %s", existing.sip_trunk_id, exc)
        return created.sip_trunk_id
    except LiveKitAdminError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise LiveKitAdminError(f"Could not create/update inbound trunk (existing one left untouched): "
                                f"{_explain(exc, settings)}") from exc
    finally:
        await lk.aclose()


# ---------------------------------------------------------------------------------------------
# Dispatch rule
# ---------------------------------------------------------------------------------------------
def _rule_info(settings: Settings, trunk_ids: list[str] | None):
    api = _api()
    sip = settings.sip
    rule = api.SIPDispatchRule(dispatch_rule_individual=api.SIPDispatchRuleIndividual(room_prefix=sip.room_prefix))
    room_config = api.RoomConfiguration(agents=[
        api.RoomAgentDispatch(agent_name=sip.agent_name, metadata=json.dumps({"source": "sip-inbound"}))])
    return api.SIPDispatchRuleInfo(name=sip.dispatch_rule_name, rule=rule, trunk_ids=trunk_ids or [],
                                   hide_phone_number=sip.hide_phone_number, room_config=room_config)


async def ensure_dispatch_rule(settings: Settings, *, trunk_ids: list[str] | None = None, replace: bool = True) -> str:
    """Create or update the inbound dispatch rule and return its id (old rule is never removed before the new one exists).

    ``SIPDispatchRuleIndividual(room_prefix=...)`` creates a *new room per call*, and ``room_config.agents``
    dispatches our named agent when the room is created. An empty ``trunk_ids`` matches every inbound trunk.
    """
    api = _api()
    sip = settings.sip
    lk = new_client(settings)
    try:
        info = _rule_info(settings, trunk_ids)
        res = await lk.sip.list_sip_dispatch_rule(api.ListSIPDispatchRuleRequest())
        existing = next((r for r in res.items if r.name == sip.dispatch_rule_name), None)
        if existing is None:
            created = await lk.sip.create_sip_dispatch_rule(api.CreateSIPDispatchRuleRequest(dispatch_rule=info))
            log.info("Created dispatch rule %s -> agent %r (room prefix %r)", created.sip_dispatch_rule_id,
                     sip.agent_name, sip.room_prefix)
            return created.sip_dispatch_rule_id
        if not replace:
            return existing.sip_dispatch_rule_id
        if await _try_update(lk, "rule", existing.sip_dispatch_rule_id, info):
            log.info("Updated dispatch rule %s in place", existing.sip_dispatch_rule_id)
            return existing.sip_dispatch_rule_id
        created = await lk.sip.create_sip_dispatch_rule(api.CreateSIPDispatchRuleRequest(dispatch_rule=info))
        log.info("Created replacement dispatch rule %s", created.sip_dispatch_rule_id)
        try:
            await lk.sip.delete_sip_dispatch_rule(
                api.DeleteSIPDispatchRuleRequest(sip_dispatch_rule_id=existing.sip_dispatch_rule_id))
            log.info("Deleted previous dispatch rule %s", existing.sip_dispatch_rule_id)
        except Exception as exc:  # noqa: BLE001
            log.warning("New rule created but the old rule %s could not be deleted: %s",
                        existing.sip_dispatch_rule_id, exc)
        return created.sip_dispatch_rule_id
    except LiveKitAdminError:
        raise                                   # already explained; do not wrap it a second time
    except Exception as exc:  # noqa: BLE001
        raise LiveKitAdminError(f"Could not create/update dispatch rule (existing one left untouched): "
                                f"{_explain(exc, settings)}") from exc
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


_TEL = re.compile(r"^\+?\d{5,15}$")


def normalize_transfer_target(raw: str) -> str:
    """Return a valid ``tel:+number`` or ``sip:user@host`` URI for SIP REFER, or raise LiveKitAdminError.

    Accepts tel:/sip:/sips: URIs and bare numbers (spaces, dashes and brackets are removed; Ethiopian local
    numbers like 0911000000 become +251911000000).
    """
    value = (raw or "").strip()
    if not value:
        raise LiveKitAdminError("transfer target is empty - set the escalation number in the hospital settings")
    low = value.lower()
    if low.startswith(("sip:", "sips:")):
        rest = value.split(":", 1)[1]
        user, _, host = rest.partition("@")
        if not user or not host:
            raise LiveKitAdminError(f"invalid SIP transfer URI {value!r}: expected sip:<user>@<host>")
        return value
    number = value[4:] if low.startswith("tel:") else value
    number = to_e164_et(re.sub(r"[\s\-().]", "", number))
    if not _TEL.match(number):
        raise LiveKitAdminError(f"invalid transfer number {value!r}: use E.164 like +251911000000, a tel: URI or a sip: URI")
    return f"tel:{number}"


async def transfer_call(settings: Settings, room_name: str, participant_identity: str, transfer_to: str) -> None:
    """Hand the live call to another number (SIP REFER). ``transfer_to``: tel:+251..., sip:user@host or a bare number."""
    api = _api()
    try:
        target = normalize_transfer_target(transfer_to)
    except LiveKitAdminError as exc:
        log.error("Transfer refused before sending: %s", exc)
        raise
    lk = new_client(settings)
    try:
        await lk.sip.transfer_sip_participant(api.TransferSIPParticipantRequest(
            participant_identity=participant_identity, room_name=room_name, transfer_to=target, play_dialtone=False))
        log.info("Transfer (REFER) to %s requested for %s in room %s", target, participant_identity, room_name)
    except Exception as exc:  # noqa: BLE001
        msg = (f"SIP transfer to {target} failed: {exc}. Check that the participant is a SIP caller (not a console/test "
               f"caller), that the caller's provider allows REFER, and that the target is reachable from the provider.")
        log.error(msg)
        raise LiveKitAdminError(msg) from exc
    finally:
        await lk.aclose()


# ---------------------------------------------------------------------------------------------
# Agent registration check (does a worker with our agent_name accept jobs?)
# ---------------------------------------------------------------------------------------------
async def check_agent_registered(settings: Settings, wait: float = 20.0) -> tuple[bool, str]:
    """Dispatch our named agent into a throw-away room and see whether a running worker picks the job up.

    Needs ``python -m voice_agent.agent dev`` (or ``start``) running against the SAME project. The worker's job
    will find no caller and shut itself down; the room is deleted at the end.
    """
    api = _api()
    name = settings.sip.agent_name
    room = f"smoke-{secrets.token_hex(4)}"
    lk = new_client(settings)
    try:
        await lk.room.create_room(api.CreateRoomRequest(name=room, empty_timeout=60))
        await lk.agent_dispatch.create_dispatch(api.CreateAgentDispatchRequest(agent_name=name, room=room))
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline:
            await asyncio.sleep(1.0)
            dispatches = await lk.agent_dispatch.list_dispatch(room_name=room)
            for d in dispatches:
                jobs = list(getattr(getattr(d, "state", None), "jobs", []) or [])
                if jobs:
                    return True, f"worker for agent_name={name!r} accepted the job"
        return False, (f"no worker accepted agent_name={name!r} within {wait:.0f}s - start `python -m voice_agent.agent dev` "
                       f"against this project, and check LIVEKIT_AGENT_NAME / SIP_AGENT_NAME match what the worker registers")
    except Exception as exc:  # noqa: BLE001
        return False, _explain(exc, settings)
    finally:
        try:
            await lk.room.delete_room(api.DeleteRoomRequest(room=room))
        except Exception:  # noqa: BLE001
            pass
        await lk.aclose()
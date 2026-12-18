"""Extract caller information from a LiveKit SIP participant.

LiveKit SIP sets these attributes on the SIP participant (see the LiveKit "SIP participant" reference):
  sip.phoneNumber       caller's number (From header)
  sip.trunkPhoneNumber  number that was dialed (To header)
  sip.callID            LiveKit call id
  sip.callStatus        active | automation | dialing | hangup | ringing
  sip.trunkID / sip.ruleID
This module has no LiveKit imports so it is trivially testable.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping

ATTR_PHONE = "sip.phoneNumber"
ATTR_DIALED = "sip.trunkPhoneNumber"
ATTR_CALL_ID = "sip.callID"
ATTR_STATUS = "sip.callStatus"
ATTR_TRUNK_ID = "sip.trunkID"
ATTR_RULE_ID = "sip.ruleID"

# Hangup/diagnostic attributes differ across versions; we log whatever starts with "sip." on failure.
_E164 = re.compile(r"^\+?\d{5,15}$")


@dataclass(frozen=True)
class CallerInfo:
    identity: str
    caller_number: str
    dialed_number: str
    sip_call_id: str
    call_status: str
    trunk_id: str
    rule_id: str
    is_sip: bool

    @property
    def has_number(self) -> bool:
        return bool(self.caller_number)


def clean_number(raw: str | None) -> str:
    """Strip 'tel:', 'sip:', spaces, and the '@host' part; keep a leading '+'."""
    if not raw:
        return ""
    value = raw.strip()
    value = re.sub(r"^(tel:|sip:|sips:)", "", value, flags=re.I)
    value = value.split("@", 1)[0].split(";", 1)[0]
    value = re.sub(r"[\s\-()]", "", value)
    return value


def to_e164_et(raw: str | None) -> str:
    """Normalize Ethiopian numbers (0911..., 251911...) to +251...; leave other numbers untouched."""
    n = clean_number(raw)
    if re.fullmatch(r"0[179]\d{8}", n):
        return f"+251{n[1:]}"
    if re.fullmatch(r"251[179]\d{8}", n):
        return f"+{n}"
    return n


def extract_caller(identity: str, attributes: Mapping[str, str] | None, *, is_sip: bool) -> CallerInfo:
    attrs = dict(attributes or {})
    caller = clean_number(attrs.get(ATTR_PHONE))
    if not caller and identity.startswith("sip_"):  # LiveKit default identity: sip_<number>
        caller = clean_number(identity[len("sip_"):])
    return CallerInfo(
        identity=identity,
        caller_number=caller,
        dialed_number=to_e164_et(attrs.get(ATTR_DIALED)),
        sip_call_id=attrs.get(ATTR_CALL_ID, ""),
        call_status=attrs.get(ATTR_STATUS, ""),
        trunk_id=attrs.get(ATTR_TRUNK_ID, ""),
        rule_id=attrs.get(ATTR_RULE_ID, ""),
        is_sip=is_sip,
    )


def is_plausible_number(number: str) -> bool:
    return bool(_E164.match(number))


def sip_diagnostics(attributes: Mapping[str, str] | None) -> dict[str, str]:
    """All sip.* attributes, for logging call errors/hangups."""
    return {k: v for k, v in (attributes or {}).items() if k.startswith("sip.")}


def is_hangup(attributes: Mapping[str, str] | None) -> bool:
    return (attributes or {}).get(ATTR_STATUS, "") == "hangup"

"""Supported call languages and helpers.

Addis AI language codes: am (Amharic), om (Afaan Oromo), ti (Tigrinya), sid (Sidama), en (English).
The existing database only stores ``am-ET`` / ``en-US`` for calls, so ``to_db_language`` maps to those.
"""
from __future__ import annotations

from dataclasses import dataclass

SUPPORTED = ("am", "en", "om", "ti", "sid")


@dataclass(frozen=True)
class Language:
    code: str
    name: str
    native_name: str
    # Languages the Addis chat endpoint documents; others are passed through and may fall back.
    chat_code: str
    stt_code: str


LANGUAGES: dict[str, Language] = {
    "am": Language("am", "Amharic", "አማርኛ", "am", "am"),
    "en": Language("en", "English", "English", "en", "en"),
    "om": Language("om", "Afaan Oromo", "Afaan Oromoo", "om", "om"),
    "ti": Language("ti", "Tigrinya", "ትግርኛ", "ti", "ti"),
    "sid": Language("sid", "Sidama", "Sidaamu Afoo", "sid", "sid"),
}

_BCP47 = {"am-et": "am", "en-us": "en", "en-gb": "en", "om-et": "om", "ti-et": "ti", "ti-er": "ti", "sid-et": "sid"}


def normalize(code: str | None, default: str = "am") -> str:
    """'am-ET' / 'EN_us' / 'sidama' -> canonical short code; unknown -> default."""
    if not code:
        return default
    raw = code.strip().lower().replace("_", "-")
    if raw in LANGUAGES:
        return raw
    if raw in _BCP47:
        return _BCP47[raw]
    primary = raw.split("-")[0]
    if primary in LANGUAGES:
        return primary
    if primary == "sidama":
        return "sid"
    return default


# Keypad (DTMF) language choice at the start of the call: the speech recogniser cannot detect the language itself.
DTMF_LANGUAGES = {"1": "am", "2": "om", "3": "en", "4": "ti", "5": "sid"}


def from_dtmf(digit: str | None) -> str | None:
    """'1'..'5' -> language code; any other key (or None) -> None."""
    return DTMF_LANGUAGES.get((digit or "").strip()[:1])


def to_db_language(code: str) -> str:
    """Existing schema only allows am-ET and en-US; map everything else to Amharic."""
    return "en-US" if normalize(code) == "en" else "am-ET"


def native_name(code: str) -> str:
    return LANGUAGES[normalize(code)].native_name
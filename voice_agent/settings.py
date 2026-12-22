"""Environment-driven configuration for the LiveKit inbound-call system.

Nothing here has a hardcoded credential: every secret comes from the environment
(or the project's ``.env`` file, loaded with python-dotenv exactly like ``config/settings.py``).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping
from urllib.parse import urlparse

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ConfigError(RuntimeError):
    """Raised when required environment variables are missing or malformed."""


def load_dotenv_file(path: Path | None = None) -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:  # python-dotenv is a project dependency, but never hard-fail on it
        return
    load_dotenv(path or PROJECT_ROOT / ".env")


def _csv(value: str | None) -> list[str]:
    return [item.strip() for item in (value or "").split(",") if item.strip()]


def _bool(value: str | None, default: bool = False) -> bool:
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from exc


def _float(env: Mapping[str, str], name: str, default: float) -> float:
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from exc


@dataclass(frozen=True)
class LiveKitSettings:
    url: str
    api_key: str
    api_secret: str

    @property
    def http_url(self) -> str:
        """REST/Twirp base URL (ws -> http, wss -> https)."""
        parsed = urlparse(self.url)
        scheme = {"ws": "http", "wss": "https"}.get(parsed.scheme, parsed.scheme)
        return parsed._replace(scheme=scheme).geturl().rstrip("/")


@dataclass(frozen=True)
class SipSettings:
    trunk_name: str = "addis-care-inbound-trunk"
    inbound_numbers: list[str] = field(default_factory=list)
    allowed_addresses: list[str] = field(default_factory=list)
    allowed_numbers: list[str] = field(default_factory=list)
    auth_username: str = ""
    auth_password: str = ""
    krisp_enabled: bool = False
    dispatch_rule_name: str = "addis-care-inbound-dispatch"
    room_prefix: str = "call-"
    hide_phone_number: bool = False
    agent_name: str = "addis-care-inbound"


@dataclass(frozen=True)
class AddisSettings:
    api_key: str = ""
    base_url: str = "https://api.addisassistant.com"
    stt_backend: str = "turbo"
    stt_mode: str = "live"  # "live" (Scribe WebSocket per utterance, batch fallback) or "batch"
    stt_chunk: str = "320ms"
    llm_temperature: float = 0.3
    llm_max_tokens: int = 220
    # LLM provider: "addis" (Addis AI incl. its own tool calling) or "gemini" (Gemini speaks; weaker Ethiopian languages).
    llm_provider: str = "addis"
    tool_rounds: int = 3
    follow_caller_language: bool = True      # reply in the caller's language (no fixed target language)
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    gemini_thinking_budget: int = 0   # Gemini 2.5 only: 0 = thinking off (fastest); -1 = model decides
    gemini_thinking_level: str = ""   # "" = model default; e.g. "minimal" (Gemini 3) for lowest latency
    # language code -> (addis tts language, voice id)
    tts_voices: Mapping[str, tuple[str, str]] = field(default_factory=dict)


@dataclass(frozen=True)
class BackendSettings:
    base_url: str = "http://localhost:8000/api/v1"
    service_key: str = ""
    timeout_seconds: float = 8.0


@dataclass(frozen=True)
class CallSettings:
    max_call_seconds: int = 900
    silence_prompt_seconds: float = 12.0
    silence_hangup_seconds: float = 10.0
    allow_simulated_callers: bool = False
    fallback_language: str = "am"
    emergency_number: str = "907"


@dataclass(frozen=True)
class Settings:
    livekit: LiveKitSettings
    sip: SipSettings
    addis: AddisSettings
    backend: BackendSettings
    call: CallSettings
    log_level: str = "INFO"


def load_livekit_settings(env: Mapping[str, str] | None = None) -> LiveKitSettings:
    env = os.environ if env is None else env
    url = env.get("LIVEKIT_URL", "").strip()
    key = env.get("LIVEKIT_API_KEY", "").strip()
    secret = env.get("LIVEKIT_API_SECRET", "").strip()
    missing = [n for n, v in (("LIVEKIT_URL", url), ("LIVEKIT_API_KEY", key), ("LIVEKIT_API_SECRET", secret)) if not v]
    if missing:
        raise ConfigError(f"Missing required environment variable(s): {', '.join(missing)}. See .env.example.")
    if urlparse(url).scheme not in {"ws", "wss", "http", "https"} or not urlparse(url).netloc:
        raise ConfigError(f"LIVEKIT_URL must look like ws://host:7880 or wss://host, got {url!r}")
    return LiveKitSettings(url=url.rstrip("/"), api_key=key, api_secret=secret)


_DEFAULT_VOICES = {
    "am": ("am", "am-hamen"),
    "om": ("om", "om-bikila"),
    "ti": ("ti", "ti-berhane"),
    "sid": ("sid", "sid-tigist"),
}


def _tts_voices(env: Mapping[str, str]) -> dict[str, tuple[str, str]]:
    voices = dict(_DEFAULT_VOICES)
    for code in ("am", "om", "ti", "sid"):
        override = env.get(f"ADDIS_TTS_VOICE_{code.upper()}", "").strip()
        if override:
            voices[code] = (code, override)
    # Addis Voices has no English voice in its published catalog. English replies are therefore
    # spoken with a configurable voice; by default the Amharic voice is used. Set both variables to
    # an English-capable voice from GET /api/v1/voice/voices if your account has one.
    en_lang = env.get("ADDIS_TTS_LANGUAGE_EN", "").strip() or "am"
    en_voice = env.get("ADDIS_TTS_VOICE_EN", "").strip() or voices["am"][1]
    voices["en"] = (en_lang, en_voice)
    return voices


def load_settings(env: Mapping[str, str] | None = None, *, require_livekit: bool = True) -> Settings:
    if env is None:
        load_dotenv_file()
        env = os.environ

    lk = load_livekit_settings(env) if require_livekit else LiveKitSettings(
        env.get("LIVEKIT_URL", ""), env.get("LIVEKIT_API_KEY", ""), env.get("LIVEKIT_API_SECRET", ""))

    sip = SipSettings(
        trunk_name=env.get("SIP_TRUNK_NAME", "").strip() or SipSettings.trunk_name,
        inbound_numbers=_csv(env.get("SIP_INBOUND_NUMBERS")),
        allowed_addresses=_csv(env.get("SIP_ALLOWED_ADDRESSES")),
        allowed_numbers=_csv(env.get("SIP_ALLOWED_NUMBERS")),
        auth_username=env.get("SIP_AUTH_USERNAME", "").strip(),
        auth_password=env.get("SIP_AUTH_PASSWORD", ""),
        krisp_enabled=_bool(env.get("SIP_KRISP_ENABLED")),
        dispatch_rule_name=env.get("SIP_DISPATCH_RULE_NAME", "").strip() or SipSettings.dispatch_rule_name,
        room_prefix=env.get("SIP_ROOM_PREFIX", "").strip() or SipSettings.room_prefix,
        hide_phone_number=_bool(env.get("SIP_HIDE_PHONE_NUMBER")),
        agent_name=env.get("LIVEKIT_AGENT_NAME", "").strip() or SipSettings.agent_name,
    )
    if bool(sip.auth_username) != bool(sip.auth_password):
        raise ConfigError("SIP_AUTH_USERNAME and SIP_AUTH_PASSWORD must be set together.")

    addis = AddisSettings(
        api_key=env.get("ADDIS_API_KEY", "").strip(),
        base_url=(env.get("ADDIS_BASE_URL", "").strip() or AddisSettings.base_url).rstrip("/"),
        stt_backend=env.get("ADDIS_STT_BACKEND", "").strip() or "turbo",
        stt_mode=(env.get("ADDIS_STT_MODE", "").strip() or "live").lower(),
        stt_chunk=env.get("ADDIS_STT_CHUNK", "").strip() or "320ms",
        llm_temperature=_float(env, "ADDIS_LLM_TEMPERATURE", 0.3),
        llm_max_tokens=_int(env, "ADDIS_LLM_MAX_TOKENS", 220),
        llm_provider=(env.get("LLM_PROVIDER", "").strip() or "addis").lower(),
        tool_rounds=max(1, _int(env, "ADDIS_MAX_TOOL_ROUNDS", 3)),
        follow_caller_language=_bool(env.get("FOLLOW_CALLER_LANGUAGE"), True),
        gemini_api_key=(env.get("GOOGLE_API_KEY", "") or env.get("GEMINI_API_KEY", "")).strip(),
        gemini_model=env.get("GEMINI_MODEL", "").strip() or "gemini-2.5-flash",
        gemini_thinking_budget=_int(env, "GEMINI_THINKING_BUDGET", 0),
        gemini_thinking_level=env.get("GEMINI_THINKING_LEVEL", "").strip(),
        tts_voices=_tts_voices(env),
    )
    if addis.llm_provider not in {"gemini", "addis"}:
        raise ConfigError("LLM_PROVIDER must be 'addis' or 'gemini'.")
    if addis.stt_mode not in {"live", "batch"}:
        raise ConfigError("ADDIS_STT_MODE must be 'live' or 'batch'.")

    backend = BackendSettings(
        base_url=(env.get("BACKEND_BASE_URL", "").strip() or BackendSettings.base_url).rstrip("/"),
        service_key=env.get("INTERNAL_SERVICE_KEY", "").strip(),
        timeout_seconds=_float(env, "BACKEND_TIMEOUT_SECONDS", 8.0),
    )
    call = CallSettings(
        max_call_seconds=_int(env, "MAX_CALL_SECONDS", 900),
        silence_prompt_seconds=_float(env, "SILENCE_PROMPT_SECONDS", 12.0),
        silence_hangup_seconds=_float(env, "SILENCE_HANGUP_SECONDS", 10.0),
        allow_simulated_callers=_bool(env.get("ALLOW_SIMULATED_CALLERS")),
        fallback_language=env.get("DEFAULT_LANGUAGE", "").strip() or "am",
        emergency_number=env.get("EMERGENCY_NUMBER", "").strip() or "907",
    )
    return Settings(livekit=lk, sip=sip, addis=addis, backend=backend, call=call,
                    log_level=(env.get("LOG_LEVEL", "").strip() or "INFO").upper())


def require_addis_key(settings: Settings) -> str:
    if not settings.addis.api_key:
        raise ConfigError("ADDIS_API_KEY is required for STT/LLM/TTS. Create one at addisassistant.com/apikeys.")
    return settings.addis.api_key
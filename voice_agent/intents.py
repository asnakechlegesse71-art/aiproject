"""Deterministic call-control intents, handled before the LLM.

The Addis chat endpoint does not support tool calling while streaming, so language switching,
goodbye, human-handoff and emergency detection are done here with plain keyword matching.
Pure functions, no LiveKit imports.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from enum import Enum


class Intent(str, Enum):
    NONE = "none"
    SWITCH_LANGUAGE = "switch_language"
    GOODBYE = "goodbye"
    HUMAN = "human"
    EMERGENCY = "emergency"


@dataclass(frozen=True)
class IntentResult:
    intent: Intent
    language: str | None = None
    keyword: str | None = None


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    return re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE).strip()


_LANGUAGE_WORDS = {
    "en": ["english", "እንግሊዝኛ", "እንግሊዘኛ", "inglizii", "ingiliffa", "እንግሊዝኛ"],
    "am": ["amharic", "አማርኛ", "amaarsiffa", "amarigna"],
    "om": ["afaan oromo", "afan oromo", "oromiffa", "oromo", "afaan oromoo", "ኦሮምኛ"],
    "ti": ["tigrinya", "tigrigna", "ትግርኛ", "tigrinyaa"],
    "sid": ["sidama", "sidaamu", "sidaamu afoo", "ሲዳምኛ", "ሲዳምኛ"],
}
_SWITCH_HINTS = ["please", "speak", "switch", "change", "language", "in ", "ተናገር", "ቀይር", "በ", "ቋንቋ",
                 "afaan", "ammayyuu", "hin", "kutaa", "ኣብ", "ብ"]

_GOODBYE = ["goodbye", "good bye", "bye", "thank you bye", "that is all", "that s all", "no more questions",
            "ደህና ሁን", "ደህና ይሁኑ", "ቻው", "አመሰግናለሁ ጨርሻለሁ", "ጨርሻለሁ", "nagaan", "nagaatti", "ኣመሰግናለሁ ሰላም", "ቻው"]

_HUMAN = ["human", "real person", "operator", "receptionist", "speak to someone", "talk to a person",
          "ሰው ማናገር", "ኦፕሬተር", "ሰው ጋር", "ሰው አናግረኝ", "nama dubbisuu", "namicha", "ሰብ ኣዘራርበኒ"]

_EMERGENCY = ["emergency", "ambulance", "heart attack", "not breathing", "can t breathe", "cannot breathe",
              "unconscious", "bleeding", "stroke", "overdose", "chest pain", "seizure",
              "አደጋ", "አምቡላንስ", "ድንገተኛ", "አይተነፍስም", "ደም እየፈሰሰ", "ራሱን ስቷል", "የልብ ድካም",
              "balaa", "ariifachiisaa", "ambulaansii", "ህጹጽ", "ኣምቡላንስ"]


def _contains(text: str, words: list[str]) -> str | None:
    for w in words:
        nw = _norm(w)
        if nw and (f" {nw} " in f" {text} " or (not nw.isascii() and nw in text)):
            return w
    return None


def detect_intent(transcript: str, *, current_language: str, extra_emergency: list[str] | None = None) -> IntentResult:
    """Priority: emergency > human > language switch > goodbye."""
    text = _norm(transcript or "")
    if not text:
        return IntentResult(Intent.NONE)

    emergency_words = list(_EMERGENCY) + [w for w in (extra_emergency or []) if w]
    hit = _contains(text, emergency_words)
    if hit:
        return IntentResult(Intent.EMERGENCY, keyword=hit)

    hit = _contains(text, _HUMAN)
    if hit:
        return IntentResult(Intent.HUMAN, keyword=hit)

    # Language switch: must name another language AND be a short request (avoid "I speak English at work").
    words = text.split()
    if len(words) <= 8:
        for code, names in _LANGUAGE_WORDS.items():
            hit = _contains(text, names)
            if hit and code != current_language:
                return IntentResult(Intent.SWITCH_LANGUAGE, language=code, keyword=hit)

    hit = _contains(text, _GOODBYE)
    if hit and len(words) <= 8:
        return IntentResult(Intent.GOODBYE, keyword=hit)

    return IntentResult(Intent.NONE)


# Spoken confirmations / prompts. Only short fixed phrases live here; everything else is LLM-generated.
# NOTE: am/en are reliable. The om/ti strings are best-effort drafts that MUST be reviewed by a native speaker
# before production use. There are intentionally NO Sidama strings: a reviewed translation has to be added
# (key "sid") - until then Sidama callers hear these fixed phrases in Amharic via phrase()'s fallback.
SWITCH_CONFIRM = {
    "am": "እሺ፣ በአማርኛ እቀጥላለሁ። እንዴት ልርዳዎት?",
    "en": "Sure, I'll continue in English. How can I help you?",
    "om": "Tole, Afaan Oromootiin itti fufaa. Akkamitti isin gargaaruu danda'a?",
    "ti": "ሕራይ፣ ብትግርኛ ክቕጽል እየ። ከመይ ክሕግዘኩም?",
}
GOODBYE = {
    "am": "ስለደወሉ እናመሰግናለን። ደህና ይሁኑ!",
    "en": "Thank you for calling. Goodbye!",
    "om": "Waamicha keessaniif galatoomaa. Nagaan!",
    "ti": "ስለ ዝደወልኩም የቐንየልና። ደሓን ኩኑ!",
}
STILL_THERE = {
    "am": "ሰላም፣ አሁንም አሉ?",
    "en": "Hello, are you still there?",
    "om": "Haalo, ammallee as jirtuu?",
    "ti": "ሃለው፣ ሕጂውን ኣለኹም ዶ?",
}
TRANSFERRING = {
    "am": "አሁን ወደ ሰራተኛ አስተላልፍዎታለሁ፣ እባክዎ ይጠብቁ።",
    "en": "I'm transferring you to a staff member now. Please hold.",
    "om": "Amma hojjettootatti isin ceesisa, maaloo eegaa.",
    "ti": "ሕጂ ናብ ሰራሕተኛ የሰጋግረኩም ኣለኹ፣ በጃኹም ተጸበዩ።",
}
CALLBACK = {
    "am": "ሰራተኛ በአሁኑ ሰዓት አልተገኘም። ጥሪዎን ተመዝግቧል፣ በቅርቡ መልሰን እንደውልልዎታለን።",
    "en": "A staff member isn't available right now. I've logged a callback request and we'll call you back soon.",
    "om": "Hojjetaan amma hin argamu. Gaaffiin keessan galmeeffameera, dhiyeenyatti isin waamna.",
    "ti": "ሰራሕተኛ ሕጂ የለን። ጥሪኹም ተመዝጊቡ ኣሎ፣ ብቕልጡፍ ክንድውለልኩም ኢና።",
}
EMERGENCY_NOTE = {
    "am": "ይህ ድንገተኛ ሁኔታ ከሆነ እባክዎ ወዲያውኑ ወደ {number} ይደውሉ ወይም ወደ ቅርብ ድንገተኛ ክፍል ይሂዱ።",
    "en": "If this is an emergency, please call {number} immediately or go to the nearest emergency room.",
    "om": "Yoo kun haala ariifachiisaa ta'e, battaluma {number} waamaa ykn kutaa ariifachiisaa dhiyoo deemaa.",
    "ti": "እዚ ህጹጽ ኩነታት እንተኾይኑ ብሕጂ ናብ {number} ደውሉ ወይ ናብ ቀረባ ህጹጽ ክፍሊ ኪዱ።",
}


def phrase(table: dict[str, str], language: str) -> str:
    """Fixed phrase for ``language``; Sidama (no reviewed text yet) falls back to Amharic, others to English."""
    if language in table:
        return table[language]
    if language == "sid":
        return table["am"]
    return table["en"]


def emergency_note(language: str, number: str = "907") -> str:
    return phrase(EMERGENCY_NOTE, language).format(number=number)

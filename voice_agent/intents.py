"""Short fixed phrases spoken by the system itself (goodbye, transfer, silence prompt, ...).

Call control (language switch, goodbye, staff hand-off, emergency) is decided by the LLM through function tools in
``receptionist.py``; there is no keyword matching and no keypad (DTMF) handling any more.
NOTE: am/en are reliable. The om/ti strings are best-effort drafts that MUST be reviewed by a native speaker
before production use. There are intentionally NO Sidama strings (falls back to Amharic via phrase()).
"""
from __future__ import annotations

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
NO_STAFF = {
    "am": "ይቅርታ፣ አሁን ከሰራተኛ ጋር ማገናኘት አልቻልኩም። በሌላ ነገር ልርዳዎት?",
    "en": "Sorry, I can't connect you to a staff member right now. Is there anything else I can help with?",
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
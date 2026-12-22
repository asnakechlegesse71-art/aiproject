"""Guess which language a reply is written in (pure, no LiveKit), so the voice and speech recognition can follow
the caller's language without a fixed setting.

Ethiopic script is Amharic or Tigrinya; Latin script is Afaan Oromo or English (Sidama is not guessed: it keeps the
current language). The guess is conservative: when it is not clear it returns the current language unchanged.
"""
from __future__ import annotations

import re

_ETHIOPIC = re.compile(r"[\u1200-\u137F]")
_LATIN = re.compile(r"[A-Za-z]")
_WORD = re.compile(r"[A-Za-z']+")
_ETH_WORD = re.compile(r"[\u1200-\u137F]+")

# Common function words. Oromo words that are not English words; English words that are not Oromo words.
_OM = {"fi", "akka", "kee", "koo", "ani", "ati", "isin", "nagaa", "galatoomaa", "eessa", "maqaa", "yeroo", "guyyaa",
       "hospitaala", "mee", "maal", "yoo", "jedhu", "dha", "miti", "ta'e", "barbaaddu", "barbaadda", "gargaaruu",
       "irratti", "keessa", "booda", "dhaaf", "fakkaata", "akkam", "bulte", "ittiin", "waan", "kan", "hin", "jira"}
_EN = {"the", "and", "you", "your", "is", "are", "to", "of", "for", "please", "can", "with", "what", "which", "would",
       "like", "appointment", "hello", "thank", "hospital", "name", "date", "how", "help"}
# Tigrinya-only words/forms (Amharic uses different ones).
_TI = {"ኣብ", "እዩ", "እየ", "ኢኻ", "ኢኺ", "እንታይ", "ከመይ", "ዝኾነ", "ክትረኽቡ", "ኣሎ", "ኣለዎ", "ንዓኻ", "ብዛዕባ", "ክሳብ",
       "ኣነ", "ሕጂ", "ደሓን", "የቐንየለይ", "በጃኹም", "በጃኻ", "በጃኺ", "ክንሕግዘካ", "ክሕግዘኩም", "ሰላም", "ኮይኑ"}
_AM = {"ነው", "ናቸው", "አለ", "እንዴት", "ምን", "እባክዎ", "እባክዎን", "ይቅርታ", "እሺ", "ነኝ", "ልርዳዎት", "ይፈልጋሉ", "ያስፈልግዎታል",
       "አሁን", "ለማ", "ውስጥ", "ጋር", "ወደ", "እንኳን", "ደህና", "መጡ", "ይንገሩኝ", "ስም", "ክፍል", "ቀን", "ማን"}


def detect(text: str, current: str = "am") -> str:
    """Return 'am' | 'ti' | 'om' | 'en', or ``current`` when the text is too short or unclear."""
    if not text or len(text.strip()) < 4:
        return current
    eth = len(_ETHIOPIC.findall(text))
    lat = len(_LATIN.findall(text))
    if eth == 0 and lat == 0:
        return current
    if eth >= lat:                                   # Ethiopic script: Amharic or Tigrinya
        words = set(_ETH_WORD.findall(text))
        ti, am = len(words & _TI), len(words & _AM)
        # 'ኣ' (the Tigrinya spelling of the vowel Amharic writes 'አ') is a strong, cheap signal
        if text.count("ኣ") >= 2:
            ti += 1
        if ti > am:
            return "ti"
        if am > ti:
            return "am"
        return current if current in ("am", "ti") else "am"
    words = [w.lower() for w in _WORD.findall(text)]
    om, en = sum(w in _OM for w in words), sum(w in _EN for w in words)
    if om >= 2 and om > en:
        return "om"
    if en >= 2 and en > om:
        return "en"
    return current if current in ("om", "en", "sid") else ("om" if om > en else "en")
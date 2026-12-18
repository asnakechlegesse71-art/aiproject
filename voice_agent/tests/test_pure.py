"""Component tests for the modules that need no LiveKit SDK."""
import asyncio
import json
import unittest

from voice_agent import intents, languages, session_config, settings as S, sip_info
from voice_agent.addis import _framing, _messages, _scribe, _text

GOOD = {"LIVEKIT_URL": "ws://localhost:7880", "LIVEKIT_API_KEY": "k", "LIVEKIT_API_SECRET": "s"}


class SettingsTests(unittest.TestCase):
    def test_missing_required(self):
        with self.assertRaises(S.ConfigError) as cm:
            S.load_settings({}, )
        self.assertIn("LIVEKIT_API_KEY", str(cm.exception))

    def test_bad_url(self):
        with self.assertRaises(S.ConfigError):
            S.load_settings({**GOOD, "LIVEKIT_URL": "localhost:7880"})

    def test_http_url_conversion(self):
        self.assertEqual(S.load_settings(GOOD).livekit.http_url, "http://localhost:7880")
        self.assertEqual(S.load_settings({**GOOD, "LIVEKIT_URL": "wss://x.example"}).livekit.http_url, "https://x.example")

    def test_auth_must_be_paired(self):
        with self.assertRaises(S.ConfigError):
            S.load_settings({**GOOD, "SIP_AUTH_USERNAME": "u"})

    def test_defaults_and_csv(self):
        s = S.load_settings({**GOOD, "SIP_INBOUND_NUMBERS": "+251111, +251222", "ADDIS_TTS_VOICE_OM": "x"})
        self.assertEqual(s.sip.inbound_numbers, ["+251111", "+251222"])
        self.assertEqual(s.addis.tts_voices["om"], ("om", "x"))
        self.assertEqual(s.addis.tts_voices["en"][1], s.addis.tts_voices["am"][1])
        self.assertFalse(s.call.allow_simulated_callers)

    def test_addis_key_required(self):
        with self.assertRaises(S.ConfigError):
            S.require_addis_key(S.load_settings(GOOD))


class SipInfoTests(unittest.TestCase):
    def test_attributes(self):
        c = sip_info.extract_caller("sip_+251911223344", {
            "sip.phoneNumber": "+251911223344", "sip.trunkPhoneNumber": "0111234567",
            "sip.callID": "SCL_1", "sip.callStatus": "active"}, is_sip=True)
        self.assertEqual((c.caller_number, c.call_status, c.sip_call_id), ("+251911223344", "active", "SCL_1"))
        self.assertTrue(c.is_sip)

    def test_identity_fallback_and_cleaning(self):
        c = sip_info.extract_caller("sip_+251911223344", {}, is_sip=True)
        self.assertEqual(c.caller_number, "+251911223344")
        self.assertEqual(sip_info.clean_number("sip:+251 91-122@host;x=1"), "+25191122")
        self.assertEqual(sip_info.to_e164_et("0911223344"), "+251911223344")

    def test_hangup(self):
        self.assertTrue(sip_info.is_hangup({"sip.callStatus": "hangup"}))
        self.assertFalse(sip_info.is_hangup({"sip.callStatus": "active"}))
        self.assertEqual(sip_info.sip_diagnostics({"a": "1", "sip.x": "2"}), {"sip.x": "2"})


class LanguageTests(unittest.TestCase):
    def test_normalize(self):
        for raw, want in [("am-ET", "am"), ("EN_us", "en"), ("sidama", "sid"), ("om", "om"), ("ti-ER", "ti"), (None, "am"), ("xx", "am")]:
            self.assertEqual(languages.normalize(raw), want)

    def test_dtmf_and_db_mapping(self):
        self.assertEqual([languages.from_dtmf(d) for d in "12345"], ["am", "en", "om", "ti", "sid"])
        self.assertIsNone(languages.from_dtmf("9"))
        self.assertEqual(languages.to_db_language("en"), "en-US")
        self.assertEqual(languages.to_db_language("om"), "am-ET")


class IntentTests(unittest.TestCase):
    def d(self, text, lang="am", **kw):
        return intents.detect_intent(text, current_language=lang, **kw)

    def test_switch(self):
        r = self.d("English please")
        self.assertEqual((r.intent, r.language), (intents.Intent.SWITCH_LANGUAGE, "en"))
        self.assertEqual(self.d("አማርኛ", "en").language, "am")
        self.assertEqual(self.d("ትግርኛ ተናገር").language, "ti")
        self.assertEqual(self.d("Afaan Oromo").language, "om")
        self.assertEqual(self.d("sidama please").language, "sid")

    def test_no_false_switch(self):
        self.assertEqual(self.d("English please", "en").intent, intents.Intent.NONE)  # already English
        long = "I work with many english speaking doctors and I need an appointment next week please"
        self.assertEqual(self.d(long).intent, intents.Intent.NONE)

    def test_priority_and_others(self):
        self.assertEqual(self.d("my father has chest pain, I need a human").intent, intents.Intent.EMERGENCY)
        self.assertEqual(self.d("አምቡላንስ ይላኩ").intent, intents.Intent.EMERGENCY)
        self.assertEqual(self.d("I want to talk to a real person").intent, intents.Intent.HUMAN)
        self.assertEqual(self.d("ok goodbye").intent, intents.Intent.GOODBYE)
        self.assertEqual(self.d("what are the visiting hours").intent, intents.Intent.NONE)
        self.assertEqual(self.d("", "am").intent, intents.Intent.NONE)
        self.assertEqual(self.d("my kid swallowed a bead", extra_emergency=["swallowed"]).intent, intents.Intent.EMERGENCY)

    def test_phrases_fall_back(self):
        self.assertEqual(intents.phrase(intents.GOODBYE, "sid"), intents.GOODBYE["am"])
        self.assertIn("907", intents.emergency_note("en"))
        self.assertIn("112", intents.emergency_note("en", "112"))


class TextTests(unittest.TestCase):
    def test_sentences_geez_and_latin(self):
        b = _text.SentenceBuffer()
        out = b.push("ሰላም ነው። እንዴት ልርዳዎት? ") + b.push("Our hours are 8.5 to 5. Thanks") + b.flush()
        self.assertEqual(out, ["ሰላም ነው።", "እንዴት ልርዳዎት?", "Our hours are 8.5 to 5.", "Thanks"])

    def test_streamed_token_by_token_equals_whole(self):
        text = "ሰላም ነው። እንዴት ልርዳዎት? Version 3.5 is out. Bye"
        b = _text.SentenceBuffer()
        out = []
        for ch in text:
            out += b.push(ch)
        out += b.flush()
        self.assertEqual(" ".join(out), text)

    def test_clean_for_speech(self):
        self.assertEqual(_text.clean_for_speech("**Hello** [link](http://x) `code`"), "Hello link code")


class FramingTests(unittest.TestCase):
    def test_roundtrip_any_split(self):
        body = _framing.encode_frames([b"\xff\xfbAAA", b"\xff\xfbBBBB"], {"ok": True})
        for step in (1, 3, 7, len(body)):
            d, got = _framing.FrameDecoder(), []
            for i in range(0, len(body), step):
                got += list(d.feed(body[i:i + step]))
            self.assertEqual(got, [b"\xff\xfbAAA", b"\xff\xfbBBBB"])
            self.assertTrue(d.finished)
            self.assertEqual(d.completion_record(), {"ok": True})

    def test_base64_json_frame(self):
        import base64
        payload = json.dumps({"audio": base64.b64encode(b"\xff\xfbZ").decode()}).encode()
        self.assertEqual(list(_framing.FrameDecoder().feed(_framing.encode_frames([payload]))), [b"\xff\xfbZ"])


class MessageTests(unittest.TestCase):
    class Item:
        def __init__(self, role, text, type="message"):
            self.role, self.text_content, self.type = role, text, type

    def test_conversion(self):
        items = [self.Item("system", "RULES"), self.Item("assistant", "Hello!"), self.Item("user", "hi"),
                 self.Item("user", "there"), self.Item("assistant", "yes"), self.Item("x", "tool", "function_call"),
                 self.Item("user", "bye")]
        system, msgs = _messages.chat_items_to_addis(items)
        self.assertIn("RULES", system)
        self.assertIn("Already said to the caller: Hello!", system)
        self.assertEqual(msgs, [{"role": "user", "content": "hi there"}, {"role": "assistant", "content": "yes"},
                                {"role": "user", "content": "bye"}])

    def test_extract_delta(self):
        self.assertEqual(_messages.extract_delta({"choices": [{"delta": {"content": "ab"}}]}), "ab")
        self.assertEqual(_messages.extract_delta({"choices": [{"delta": {}}]}), "")
        self.assertEqual(_messages.extract_delta(object()), "")


class FakeWs:
    def __init__(self, script):
        self.sent, self.q, self.script, self.closed = [], asyncio.Queue(), script, False

    async def send_str(self, d):
        self.sent.append(("t", json.loads(d)))
        t = json.loads(d)["type"]
        for ev in self.script.get(t, []):
            self.q.put_nowait(ev)

    async def send_bytes(self, d):
        self.sent.append(("b", len(d)))

    async def receive_json(self):
        return await self.q.get()

    async def close(self):
        self.closed = True
        self.q.put_nowait(None)


class ScribeTests(unittest.IsolatedAsyncioTestCase):
    def test_session_helpers(self):
        self.assertNotIn("language", _scribe.session_body(backend="turbo", chunk="320ms", request_id="r", language="am"))
        self.assertEqual(_scribe.session_body(backend="turbo", chunk="320ms", request_id="r", language="om")["language"], "om")
        self.assertEqual(_scribe.extract_ticket({"data": {"websocket_url": "wss://x", "token": "t"}}), ("wss://x", "t"))
        with self.assertRaises(_scribe.ScribeError):
            _scribe.extract_ticket({"data": {}})

    async def test_live_utterance(self):
        ws = FakeWs({"session.authenticate": [{"type": "session.created"}],
                     "audio.finish": [{"type": "transcript.partial", "text": "ሰላ"},
                                      {"type": "transcript.completed", "data": {"text": " ሰላም "}}]})
        partials = []
        lu = _scribe.LiveUtterance(ws, on_partial=partials.append)
        await lu.open("tkt")
        await lu.push(b"\0" * 7000)                      # 2 full 3200B frames + 600B pending
        self.assertEqual([x for x in ws.sent if x[0] == "b"], [("b", 3200), ("b", 3200)])
        self.assertEqual(await lu.finish(), "ሰላም")
        self.assertEqual(ws.sent[0], ("t", {"type": "session.authenticate", "token": "tkt"}))
        self.assertIn(("b", 600), ws.sent)               # remainder flushed before audio.finish
        self.assertEqual(partials, ["ሰላ"])
        self.assertTrue(ws.closed)

    async def test_error_event_raises(self):
        ws = FakeWs({"session.authenticate": [{"type": "error", "code": "BUSY"}]})
        with self.assertRaises(_scribe.ScribeError):
            await _scribe.LiveUtterance(ws).open("t")


class SessionConfigTests(unittest.TestCase):
    def test_new_and_legacy_shapes(self):
        new = session_config.session_kwargs({"stt", "turn_handling", "user_away_timeout"}, user_away_timeout=12)
        self.assertEqual(new["turn_handling"]["turn_detection"], "vad")
        self.assertTrue(new["turn_handling"]["interruption"]["enabled"])
        self.assertEqual(new["user_away_timeout"], 12)
        old = session_config.session_kwargs({"turn_detection", "allow_interruptions", "min_endpointing_delay"}, user_away_timeout=12)
        self.assertEqual(old, {"turn_detection": "vad", "allow_interruptions": True, "min_endpointing_delay": 0.5})

    def test_start_kwargs(self):
        class RIO:
            RoomOptions = staticmethod(lambda **k: ("new", k))
            RoomInputOptions = staticmethod(lambda **k: ("old", k))
        n = session_config.start_kwargs(has_room_options=True, participant_identity="p", agent=1, room=2, room_io=RIO)
        self.assertEqual(n["room_options"][1]["delete_room_on_close"], True)
        o = session_config.start_kwargs(has_room_options=False, participant_identity="p", agent=1, room=2, room_io=RIO)
        self.assertEqual(o["room_input_options"][0], "old")


if __name__ == "__main__":
    unittest.main()

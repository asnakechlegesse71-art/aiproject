"""Backend client, call controller (full inbound workflow) and LiveKit admin request-building tests."""
import asyncio
import json
import sys
import threading
import types
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from voice_agent import call_controller as cc, livekit_admin as admin, settings as S
from voice_agent.backend_client import BackendClient, BackendError
from voice_agent.sip_info import extract_caller

ENV = {"LIVEKIT_URL": "ws://localhost:7880", "LIVEKIT_API_KEY": "k", "LIVEKIT_API_SECRET": "s",
       "INTERNAL_SERVICE_KEY": "svc", "SIP_INBOUND_NUMBERS": "+251111234567", "SIP_ALLOWED_ADDRESSES": "10.0.0.0/24",
       "MAX_CALL_SECONDS": "30", "SILENCE_HANGUP_SECONDS": "0.05"}


class FakeBackendServer:
    """Mimics the Django envelope {"data": ...} / {"error": {...}} and records requests."""
    def __init__(self, refuse=False, escalation="TRANSFER"):
        outer = self
        self.requests, self.refuse, self.escalation = [], refuse, escalation

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def _go(self):
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0) or 0)
                payload = json.loads(body) if body else None
                outer.requests.append((self.command, self.path, self.headers.get("X-Service-Key"), payload))
                if self.headers.get("X-Service-Key") != "svc":
                    return self._send(401, {"error": {"code": "UNAUTHORIZED", "message": "bad key"}})
                p = self.path
                if p.endswith("/internal/sip/inbound"):
                    if outer.refuse:
                        return self._send(200, {"data": {"action": "PLAY_MESSAGE", "message": "Not available"}})
                    return self._send(200, {"data": {"action": "START_AGENT", "organization_id": "org1",
                        "phone_number_id": "pn1", "dialed_number": "+251111234567", "is_test": False,
                        "agent_config": {"primary_language": "am-ET", "greeting_message": "ሰላም ከሆስፒታል",
                                         "config_version": 3, "persona_name": "Hanna", "emergency_keywords": ["swallowed"]}}})
                if p.endswith("/calls") and self.command == "POST":
                    return self._send(201, {"data": {"id": "call1"}})
                if p.endswith("/escalate"):
                    d = {"action": "TRANSFER", "escalation_number": "+251900000000"} if outer.escalation == "TRANSFER" \
                        else {"action": "CALLBACK_CREATED"}
                    return self._send(200, {"data": d})
                if "/calls/" in p and self.command == "PATCH":
                    return self._send(200, {"data": {"id": "call1"}})
                if p.endswith("/callback-requests"):
                    return self._send(201, {"data": {"id": "cb1"}})
                self._send(404, {"error": {"code": "NOT_FOUND", "message": "nope"}})
            do_GET = do_POST = do_PATCH = _go
            def _send(self, status, obj):
                data = json.dumps(obj).encode()
                self.send_response(status); self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

        self.httpd = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/api/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


def settings_for(url, **extra):
    return S.load_settings({**ENV, "BACKEND_BASE_URL": url, **extra})


class BackendClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_calls_and_errors(self):
        srv = FakeBackendServer(); self.addCleanup(srv.close)
        c = BackendClient(settings_for(srv.url).backend)
        res = await c.resolve_inbound(dialed_number="+251111234567", caller_number="+251911")
        self.assertEqual(res["action"], "START_AGENT")
        self.assertEqual(srv.requests[0][:3], ("POST", "/api/v1/internal/sip/inbound", "svc"))
        rec = await c.create_call("org1", dialed_number="d", caller_number="c", config_version=0, language="am-ET",
                                  phone_number_id=None, sip_call_id=None, livekit_room="r", is_test=False)
        self.assertEqual(rec["id"], "call1")
        self.assertEqual(srv.requests[-1][3]["config_version"], 1)        # clamped to >= 1
        bad = BackendClient(S.BackendSettings(base_url=srv.url, service_key="wrong"))
        with self.assertRaises(BackendError) as cm:
            await bad.resolve_inbound(dialed_number="d", caller_number="c")
        self.assertEqual((cm.exception.status, cm.exception.code), (401, "UNAUTHORIZED"))
        down = BackendClient(S.BackendSettings(base_url="http://127.0.0.1:9/x", service_key="svc", timeout_seconds=1))
        with self.assertRaises(BackendError):
            await down.resolve_inbound(dialed_number="d", caller_number="c")
        with self.assertRaises(BackendError):
            await BackendClient(S.BackendSettings(service_key="")).resolve_inbound(dialed_number="d", caller_number="c")


class Harness:
    def __init__(self, srv_url, **extra):
        self.s = settings_for(srv_url, **extra)
        self.said, self.langs, self.ended, self.transferred = [], [], [], []
        self.fail_transfer = False
        caller = extract_caller("sip_+251911223344", {"sip.phoneNumber": "+251911223344",
                                "sip.trunkPhoneNumber": "+251111234567", "sip.callID": "SCL_9"}, is_sip=True)
        self.c = cc.CallController(settings=self.s, backend=BackendClient(self.s.backend), caller=caller,
                                   room_name="call-251911223344_ab12", say=self.say, apply_language=self.apply,
                                   end_room=self.end, transfer=self.transfer)

    async def say(self, t): self.said.append(t)
    def apply(self, code): self.langs.append(code)
    async def end(self): self.ended.append(True)
    async def transfer(self, n):
        if self.fail_transfer: raise RuntimeError("REFER rejected")
        self.transferred.append(n)


class InboundWorkflowTests(unittest.IsolatedAsyncioTestCase):
    def srv(self, **kw):
        s = FakeBackendServer(**kw); self.addCleanup(s.close); return s

    async def test_happy_path_caller_hangs_up(self):
        srv = self.srv(); h = Harness(srv.url)
        d = await h.c.initialize()                                   # steps 5-8: resolve + call record
        self.assertEqual((d.action, d.language, d.greeting), ("START_AGENT", "am", "ሰላም ከሆስፒታል"))
        self.assertEqual((h.c.org_id, h.c.call_id), ("org1", "call1"))
        create = next(r for r in srv.requests if r[0] == "POST" and r[1].endswith("/calls"))[3]
        self.assertEqual((create["livekit_room"], create["sip_call_id"], create["config_version"], create["language"]),
                         ("call-251911223344_ab12", "SCL_9", 3, "am-ET"))
        self.assertFalse(await h.c.handle_user_text("when are visiting hours"))   # step 11-12: LLM answers
        self.assertFalse(await h.c.handle_user_text("thanks"))
        await h.c.finish("caller-hangup")                              # step 13
        await h.c.finish("ended")                                      # idempotent
        patches = [r for r in srv.requests if r[0] == "PATCH"]
        self.assertEqual(len(patches), 1)
        self.assertEqual((patches[0][3]["resolution_status"], patches[0][3]["turn_count"]), ("RESOLVED", 2))

    async def test_language_switch_dtmf_and_voice(self):
        srv = self.srv(); h = Harness(srv.url); await h.c.initialize()
        await h.c.on_dtmf("2")
        self.assertEqual((h.c.language, h.langs, h.said[-1]), ("en", ["en"], intents_phrase("en")))
        self.assertTrue(await h.c.handle_user_text("Afaan Oromo"))
        self.assertEqual(h.c.language, "om")
        await h.c.on_dtmf("5")
        self.assertEqual(h.c.language, "sid")
        await h.c.on_dtmf("0")                                         # invalid digit ignored
        self.assertEqual(h.c.language, "sid")
        patch_langs = [r[3]["language"] for r in srv.requests if r[0] == "PATCH"]
        self.assertEqual(patch_langs, ["en-US", "am-ET", "am-ET"])     # DB only knows am-ET / en-US

    async def test_emergency_transfers(self):
        srv = self.srv(); h = Harness(srv.url); await h.c.initialize()
        self.assertTrue(await h.c.handle_user_text("my father has chest pain"))
        self.assertEqual(h.transferred, ["+251900000000"])
        self.assertEqual(h.c.resolution, "ESCALATED")
        await h.c.finish("caller-hangup")
        last = [r for r in srv.requests if r[0] == "PATCH"][-1][3]
        self.assertEqual((last["resolution_status"], last["escalation_reason"], last["transfer_outcome"]),
                         ("ESCALATED", "KEYWORD_TRIGGER", "ANSWERED"))

    async def test_transfer_failure_falls_back_to_callback(self):
        srv = self.srv(); h = Harness(srv.url); h.fail_transfer = True; await h.c.initialize()
        self.assertTrue(await h.c.handle_user_text("I want a human"))
        self.assertTrue(any(r[1].endswith("/callback-requests") for r in srv.requests))
        self.assertEqual(h.c.transfer_outcome, "FAILED")
        self.assertEqual(h.ended, [True])                              # agent terminates the call

    async def test_no_transfer_number_creates_callback_and_hangs_up(self):
        srv = self.srv(escalation="CALLBACK"); h = Harness(srv.url); await h.c.initialize()
        self.assertTrue(await h.c.handle_user_text("operator please"))
        self.assertEqual(h.ended, [True]); self.assertEqual(h.transferred, [])

    async def test_goodbye_agent_terminates(self):
        srv = self.srv(); h = Harness(srv.url); await h.c.initialize()
        self.assertTrue(await h.c.handle_user_text("ok goodbye"))
        self.assertEqual(h.ended, [True]); self.assertTrue(h.c.ending)
        await h.c.hang_up("again"); self.assertEqual(h.ended, [True])  # no double hangup

    async def test_silence_prompt_then_hangup_and_recovery(self):
        srv = self.srv(); h = Harness(srv.url); await h.c.initialize()
        await h.c.on_user_away()
        self.assertEqual(h.said[-1], intents_phrase("am", "STILL_THERE"))
        h.c.user_active()                                              # caller speaks again -> cancel
        await asyncio.sleep(0.15); self.assertEqual(h.ended, [])
        await h.c.on_user_away(); await asyncio.sleep(0.2)             # silence again -> hang up
        self.assertEqual(h.ended, [True])

    async def test_backend_refuses_number(self):
        srv = self.srv(refuse=True); h = Harness(srv.url)
        d = await h.c.initialize()
        self.assertEqual((d.action, d.message, d.language), ("PLAY_MESSAGE", "Not available", "en"))

    async def test_backend_down_never_drops_call(self):
        h = Harness("http://127.0.0.1:9/x", BACKEND_TIMEOUT_SECONDS="1")
        d = await h.c.initialize()
        self.assertEqual((d.action, d.greeting), ("START_AGENT", cc.DEFAULT_GREETING["am"]))
        await h.c.finish("caller-hangup")                              # must not raise

    async def test_standalone_without_service_key(self):
        h = Harness("http://127.0.0.1:9/x", INTERNAL_SERVICE_KEY="")
        self.assertEqual((await h.c.initialize()).action, "START_AGENT")

    async def test_max_duration(self):
        srv = self.srv(); h = Harness(srv.url, MAX_CALL_SECONDS="1"); await h.c.initialize()
        h.c.start_timers(); await asyncio.sleep(1.2)
        self.assertEqual(h.ended, [True])


def intents_phrase(lang, table="SWITCH_CONFIRM"):
    from voice_agent import intents
    return intents.phrase(getattr(intents, table), lang)


# ---- LiveKit admin against a fake `livekit.api` ---------------------------------------------------
def install_fake_api():
    class Msg:
        def __init__(self, **kw): self.__dict__.update(kw)
    names = ["ListRoomsRequest", "ListSIPInboundTrunkRequest", "ListSIPDispatchRuleRequest", "SIPInboundTrunkInfo",
             "CreateSIPInboundTrunkRequest", "DeleteSIPTrunkRequest", "DeleteSIPDispatchRuleRequest", "SIPDispatchRule",
             "SIPDispatchRuleIndividual", "RoomConfiguration", "RoomAgentDispatch", "CreateSIPDispatchRuleRequest",
             "SIPDispatchRuleInfo", "DeleteRoomRequest", "TransferSIPParticipantRequest", "VideoGrants"]
    api = types.ModuleType("livekit.api")
    for n in names:
        setattr(api, n, type(n, (Msg,), {}))

    class Token:
        def __init__(self, k, s): pass
        def with_identity(self, i): return self
        def with_grants(self, g): return self
        def to_jwt(self): return "jwt"
    api.AccessToken = Token
    state = types.SimpleNamespace(trunks=[], rules=[], rooms=[], deleted=[], transfers=[], fail=None, n=0)

    class Sip:
        async def list_sip_inbound_trunk(self, r): return types.SimpleNamespace(items=list(state.trunks))
        async def list_sip_dispatch_rule(self, r): return types.SimpleNamespace(items=list(state.rules))
        async def create_sip_inbound_trunk(self, r):
            state.n += 1; t = r.trunk; t.sip_trunk_id = f"ST_{state.n}"; state.trunks.append(t); return t
        async def create_sip_dispatch_rule(self, r):
            state.n += 1; i = r.dispatch_rule; i.sip_dispatch_rule_id = f"SDR_{state.n}"; state.rules.append(i); return i
        async def delete_sip_trunk(self, r):
            state.deleted.append(r.sip_trunk_id); state.trunks[:] = [t for t in state.trunks if t.sip_trunk_id != r.sip_trunk_id]
        async def delete_sip_dispatch_rule(self, r):
            state.deleted.append(r.sip_dispatch_rule_id); state.rules[:] = [t for t in state.rules if t.sip_dispatch_rule_id != r.sip_dispatch_rule_id]
        async def transfer_sip_participant(self, r): state.transfers.append(r)

    class Room:
        async def list_rooms(self, r):
            if state.fail: raise RuntimeError(state.fail)
            return types.SimpleNamespace(rooms=state.rooms)
        async def delete_room(self, r): state.deleted.append(r.room)

    class Dispatch:
        async def list_dispatch(self, room_name): return []

    class Client:
        def __init__(self, *a): self.sip, self.room, self.agent_dispatch = Sip(), Room(), Dispatch()
        async def aclose(self): pass
    api.LiveKitAPI = Client
    lk = sys.modules.get("livekit") or types.ModuleType("livekit")
    lk.api = api
    sys.modules["livekit"], sys.modules["livekit.api"] = lk, api
    return state


class LiveKitAdminTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._saved = {k: sys.modules.get(k) for k in ("livekit", "livekit.api")}
        self.state = install_fake_api()
        self.s = S.load_settings({**ENV, "SIP_AUTH_USERNAME": "u", "SIP_AUTH_PASSWORD": "p"})

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None: sys.modules.pop(k, None)
            else: sys.modules[k] = v

    async def test_connectivity_ok_and_failure_messages(self):
        r = await admin.verify_connectivity(self.s)
        self.assertTrue(r.ok, [c for c in r.checks if not c.ok])
        self.assertEqual([c.name for c in r.checks], ["access token", "server + credentials", "sip api", "agent dispatch api"])
        self.state.fail = "HTTP 401 unauthorized"
        r = await admin.verify_connectivity(self.s)
        bad = next(c for c in r.checks if c.name == "server + credentials")
        self.assertFalse(bad.ok); self.assertIn("LIVEKIT_API_KEY", bad.detail)
        self.state.fail = "Cannot connect to host localhost:7880"
        bad = next(c for c in (await admin.verify_connectivity(self.s)).checks if c.name == "server + credentials")
        self.assertIn("livekit-server running", bad.detail)

    async def test_setup_builds_trunk_and_agent_dispatch_rule(self):
        res = await admin.setup_inbound_sip(self.s)
        t, r = self.state.trunks[0], self.state.rules[0]
        self.assertEqual((t.numbers, t.allowed_addresses, t.auth_username, t.auth_password, t.krisp_enabled),
                         (["+251111234567"], ["10.0.0.0/24"], "u", "p", False))
        self.assertEqual(r.rule.dispatch_rule_individual.room_prefix, "call-")       # one new room per call
        self.assertEqual(r.room_config.agents[0].agent_name, "addis-care-inbound")   # explicit agent dispatch
        self.assertEqual(r.trunk_ids, [res["trunk_id"]])

    async def test_setup_is_idempotent(self):
        await admin.setup_inbound_sip(self.s); await admin.setup_inbound_sip(self.s)
        self.assertEqual((len(self.state.trunks), len(self.state.rules)), (1, 1))
        self.assertEqual(len(self.state.deleted), 2)

    async def test_skip_trunk_gives_catch_all_rule(self):
        await admin.setup_inbound_sip(self.s, skip_trunk=True)
        self.assertEqual(self.state.rules[0].trunk_ids, [])          # matches every (per-org) trunk

    async def test_trunk_requires_number(self):
        s = S.load_settings({**ENV, "SIP_INBOUND_NUMBERS": ""})
        with self.assertRaises(admin.LiveKitAdminError):
            await admin.ensure_inbound_trunk(s)

    async def test_teardown_list_end_and_transfer(self):
        await admin.setup_inbound_sip(self.s)
        listing = await admin.list_inbound_sip(self.s)
        self.assertEqual(listing["trunks"][0]["numbers"], ["+251111234567"])
        self.assertEqual(await admin.teardown_inbound_sip(self.s), {"trunks": 1, "rules": 1})
        await admin.end_call(self.s, "call-x"); self.assertIn("call-x", self.state.deleted)
        await admin.transfer_call(self.s, "call-x", "sip_+251", "+251900000000")
        self.assertEqual(self.state.transfers[0].transfer_to, "tel:+251900000000")


if __name__ == "__main__":
    unittest.main()

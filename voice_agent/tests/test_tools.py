"""Addis tool loop + action handler tests (no LiveKit, no network)."""
import asyncio
import types
import unittest

from voice_agent import addis_tools
from voice_agent.actions import ActionHandler, ActionResult, Decision
from voice_agent.backend_client import BackendError


def tool_resp(name, args_json, call_id="c1"):
    msg = {"role": "assistant", "content": None,
           "tool_calls": [{"id": call_id, "type": "function", "addis_tool_state": "OPAQUE",
                           "function": {"name": name, "arguments": args_json}}]}
    return {"choices": [{"message": msg}]}, msg


def text_resp(text):
    return {"choices": [{"message": {"role": "assistant", "content": text}}]}


class LoopTests(unittest.IsolatedAsyncioTestCase):
    async def test_plain_answer(self):
        calls = []
        create = lambda m, t: (calls.append((m, t)), text_resp(" ሰላም "))[1]
        out = await addis_tools.complete(create=create, messages=[{"role": "user", "content": "hi"}],
                                         run_tool=None, max_rounds=3)
        self.assertEqual(out, "ሰላም")
        self.assertIs(calls[0][1], addis_tools.TOOLS)

    async def test_tool_round_trip_returns_assistant_message_unchanged(self):
        r1, msg = tool_resp("book_appointment", '{"patient_name": "Abebe", "department": "Cardiology"}')
        seen, replies = [], iter([r1, text_resp("Recorded.")])
        create = lambda m, t: (seen.append(list(m)), next(replies))[1]
        ran = []

        async def run_tool(decision):
            ran.append(decision)
            return ActionResult("REQUEST recorded")

        out = await addis_tools.complete(create=create, messages=[{"role": "user", "content": "book"}],
                                         run_tool=run_tool, max_rounds=3)
        self.assertEqual(out, "Recorded.")
        self.assertEqual((ran[0].action, ran[0].args["department"]), ("book_appointment", "Cardiology"))
        second = seen[1]
        self.assertIs(second[1], msg)                                          # opaque addis_tool_state preserved
        self.assertEqual(second[2], {"role": "tool", "tool_call_id": "c1", "name": "book_appointment",
                                     "content": "REQUEST recorded"})

    async def test_silent_actions_say_nothing(self):
        r1, _ = tool_resp("end_call", "{}")
        create = lambda m, t: r1
        out = await addis_tools.complete(create=create, messages=[{"role": "user", "content": "bye"}],
                                         run_tool=lambda d: _async(ActionResult(speak=False)), max_rounds=3)
        self.assertEqual(out, "")

    async def test_round_cap_forces_plain_answer(self):
        r, _ = tool_resp("lookup_appointments", "{}")
        tools_seen = []
        create = lambda m, t: (tools_seen.append(t), r)[1]
        out = await addis_tools.complete(create=create, messages=[{"role": "user", "content": "x"}],
                                         run_tool=lambda d: _async(ActionResult("none found")), max_rounds=2)
        self.assertEqual(out, "")
        self.assertEqual(len(tools_seen), 3)
        self.assertIsNone(tools_seen[-1])                                      # last round without tools

    async def test_bad_arguments_json_is_tolerated(self):
        r1, _ = tool_resp("lookup_appointments", "{not json")
        replies = iter([r1, text_resp("ok")])
        out = await addis_tools.complete(create=lambda m, t: next(replies), messages=[{"role": "user", "content": "x"}],
                                         run_tool=lambda d: _async(ActionResult("n")), max_rounds=3)
        self.assertEqual(out, "ok")

    def test_to_decision(self):
        self.assertEqual(addis_tools.to_decision("transfer_to_staff", {"reason": "emergency"}).action, "emergency")
        self.assertEqual(addis_tools.to_decision("transfer_to_staff", {"reason": "human"}).action, "transfer_staff")
        self.assertEqual(addis_tools.to_decision("nope", {}).action, "none")

    def test_schemas_are_wellformed(self):
        names = [t["function"]["name"] for t in addis_tools.TOOLS]
        self.assertEqual(sorted(names), sorted(["book_appointment", "lookup_appointments", "cancel_appointment",
                                                "transfer_to_staff", "end_call", "set_language"]))
        for t in addis_tools.TOOLS:
            self.assertEqual(t["function"]["parameters"]["type"], "object")


async def _async(v):
    return v


class FakeController:
    def __init__(self, ready=True):
        self.org_id, self.call_id = ("org1", "call1") if ready else (None, None)
        self.s = types.SimpleNamespace(backend=types.SimpleNamespace(service_key="k" if ready else ""))
        self.caller = types.SimpleNamespace(caller_number="+251911223344")
        self.language, self.turns, self.log = "am", 1, []

    async def set_language(self, code): self.language = code; self.log.append(("lang", code))
    def schedule(self, coro): self.log.append("scheduled"); coro.close()
    async def request_staff(self): pass
    async def emergency_handoff(self): pass
    async def caller_goodbye(self): pass


class FakeBackend:
    def __init__(self, status="PENDING", appts=None, fail=False):
        self.status, self.appts, self.fail, self.created, self.cancelled = status, appts or [], fail, [], []

    async def create_appointment(self, org, payload):
        if self.fail: raise BackendError("boom")
        self.created.append(payload); return {"id": "abcdef123456", "status": self.status}

    async def find_appointments(self, org, *, caller_number):
        if self.fail: raise BackendError("boom")
        return self.appts

    async def cancel_appointment(self, org, appt_id, *, call_id):
        self.cancelled.append(appt_id); return {}


class HandlerTests(unittest.IsolatedAsyncioTestCase):
    async def test_book_missing_fields_asks_one_question(self):
        h = ActionHandler(controller=FakeController(), backend=FakeBackend())
        r = await h.run(Decision("book_appointment", {"patient_name": "Abebe"}))
        self.assertIn("NOT done", r.note); self.assertIn("department", r.note)
        self.assertEqual(h.backend.created, [])

    async def test_book_pending_is_not_called_confirmed(self):
        h = ActionHandler(controller=FakeController(), backend=FakeBackend("PENDING"))
        r = await h.run(Decision("book_appointment", {"patient_name": "Abebe", "department": "Cardiology",
                                                      "preferred_date_text": "next Monday"}))
        self.assertIn("NOT yet confirmed", r.note)
        sent = h.backend.created[0]
        self.assertEqual((sent["preferred_date"], sent["preferred_date_text"], sent["caller_number"]),
                         (None, "next Monday", "+251911223344"))

    async def test_book_iso_date_and_confirmed(self):
        h = ActionHandler(controller=FakeController(), backend=FakeBackend("CONFIRMED"))
        r = await h.run(Decision("book_appointment", {"patient_name": "A", "department": "ENT", "preferred_date": "2027-01-05"}))
        self.assertIn("CONFIRMED", r.note); self.assertEqual(h.backend.created[0]["preferred_date"], "2027-01-05")

    async def test_backend_down_never_claims_success(self):
        h = ActionHandler(controller=FakeController(), backend=FakeBackend(fail=True))
        r = await h.run(Decision("book_appointment", {"patient_name": "A", "department": "ENT", "preferred_date": "2027-01-05"}))
        self.assertIn("do NOT say anything was booked", r.note)

    async def test_standalone_without_backend(self):
        h = ActionHandler(controller=FakeController(ready=False), backend=FakeBackend())
        r = await h.run(Decision("lookup_appointments", {}))
        self.assertIn("not available", r.note)

    async def test_side_effect_runs_once_per_turn(self):
        h = ActionHandler(controller=FakeController(), backend=FakeBackend())
        d = Decision("book_appointment", {"patient_name": "A", "department": "ENT", "preferred_date_text": "tomorrow"})
        await h.run(d); await h.run(d)
        self.assertEqual(len(h.backend.created), 1)
        h.c.turns = 2; await h.run(d)
        self.assertEqual(len(h.backend.created), 2)

    async def test_cancel_requires_confirmation(self):
        appt = {"id": "A1", "department": "ENT", "scheduled_at": "2027-01-05 09:00", "status": "CONFIRMED"}
        h = ActionHandler(controller=FakeController(), backend=FakeBackend(appts=[appt]))
        r = await h.run(Decision("cancel_appointment", {}))
        self.assertIn("confirm", r.note); self.assertEqual(h.backend.cancelled, [])
        h.c.turns = 2
        r = await h.run(Decision("cancel_appointment", {"confirmed": True}))
        self.assertIn("CANCELLED", r.note); self.assertEqual(h.backend.cancelled, ["A1"])

    async def test_cancel_with_several_asks_which(self):
        appts = [{"id": "A1", "department": "ENT"}, {"id": "A2", "department": "Eye"}]
        h = ActionHandler(controller=FakeController(), backend=FakeBackend(appts=appts))
        r = await h.run(Decision("cancel_appointment", {"confirmed": True}))
        self.assertIn("which one", r.note); self.assertEqual(h.backend.cancelled, [])

    async def test_call_control_actions_are_silent_and_scheduled(self):
        h = ActionHandler(controller=FakeController(), backend=FakeBackend())
        for act in ("transfer_staff", "emergency", "end_call"):
            h.c.turns += 1
            r = await h.run(Decision(act, {})); self.assertFalse(r.speak)
        self.assertEqual(h.c.log.count("scheduled"), 3)

    async def test_set_language(self):
        h = ActionHandler(controller=FakeController(), backend=FakeBackend())
        r = await h.run(Decision("set_language", {"language": "om"}))
        self.assertEqual(h.c.language, "om"); self.assertIn("Afaan Oromo", r.note)


if __name__ == "__main__":
    unittest.main()
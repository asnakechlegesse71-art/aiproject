# LiveKit inbound call system (Addis Care)

A patient dials the hospital number → LiveKit SIP receives the INVITE → LiveKit Server creates a room →
the Python agent joins, greets in the configured language and talks to the patient using **Addis AI**
(STT, streaming LLM, streaming TTS). Inbound only. Nothing outside `voice_agent/`, `.env.example` and
`requirements-voice.txt` was changed; the Django modules are untouched and re-used through their internal API.

```
voice_agent/
  settings.py          env config + validation (no credentials in code)
  livekit_admin.py     connectivity check, inbound trunk, dispatch rule, end/transfer call   (livekit-api)
  sip_info.py          caller number / dialed number / SIP status extraction
  agent.py             AgentServer + entrypoint (dispatch → detect SIP caller → session → greet)
  call_controller.py   per-call state machine: backend records, language, escalation, silence, hangup
  intents.py           keyword intents (language switch, goodbye, human, emergency) + fixed phrases
  receptionist.py      prompt + Agent subclass
  addis/               STT (Scribe live + batch fallback), streaming LLM (addisai SDK), streaming TTS
  backend_client.py    existing Django /internal/* endpoints (X-Service-Key)
  cli.py               check | setup-sip | list-sip | teardown-sip | simulate
  deploy/              docker-compose (redis + livekit-server + livekit-sip) for local LiveKit
  tests/               45 tests
```

## 1. Set up (local LiveKit)

```bash
pip install -r requirements-voice.txt
cp .env.example .env
livekit-server generate-keys            # put the pair in LIVEKIT_API_KEY / LIVEKIT_API_SECRET
# fill ADDIS_API_KEY, INTERNAL_SERVICE_KEY (same value the Django backend uses), SIP_INBOUND_NUMBERS
docker compose -f voice_agent/deploy/docker-compose.yml --env-file .env up -d
python -m voice_agent.cli check         # server + credentials + SIP API + agent-dispatch API
```

## 2. SIP: trunk + dispatch rule

```bash
python -m voice_agent.cli setup-sip                 # trunk (numbers, allowed IPs, auth) + dispatch rule
python -m voice_agent.cli setup-sip --skip-trunk    # only the rule: it then matches every trunk, including the
                                                    # per-organisation trunks the portal creates (api.modules.telephony)
python -m voice_agent.cli list-sip
```
The dispatch rule is `SIPDispatchRuleIndividual(room_prefix="call-")` (new room per call, created
automatically) with `room_config.agents=[RoomAgentDispatch(agent_name=LIVEKIT_AGENT_NAME)]`, so the agent is
dispatched the moment LiveKit creates the room. Point your provider/PBX at `<host>:5060`, sending the
hospital number in the To header, from an IP listed in `SIP_ALLOWED_ADDRESSES` (and/or with the digest auth).

## 3. Run the agent

```bash
python -m voice_agent.agent dev        # development      | `start` for production | `console` to talk in the terminal
```

## 4. Call flow → code

| # | Step | Where |
|---|------|-------|
| 1-2 | Patient calls; provider/PBX forwards to LiveKit SIP | your telephony |
| 3-4 | INVITE received, trunk authenticated | livekit-sip + trunk from `ensure_inbound_trunk` |
| 5-6 | Dispatch rule matches, room created | `ensure_dispatch_rule` |
| 7 | Agent dispatched by name | `@server.rtc_session(agent_name=...)` |
| 8 | SIP caller detected, number extracted | `wait_for_caller`, `sip_info.extract_caller` |
| 9 | Voice session starts | `AgentSession` + `session.start` (`agent.py`) |
| 10 | Greeting | `say(decision.greeting)` — exact hospital text, no LLM latency |
| 11-12 | Conversation | Addis STT → streaming Addis LLM → streaming Addis TTS; barge-in via VAD |
| 13 | End | caller hangup: `participant_disconnected` / `sip.callStatus=hangup` / session close; agent hangup: farewell + `delete_room` (SIP BYE); then the call record is finalised once |

Languages: Amharic (default per hospital config), English, Afaan Oromo, Tigrinya, Sidama. The caller can
press **1-5** (am, en, om, ti, sid) or say the language name; STT, LLM, TTS voice and prompt all switch.
Silence → “are you still there?” → hangup. Emergency words → emergency note + escalation (transfer/callback).

## 5. Tests

```bash
python -m unittest discover -s voice_agent/tests -t .          # no LiveKit SDK needed (45 tests)
python -m voice_agent.cli check                                # live server check
ALLOW_SIMULATED_CALLERS=true python -m voice_agent.agent dev   # terminal 1
python -m voice_agent.cli simulate [--wav question.wav]        # terminal 2: PASS when the agent greets
```
`simulate` reproduces everything except the SIP/RTP leg. For the real leg, register a softphone
(Linphone, Zoiper) or run `sipp`/`pjsua` against `<host>:5060`, dialing `SIP_INBOUND_NUMBERS[0]`.

## 6. Known limits (read before going live)

* **English TTS**: Addis publishes no English voice. English replies use `ADDIS_TTS_*_EN` (default: the Amharic
  voice). If you have an English-capable voice, set it there.
* **Native-speaker review**: fixed phrases for Afaan Oromo and Tigrinya in `intents.py` / `call_controller.py` are drafts;
  Sidama has *no* reviewed text yet and falls back to Amharic. Add `"sid"` entries once translated.
* **Chat language**: Addis chat documents Amharic/Oromo targets; Tigrinya/Sidama/English are passed through and may
  be answered in the nearest supported language.
* **Language detection**: no automatic language ID — callers choose by keypad or by saying the language name.
* **Concurrency**: Addis allows 3 concurrent live Scribe sessions per account. When busy, STT silently falls back to
  batch (`ADDIS_STT_MODE=batch` to always use it).
* **Call records**: the existing DB only accepts `am-ET` / `en-US`; Oromo/Tigrinya/Sidama calls are stored as `am-ET`.
* The Addis chat stream cannot use tool calls, so call control is rule-based (`intents.py`), not LLM-driven.

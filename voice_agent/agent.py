"""LiveKit inbound-call agent.

Run (development, auto-reload):   python -m voice_agent.agent dev
Run (production worker):          python -m voice_agent.agent start
Talk to it from your terminal:    python -m voice_agent.agent console

Lifecycle per call (see README for the full 13-step flow):
  dispatch rule creates room + dispatches this agent  ->  entrypoint() runs
  -> connect -> wait for the SIP participant -> identify caller -> resolve hospital config via Django backend
  -> start AgentSession (Addis STT / Addis LLM / Addis TTS) -> greet -> converse
  -> end on caller hangup (participant disconnect / sip.callStatus=hangup) or agent hangup (room delete)
"""
from __future__ import annotations

import asyncio
import logging

from livekit import rtc
from livekit.agents import Agent, AgentServer, AgentSession, JobContext, JobProcess, cli, room_io
from livekit.plugins import silero

from . import addis, keypad, languages, livekit_admin
from .backend_client import BackendClient
from .call_controller import CallController
from .logging_setup import mask_number, setup_logging
from .receptionist import build_instructions, make_agent
from .session_config import session_kwargs, signature_params, start_kwargs
from .settings import Settings, load_settings, require_addis_key
from .sip_info import CallerInfo, extract_caller, is_hangup, sip_diagnostics

log = logging.getLogger("voice_agent.agent")

SETTINGS: Settings = load_settings()
setup_logging(SETTINGS.log_level)

server = AgentServer()


def prewarm(proc: JobProcess) -> None:
    """Load the VAD once per worker process, not per call."""
    proc.userdata["vad"] = silero.VAD.load(min_silence_duration=0.4)
    import addisai  # noqa: F401  (pre-import: avoids blocking the event loop on the first call)


server.setup_fnc = prewarm

SIP_KIND = rtc.ParticipantKind.PARTICIPANT_KIND_SIP


async def wait_for_caller(ctx: JobContext, settings: Settings, timeout: float = 30.0) -> rtc.RemoteParticipant | None:
    """Detect the incoming SIP participant (or, only when ALLOW_SIMULATED_CALLERS=true, a tagged test caller)."""
    kinds = [SIP_KIND]
    if settings.call.allow_simulated_callers:
        kinds.append(rtc.ParticipantKind.PARTICIPANT_KIND_STANDARD)
    try:
        return await asyncio.wait_for(ctx.wait_for_participant(kind=kinds), timeout)
    except asyncio.TimeoutError:
        return None


def build_llm(settings: Settings, addis_key: str):
    """Addis chat LLM with function calling."""
    from .addis_tools_llm import AddisToolsLLM
    a = settings.addis
    base = addis.LLM(api_key=addis_key, language="am", temperature=a.llm_temperature,
                     max_tokens=a.llm_max_tokens, base_url=a.base_url)
    log.info("LLM: Addis AI with function calling (non-streaming)")
    return AddisToolsLLM(base, max_rounds=a.tool_rounds, follow_caller=a.follow_caller_language)


@server.rtc_session(agent_name=SETTINGS.sip.agent_name)
async def inbound_call(ctx: JobContext) -> None:
    settings = SETTINGS
    ctx.log_context_fields = {"room": ctx.room.name}
    log.info("Dispatched to room %s (job %s)", ctx.room.name, ctx.job.id)

    await ctx.connect()

    participant = await wait_for_caller(ctx, settings)
    if participant is None:
        log.error("No SIP participant joined room %s within the timeout; shutting down", ctx.room.name)
        ctx.shutdown(reason="no-caller")
        return

    is_sip = participant.kind == SIP_KIND
    caller: CallerInfo = extract_caller(participant.identity, dict(participant.attributes), is_sip=is_sip)
    # wait_for_caller() only returns a non-SIP participant when ALLOW_SIMULATED_CALLERS=true
    # (simulate command / console mode), so no further check is needed here.
    if not is_sip:
        log.warning("Non-SIP test caller %s accepted (ALLOW_SIMULATED_CALLERS=true)", participant.identity)
    log.info("Incoming call: caller=%s dialed=%s sip_call_id=%s status=%s", mask_number(caller.caller_number),
             caller.dialed_number or "?", caller.sip_call_id or "?", caller.call_status or "?")

    # ---- plugins ---------------------------------------------------------------------------
    api_key = require_addis_key(settings)
    a = settings.addis
    backend = BackendClient(settings.backend)
    vad = ctx.proc.userdata["vad"]

    stt_ = addis.STT(api_key=api_key, base_url=a.base_url, language="am", backend=a.stt_backend, mode=a.stt_mode,
                     chunk=a.stt_chunk, vad=vad)
    llm_ = build_llm(settings, api_key)
    prompt_mode = "addis_tools"
    tts_lang, tts_voice = a.tts_voices["am"]
    tts_ = addis.TTS(api_key=api_key, base_url=a.base_url, language=tts_lang, voice_id=tts_voice)

    sk = session_kwargs(signature_params(AgentSession.__init__), user_away_timeout=settings.call.silence_prompt_seconds)
    try:
        session = AgentSession(stt=stt_, llm=llm_, tts=tts_, vad=vad, **sk)
    except (TypeError, ValueError) as exc:     # this SDK release rejects the preemptive_generation option shape
        log.warning("AgentSession rejected turn options (%s); retrying without preemptive_generation override", exc)
        sk.get("turn_handling", {}).pop("preemptive_generation", None)
        session = AgentSession(stt=stt_, llm=llm_, tts=tts_, vad=vad, **sk)

    agent_holder: dict[str, Agent] = {}

    async def apply_language(code: str) -> None:
        voice_lang, voice_id = a.tts_voices.get(code) or a.tts_voices["am"]
        stt_.update_options(language=languages.LANGUAGES[code].stt_code)
        if hasattr(llm_, "update_options"):
            llm_.update_options(language=languages.LANGUAGES[code].chat_code)
        tts_.update_options(language=voice_lang, voice_id=voice_id)
        agent = agent_holder.get("agent")
        if agent is not None:
            await agent.update_instructions(build_instructions(controller.config, code, settings.call.emergency_number, mode=prompt_mode))

    async def say(text: str) -> None:
        handle = session.say(text, allow_interruptions=False)
        await handle.wait_for_playout()

    async def end_room() -> None:
        await livekit_admin.end_call(settings, ctx.room.name)

    async def transfer(number: str) -> None:
        await livekit_admin.transfer_call(settings, ctx.room.name, participant.identity, number)

    controller = CallController(settings=settings, backend=backend, caller=caller, room_name=ctx.room.name,
                                say=say, apply_language=apply_language, end_room=end_room, transfer=transfer,
                                is_test=not is_sip)

    from .actions import ActionHandler
    llm_.set_handler(ActionHandler(controller=controller, backend=backend))

    decision = await controller.initialize()
    if decision.language != "am":
        await apply_language(decision.language)

    agent = make_agent(build_instructions(decision.agent_config, decision.language, settings.call.emergency_number,
                                         mode=prompt_mode), controller)
    agent_holder["agent"] = agent

    # ---- events: caller input, silence, SIP status, disconnects ------------------------
    @session.on("user_state_changed")
    def _on_user_state(ev) -> None:
        if ev.new_state == "away":
            asyncio.create_task(controller.on_user_away())
        else:
            controller.user_active()

    @session.on("user_input_transcribed")
    def _on_transcript(ev) -> None:
        if getattr(ev, "is_final", False):
            log.info("caller (%s): %s", controller.language, ev.transcript)

    @session.on("close")
    def _on_close(ev) -> None:
        asyncio.create_task(controller.finish("agent-hangup" if controller.ending else "caller-hangup"))

    @ctx.room.on("participant_attributes_changed")
    def _on_attrs(changed: dict, p: rtc.Participant) -> None:
        if p.identity != participant.identity:
            return
        if "sip.callStatus" in changed:
            log.info("sip.callStatus=%s", changed["sip.callStatus"])
        if is_hangup(dict(p.attributes)):
            log.info("SIP hangup: %s", sip_diagnostics(dict(p.attributes)))
            asyncio.create_task(controller.finish("caller-hangup"))
            ctx.shutdown(reason="sip-hangup")

    def _on_dtmf(ev) -> None:
        """Keypad language choice (SIP RFC 2833 / 4733 digits). Written defensively: event attributes and the
        interrupt signature differ between livekit releases, so nothing here may raise."""
        try:
            who = keypad.event_participant_identity(ev)
            if who is not None and who != participant.identity:
                return
            digit = keypad.digit_from_event(ev)
            log.info("DTMF received: %r", digit)
            code = languages.from_dtmf(digit)
            if code is None:
                return                                # not a language key (1-5): ignore
            log.info("Keypad language choice: %s -> %s", digit, code)

            async def _choose() -> None:
                await keypad.interrupt_speech(session)     # stop the menu/greeting if it is still playing
                try:
                    await controller.choose_language(code)  # STT + TTS voice + prompt + confirmation together
                except Exception:  # noqa: BLE001
                    log.exception("Keypad language switch failed")

            asyncio.create_task(_choose())
        except Exception:  # noqa: BLE001
            log.exception("DTMF handler error")

    try:
        ctx.room.on("sip_dtmf_received", _on_dtmf)
    except Exception as exc:  # noqa: BLE001
        log.warning("Keypad language selection unavailable on this livekit version: %s", exc)

    @ctx.room.on("participant_disconnected")
    def _on_left(p: rtc.RemoteParticipant) -> None:
        if p.identity == participant.identity:
            log.info("Caller disconnected (%s)", p.disconnect_reason)
            asyncio.create_task(controller.finish("caller-hangup"))

    async def _on_shutdown(reason: str) -> None:
        await controller.finish("ended")

    ctx.add_shutdown_callback(_on_shutdown)

    # ---- start the voice session ---------------------------------------------------------------
    await session.start(**start_kwargs(
        has_room_options=hasattr(room_io, "RoomOptions"), participant_identity=participant.identity,
        agent=agent, room=ctx.room, room_io=room_io))
    controller.start_timers()

    if decision.action == "PLAY_MESSAGE":
        await say(decision.message)
        await controller.hang_up("refused")
        return

    try:
        await say(decision.greeting)      # deterministic greeting: no LLM latency, exact hospital wording
    except Exception as exc:  # noqa: BLE001 - a keypress may interrupt the greeting; that is fine
        log.debug("Greeting interrupted: %s", exc)
    log.info("Greeting played; conversation started (language=%s)", controller.language)


if __name__ == "__main__":
    cli.run_app(server)
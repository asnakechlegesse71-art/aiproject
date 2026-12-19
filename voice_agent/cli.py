"""Command line tools:  python -m voice_agent.cli <command>

  check          verify LiveKit server URL / API key / secret / SIP API / agent-dispatch API
  setup-sip      create the inbound trunk + dispatch rule (idempotent)
  list-sip       show the trunks and dispatch rules
  teardown-sip   remove the trunk + dispatch rule created by setup-sip
  simulate       place a SIMULATED inbound call (no SIP provider needed) and verify the agent answers
"""
from __future__ import annotations

import argparse
import asyncio
import json
import secrets
import sys
import time
import wave

from . import livekit_admin
from .logging_setup import setup_logging
from .settings import ConfigError, Settings, load_settings


async def cmd_check(settings: Settings) -> int:
    report = await livekit_admin.verify_connectivity(settings)
    for c in report.checks:
        tag = "OK" if c.ok else ("FAIL" if c.required else "SKIP")
        print(f"[{tag}] {c.name}: {c.detail}")
    print("\nRequired checks passed (SKIP = optional, not needed for the simulated-call test)."
          if report.ok else "\nSome required checks failed.")
    return 0 if report.ok else 1


async def cmd_setup(settings: Settings, skip_trunk: bool) -> int:
    result = await livekit_admin.setup_inbound_sip(settings, skip_trunk=skip_trunk)
    print(json.dumps(result, indent=2))
    return 0


async def cmd_list(settings: Settings) -> int:
    print(json.dumps(await livekit_admin.list_inbound_sip(settings), indent=2, ensure_ascii=False))
    return 0


async def cmd_teardown(settings: Settings) -> int:
    print(json.dumps(await livekit_admin.teardown_inbound_sip(settings)))
    return 0


def _wav_frames(path: str, sample_rate: int):
    """Yield 10 ms int16 mono chunks of a WAV file (must already be mono PCM16 at ``sample_rate``)."""
    with wave.open(path, "rb") as w:
        if (w.getnchannels(), w.getsampwidth(), w.getframerate()) != (1, 2, sample_rate):
            raise SystemExit(f"{path} must be mono, 16-bit PCM, {sample_rate} Hz")
        step = sample_rate // 100
        while True:
            data = w.readframes(step)
            if not data:
                return
            yield data.ljust(step * 2, b"\x00")


async def cmd_simulate(settings: Settings, caller: str, dialed: str, wav: str | None, wait: float) -> int:
    """Reproduce what LiveKit SIP does on an INVITE: a room is created by a dispatch rule with the agent named
    in room_config.agents, and the caller joins with the same ``sip.*`` attributes. The only thing not
    exercised is the SIP signalling/RTP leg itself (use a softphone for that - see README)."""
    from livekit import api, rtc

    sip = settings.sip
    room_name = f"{sip.room_prefix}{caller.lstrip('+')}_{secrets.token_hex(4)}"
    token = (api.AccessToken(settings.livekit.api_key, settings.livekit.api_secret)
             .with_identity(f"sip_{caller}").with_name(caller)
             .with_attributes({"sip.phoneNumber": caller, "sip.trunkPhoneNumber": dialed,
                               "sip.callID": f"SCL_sim_{secrets.token_hex(4)}", "sip.callStatus": "active"})
             .with_grants(api.VideoGrants(room_join=True, room=room_name))
             .with_room_config(api.RoomConfiguration(agents=[api.RoomAgentDispatch(agent_name=sip.agent_name)]))
             .to_jwt())

    room = rtc.Room()
    agent_audio_ms = 0.0
    first_audio_at: float | None = None
    tasks: list[asyncio.Task] = []

    async def read_agent_audio(track: rtc.Track) -> None:
        nonlocal agent_audio_ms, first_audio_at
        async for ev in rtc.AudioStream(track):
            f = ev.frame
            if f.samples_per_channel and any(f.data[:: max(1, len(f.data) // 64)]):  # non-silent sample
                first_audio_at = first_audio_at or time.monotonic()
            agent_audio_ms += 1000.0 * f.samples_per_channel / f.sample_rate

    @room.on("track_subscribed")
    def _sub(track: rtc.Track, pub, participant) -> None:
        if track.kind == rtc.TrackKind.KIND_AUDIO and participant.identity != f"sip_{caller}":
            print(f"  agent audio track from {participant.identity}")
            tasks.append(asyncio.create_task(read_agent_audio(track)))

    started = time.monotonic()
    print(f"Joining room {room_name} as simulated caller {caller} -> {dialed}")
    await room.connect(settings.livekit.url, token)

    source = rtc.AudioSource(16000, 1)
    mic = rtc.LocalAudioTrack.create_audio_track("caller-mic", source)
    await room.local_participant.publish_track(mic, rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE))

    async def play_wav_after_greeting() -> None:
        if not wav:
            return
        while first_audio_at is None:
            await asyncio.sleep(0.1)
        await asyncio.sleep(max(2.0, agent_audio_ms / 1000.0))     # let the greeting finish
        print(f"  speaking {wav}")
        for chunk in _wav_frames(wav, 16000):
            await source.capture_frame(rtc.AudioFrame(chunk, 16000, 1, len(chunk) // 2))
            await asyncio.sleep(0.01)

    tasks.append(asyncio.create_task(play_wav_after_greeting()))

    deadline = started + wait
    while time.monotonic() < deadline:
        await asyncio.sleep(0.5)
        if first_audio_at is not None and agent_audio_ms >= 1500 and not wav:
            break
    ok = first_audio_at is not None and agent_audio_ms >= 1000
    print(f"\nagent audio received: {agent_audio_ms/1000:.1f}s; first audio after "
          f"{(first_audio_at - started):.1f}s" if first_audio_at else "\nNo agent audio received.")

    for t in tasks:
        t.cancel()
    await room.disconnect()
    try:
        await livekit_admin.end_call(settings, room_name)
    except Exception:  # noqa: BLE001
        pass
    print("RESULT:", "PASS - agent joined and greeted the caller" if ok else
          "FAIL - agent did not answer (is `python -m voice_agent.agent dev` running with ALLOW_SIMULATED_CALLERS=true?)")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="voice_agent.cli", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    s = sub.add_parser("setup-sip")
    s.add_argument("--skip-trunk", action="store_true",
                   help="only create the dispatch rule (use when trunks are created per-organisation by the portal)")
    sub.add_parser("list-sip")
    sub.add_parser("teardown-sip")
    sim = sub.add_parser("simulate")
    sim.add_argument("--caller", default="+251911000001")
    sim.add_argument("--dialed", default=None, help="defaults to the first SIP_INBOUND_NUMBERS entry")
    sim.add_argument("--wav", default=None, help="mono 16 kHz PCM16 WAV the simulated caller speaks after the greeting")
    sim.add_argument("--wait", type=float, default=45.0)
    args = p.parse_args(argv)

    try:
        settings = load_settings()
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    setup_logging(settings.log_level)

    try:
        if args.cmd == "check":
            return asyncio.run(cmd_check(settings))
        if args.cmd == "setup-sip":
            return asyncio.run(cmd_setup(settings, args.skip_trunk))
        if args.cmd == "list-sip":
            return asyncio.run(cmd_list(settings))
        if args.cmd == "teardown-sip":
            return asyncio.run(cmd_teardown(settings))
        if args.cmd == "simulate":
            dialed = args.dialed or (settings.sip.inbound_numbers[0] if settings.sip.inbound_numbers else "+251111234567")
            return asyncio.run(cmd_simulate(settings, args.caller, dialed, args.wav, args.wait))
    except livekit_admin.LiveKitAdminError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
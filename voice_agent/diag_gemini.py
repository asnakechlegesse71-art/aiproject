"""Gemini connectivity/latency diagnostic. Run from the project root:

    python -m voice_agent.diag_gemini            # list flash models + test the configured model
    python -m voice_agent.diag_gemini --model gemini-2.5-flash

Reads GOOGLE_API_KEY (and GEMINI_MODEL) from .env. The key is never printed."""
from __future__ import annotations

import argparse
import os
import time


def main() -> None:
    from dotenv import load_dotenv
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="")
    args = ap.parse_args()
    key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not key:
        raise SystemExit("GOOGLE_API_KEY is not set in .env")

    from google import genai
    from google.genai import types
    client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=30000))

    default = ""
    try:
        from livekit.plugins import google
        default = google.LLM(api_key=key).model
    except Exception as exc:  # noqa: BLE001
        print("could not read plugin default model:", exc)
    model = args.model or os.environ.get("GEMINI_MODEL", "").strip() or default
    print("plugin default model:", default or "?")
    print("testing model       :", model)

    t0 = time.monotonic()
    try:
        names = [m.name for m in client.models.list() if "generateContent" in (m.supported_actions or [])]
        flash = [n.removeprefix("models/") for n in names if "flash" in n]
        print(f"[{time.monotonic()-t0:5.2f}s] models.list OK; flash models: {flash}")
    except Exception as exc:  # noqa: BLE001
        print(f"[{time.monotonic()-t0:5.2f}s] models.list FAILED: {type(exc).__name__}: {str(exc)[:200]}")

    prompt = "በአንድ አጭር የአማርኛ አረፍተ ነገር ሰላም በለኝ።"
    for label, thinking in (("default thinking", None), ("thinking off/minimal", 0)):
        cfg = types.GenerateContentConfig(max_output_tokens=60)
        if thinking is not None:
            cfg = types.GenerateContentConfig(max_output_tokens=60,
                                              thinking_config=types.ThinkingConfig(thinking_budget=0))
        t = time.monotonic()
        try:
            r = client.models.generate_content(model=model, contents=prompt, config=cfg)
            print(f"[{time.monotonic()-t:5.2f}s] generate_content ({label}) OK -> {(r.text or '')[:80]!r}")
        except Exception as exc:  # noqa: BLE001
            print(f"[{time.monotonic()-t:5.2f}s] generate_content ({label}) FAILED: {type(exc).__name__}: {str(exc)[:200]}")

    t = time.monotonic()
    try:
        first = None
        for chunk in client.models.generate_content_stream(model=model, contents=prompt,
                                                           config=types.GenerateContentConfig(max_output_tokens=60)):
            if first is None and chunk.text:
                first = time.monotonic() - t
                print(f"[{first:5.2f}s] STREAM first chunk -> {chunk.text[:60]!r}")
        print(f"[{time.monotonic()-t:5.2f}s] stream finished")
    except Exception as exc:  # noqa: BLE001
        print(f"[{time.monotonic()-t:5.2f}s] stream FAILED: {type(exc).__name__}: {str(exc)[:200]}")


if __name__ == "__main__":
    main()
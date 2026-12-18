"""The AI receptionist: prompt construction (pure) and the LiveKit ``Agent`` subclass."""
from __future__ import annotations

from . import languages

BASE_RULES = """\
You are {persona}, the AI telephone receptionist of a hospital, speaking with a patient on a phone call.
Speak in {language_name}. Keep every answer to one to three short sentences: this is a voice call, so use
plain spoken language - no lists, markdown, emoji or URLs. Ask one question at a time.
Be {tone}. You help with: appointments and visiting information, department directions, general hospital
questions, and taking messages. You never diagnose, prescribe, or give medical advice. If the caller describes
a medical emergency, tell them to call the emergency number or go to the nearest emergency room immediately.
If you do not know something, say so honestly and offer to arrange a callback from staff - never invent
hospital facts, prices, doctor names or opening hours.
If the caller wants a human, say you are transferring them."""


def build_instructions(agent_config: dict | None, language: str) -> str:
    cfg = agent_config or {}
    lang = languages.LANGUAGES[languages.normalize(language)]
    parts = [BASE_RULES.format(
        persona=cfg.get("persona_name") or "Addis Care Assistant",
        language_name=lang.name,
        tone=(cfg.get("tone") or "PROFESSIONAL").lower(),
    )]
    if cfg.get("topics_to_avoid"):
        parts.append(f"Do not discuss: {cfg['topics_to_avoid']}.")
    if cfg.get("behavior_notes"):
        parts.append(f"Additional guidance from the hospital: {cfg['behavior_notes']}")
    return "\n\n".join(parts)


def make_agent(instructions: str, controller):
    """Create the Agent (imports LiveKit lazily so the pure helpers above stay importable without it)."""
    from livekit.agents import Agent
    from livekit.agents.llm import StopResponse

    class Receptionist(Agent):
        def __init__(self) -> None:
            super().__init__(instructions=instructions)
            self.controller = controller

        async def on_user_turn_completed(self, turn_ctx, new_message) -> None:
            text = (getattr(new_message, "text_content", None) or "").strip()
            if await self.controller.handle_user_text(text):
                raise StopResponse()      # call-control intent handled; do not let the LLM answer as well

    return Receptionist()

"""LiveKit LLM adapter: Addis AI with function calling (non-streaming; see addis_tools.py)."""
import logging
import time

from livekit.agents import DEFAULT_API_CONNECT_OPTIONS, APIConnectionError, APIConnectOptions, llm

from .addis._messages import chat_items_to_addis
from .addis.llm import LLM as AddisLLM
from .addis_tools import complete
from .reply_language import detect

log = logging.getLogger("voice_agent.addis.tools")


class AddisToolsLLM(llm.LLM):
    def __init__(self, base: AddisLLM, *, max_rounds: int = 3, follow_caller: bool = True) -> None:
        super().__init__()
        self._base = base
        self._max_rounds = max_rounds
        self._handler = None
        self._follow = follow_caller     # True: no fixed target_language; reply in the caller's language

    def set_handler(self, handler) -> None:
        self._handler = handler

    @property
    def model(self) -> str:
        return "addis-chat+tools"

    @property
    def provider(self) -> str:
        return "addis-ai"

    def update_options(self, *, language: str) -> None:
        self._base.update_options(language=language)

    def chat(self, *, chat_ctx, tools=None, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS, **_):
        return _Stream(self, chat_ctx=chat_ctx, tools=tools or [], conn_options=conn_options)

    # blocking SDK call (run in a worker thread by addis_tools.complete)
    def create(self, system: str, messages: list[dict], tools):
        b = self._base
        kwargs = dict(system=system, messages=messages, temperature=b._temperature, max_tokens=b._max_tokens)
        if tools:
            kwargs.update(tools=tools, tool_choice="auto")
        if self._follow:                     # let the model answer in the language the caller used
            return b._client.chat.completions.create(**kwargs)
        try:
            return b._client.chat.completions.create(target_language=b._language, **kwargs)
        except TypeError:                    # older SDK without target_language
            return b._client.chat.completions.create(**kwargs)


class _Stream(llm.LLMStream):
    def __init__(self, owner: AddisToolsLLM, *, chat_ctx, tools, conn_options) -> None:
        super().__init__(owner, chat_ctx=chat_ctx, tools=tools, conn_options=conn_options)
        self._o = owner

    async def _run(self) -> None:
        o = self._o
        system, messages = chat_items_to_addis(self._chat_ctx.items)
        if not messages:
            messages = [{"role": "user", "content": "(the caller connected)"}]

        async def run_tool(decision):
            if o._handler is None:
                from .actions import ActionResult
                return ActionResult("No hospital system is connected. Apologise; nothing was done.")
            return await o._handler.run(decision)

        t0 = time.monotonic()
        try:
            text = await complete(create=lambda msgs, tools: o.create(system, msgs, tools), messages=messages,
                                  run_tool=run_tool, max_rounds=o._max_rounds)
        except Exception as exc:  # noqa: BLE001
            raise APIConnectionError(f"Addis chat failed: {exc}") from exc
        log.info("Addis LLM (tools) completed in %.0f ms (%d chars)", (time.monotonic() - t0) * 1000, len(text))
        if text and o._follow:
            ctl = getattr(o._handler, "controller", None)
            if ctl is not None:
                code = detect(text, ctl.language)
                if code != ctl.language:            # switch the voice (and speech recognition) BEFORE this reply is spoken
                    log.info("Reply language detected: %s -> %s", ctl.language, code)
                    try:
                        await ctl.set_language(code)
                    except Exception as exc:  # noqa: BLE001 - never lose the reply over a voice switch
                        log.warning("Could not switch language to %s: %s", code, exc)
        if text:
            self._event_ch.send_nowait(llm.ChatChunk(id="addis-tools", delta=llm.ChoiceDelta(role="assistant", content=text)))
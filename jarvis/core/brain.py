"""Model routing and a bounded multi-step tool-calling agent."""

from __future__ import annotations

import json
import logging
import re
import uuid
from dataclasses import dataclass, field
from typing import Any

import ollama

from jarvis.core.config import Config, CONFIG
from jarvis.core.memory import MemoryStore
from jarvis.core.tts import SpeechSynthesizer
from jarvis.tools import registry as _tool_modules  # noqa: F401
from jarvis.tools.registry import ConfirmCallback, registry

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are J.A.R.V.I.S., a concise, impeccably polite British personal assistant. "
    "Address the user as sir. Use a tool only when the user explicitly requests its action. "
    "Never claim a tool succeeded unless its result confirms success. "
    "For code, file contents, diffs, and command output, give the complete useful result in your final answer; "
    "the voice channel will reduce this to a short summary. Ask for clarification rather than inventing facts."
)
_HEAVY_TERMS = re.compile(
    r"\b(code|coding|program|implement|refactor|debug|file|files|git|commit|shell|command|"
    r"script|architecture|design|analy[sz]e|reason|complex|build|test suite|write .*function)\b",
    re.I,
)
_DETAIL_LINES = re.compile(
    r"(?m)^[ \t]*(?:[-*+][ \t]+|\d+[.)][ \t]+|diff --git\b.*|index [^\n]*|@@.*|[+-]{1,2}[ \t]+).*$"
)


@dataclass
class BrainResult:
    display_text: str
    spoken_text: str
    model: str
    tool_results: list[tuple[str, str]] = field(default_factory=list)


class AgentBrain:
    def __init__(
        self,
        memory: MemoryStore | None = None,
        config: Config = CONFIG,
        groq_client: Any | None = None,
    ) -> None:
        self.config = config
        self.memory = memory or MemoryStore(config.database_path, config.embedding_model)
        self._history: list[dict[str, Any]] = self.memory.load_turns()
        self._groq_client = groq_client
        if self._groq_client is None and config.groq_api_key:
            try:
                from groq import Groq

                self._groq_client = Groq(api_key=config.groq_api_key)
            except Exception:
                logger.exception("Could not initialize Groq client; local models will be used")

    def route(self, prompt: str) -> tuple[str, str]:
        if _HEAVY_TERMS.search(prompt):
            if self._groq_client is not None:
                return "groq", self.config.groq_model
            return "ollama", self.config.coding_model
        return "ollama", self.config.fast_model

    @staticmethod
    def _tool_arguments_as_dict(arguments: Any) -> dict[str, Any]:
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError as exc:
                logger.warning("Model returned invalid JSON tool arguments: %s", exc)
                return {"_invalid_arguments": arguments}
        if isinstance(arguments, dict):
            return arguments
        logger.warning("Tool arguments must be a JSON object; received %s", type(arguments).__name__)
        return {"_invalid_arguments": arguments}

    @classmethod
    def _format_messages_for_groq(
        cls, messages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Create OpenAI-compatible messages without mutating neutral history."""
        formatted: list[dict[str, Any]] = []
        for message in messages:
            if message.get("role") == "tool":
                formatted.append(
                    {
                        "role": "tool",
                        "tool_call_id": message.get("tool_call_id", "call_0"),
                        "content": str(message.get("content", "")),
                    }
                )
                continue
            if message.get("role") == "assistant" and message.get("tool_calls"):
                assistant = {key: value for key, value in message.items() if key != "tool_calls"}
                assistant["tool_calls"] = []
                for tool_call in message["tool_calls"]:
                    function = tool_call.get("function", {})
                    arguments = cls._tool_arguments_as_dict(function.get("arguments", {}))
                    assistant["tool_calls"].append(
                        {
                            "id": tool_call.get("id", "call_0"),
                            "type": "function",
                            "function": {
                                "name": function.get("name", ""),
                                "arguments": json.dumps(arguments),
                            },
                        }
                    )
                formatted.append(assistant)
                continue
            formatted.append(dict(message))
        return formatted

    @classmethod
    def _format_messages_for_ollama(
        cls, messages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Create Ollama-compatible messages without mutating neutral history."""
        formatted: list[dict[str, Any]] = []
        for message in messages:
            if message.get("role") == "tool":
                formatted.append(
                    {
                        "role": "tool",
                        "tool_name": message.get("tool_name", ""),
                        "content": str(message.get("content", "")),
                    }
                )
                continue
            if message.get("role") == "assistant" and message.get("tool_calls"):
                assistant = {key: value for key, value in message.items() if key != "tool_calls"}
                assistant["tool_calls"] = []
                for tool_call in message["tool_calls"]:
                    function = tool_call.get("function", {})
                    assistant["tool_calls"].append(
                        {
                            **tool_call,
                            "function": {
                                **function,
                                "arguments": cls._tool_arguments_as_dict(
                                    function.get("arguments", {})
                                ),
                            },
                        }
                    )
                formatted.append(assistant)
                continue
            formatted.append(dict(message))
        return formatted

    @staticmethod
    def _parse_raw_tool_calls(content: str) -> list[dict[str, Any]]:
        """Parse local-model JSON tool-call objects embedded in response text."""
        decoder = json.JSONDecoder()
        calls: list[dict[str, Any]] = []
        cursor = 0
        while cursor < len(content):
            if content[cursor] != "{":
                cursor += 1
                continue
            try:
                payload, end = decoder.raw_decode(content, cursor)
            except json.JSONDecodeError:
                cursor += 1
                continue
            cursor = end
            if (
                isinstance(payload, dict)
                and isinstance(payload.get("name"), str)
                and isinstance(payload.get("arguments"), dict)
            ):
                calls.append(
                    {
                        "id": uuid.uuid4().hex,
                        "type": "function",
                        "function": {
                            "name": payload["name"],
                            "arguments": payload["arguments"],
                        },
                    }
                )
        return calls

    @staticmethod
    def _spoken_text(display_text: str) -> str:
        """Keep speech brief while leaving the complete response for display."""
        structured = (
            len(display_text) > 220
            or "```" in display_text
            or "`" in display_text
            or bool(_DETAIL_LINES.search(display_text))
        )
        spoken_source = re.sub(r"```.*?```", " ", display_text, flags=re.S)
        spoken_source = _DETAIL_LINES.sub(" ", spoken_source)
        spoken_source = re.sub(r"`[^`]*`", " ", spoken_source)
        spoken_source = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", spoken_source)
        spoken_source = " ".join(spoken_source.split())
        summary = SpeechSynthesizer.spoken_summary(spoken_source)

        if structured:
            opening = re.split(r"(?<=[.!?])\s+", summary, maxsplit=1)[0].strip()
            if len(opening) > 115:
                opening = opening[:115].rsplit(" ", 1)[0].rstrip(" ,;:")
                if opening and opening[-1] not in ".!?":
                    opening += "."
            details_note = "I've printed the full details to your terminal, sir."
            return f"{opening} {details_note}".strip() if opening else details_note

        if len(summary) > 220:
            summary = summary[:220].rsplit(" ", 1)[0].rstrip(" ,;:")
            if summary and summary[-1] not in ".!?":
                summary += "."
        return summary

    def _invoke(self, provider: str, model: str, messages: list[dict[str, Any]]) -> dict[str, Any]:
        schemas = registry.schemas()
        if provider == "groq":
            response = self._groq_client.chat.completions.create(
                model=model,
                messages=self._format_messages_for_groq(messages),
                tools=schemas,
                tool_choice="auto",
                max_tokens=2048,
            )
            message = response.choices[0].message
            calls = []
            for call in message.tool_calls or []:
                calls.append(
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.function.name,
                            "arguments": self._tool_arguments_as_dict(call.function.arguments),
                        },
                    }
                )
            return {"role": "assistant", "content": message.content or "", "tool_calls": calls}

        content_parts: list[str] = []
        calls: list[dict[str, Any]] = []
        stream = ollama.chat(
            model=model,
            messages=self._format_messages_for_ollama(messages),
            tools=schemas,
            stream=True,
            options={
                "num_ctx": self.config.ollama_num_ctx,
                "num_thread": self.config.cpu_threads,
            },
            keep_alive="30m",
        )
        for part in stream:
            message = part.message
            if message.content:
                content_parts.append(message.content)
            if message.tool_calls:
                calls = []
                for call in message.tool_calls:
                    calls.append(
                        {
                            "id": uuid.uuid4().hex,
                            "type": "function",
                            "function": {
                                "name": call.function.name,
                                "arguments": self._tool_arguments_as_dict(
                                    call.function.arguments
                                ),
                            },
                        }
                    )
        content = "".join(content_parts)
        if not calls:
            calls = self._parse_raw_tool_calls(content)
            if calls:
                content = ""
        return {"role": "assistant", "content": content, "tool_calls": calls}

    def process(self, prompt: str, confirm: ConfirmCallback | None = None) -> BrainResult:
        provider, model = self.route(prompt)
        relevant_memory = self.memory.prompt_block(prompt)
        system = SYSTEM_PROMPT + (f"\n{relevant_memory}" if relevant_memory else "")
        messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
        messages.extend(self._history[-12:])
        messages.append({"role": "user", "content": prompt})
        tool_results: list[tuple[str, str]] = []

        for step in range(self.config.max_steps):
            try:
                answer = self._invoke(provider, model, messages)
            except Exception as exc:
                logger.exception("%s model call failed on step %s", provider, step + 1)
                if provider == "groq":
                    provider, model = "ollama", self.config.coding_model
                    continue
                return BrainResult(
                    "I could not complete that request because the language model is unavailable.",
                    "Apologies, sir, the language model is unavailable.",
                    model,
                    tool_results,
                )

            calls = answer.get("tool_calls") or []
            if provider == "ollama" and not calls:
                calls = self._parse_raw_tool_calls(str(answer.get("content") or ""))
                if calls:
                    answer["content"] = ""
            if not calls:
                display = str(answer.get("content") or "I could not produce a response.")
                self._history.extend(
                    [{"role": "user", "content": prompt}, {"role": "assistant", "content": display}]
                )
                self._history = self._history[-12:]
                self.memory.save_turns(self._history)
                return BrainResult(display, self._spoken_text(display), model, tool_results)

            messages.append(answer)
            for call in calls:
                function = call.get("function", {})
                name = str(function.get("name", ""))
                encoded_args = function.get("arguments", "{}")
                try:
                    arguments = json.loads(encoded_args) if isinstance(encoded_args, str) else encoded_args
                    if not isinstance(arguments, dict):
                        raise ValueError("Tool arguments must be a JSON object.")
                except (json.JSONDecodeError, ValueError) as exc:
                    result = f"Invalid arguments for {name}: {exc}"
                else:
                    result = registry.execute(name, arguments, confirm)
                tool_results.append((name, result))
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.get("id", ""),
                        "name": name,
                        "tool_name": name,
                        "content": result,
                    }
                )

        return BrainResult(
            "I reached the six-step action limit before completing the request.",
            "I reached my action limit, sir. Please narrow the request.",
            model,
            tool_results,
        )


def fast_path(text: str) -> str | None:
    """Handle only deterministic, latency-critical controls without an LLM."""
    normalized = text.lower().replace("\u2019", "'").strip(" .!?")
    if re.search(r"\b(shut down jarvis|shutdown jarvis|quit jarvis|exit program)\b", normalized):
        return "__shutdown__"
    if re.search(r"\b(go to sleep|go sleep|that's all|stop listening)\b", normalized):
        return "__sleep__"
    from jarvis.tools.system import get_gpu_stats, system_control
    from jarvis.tools.web import get_weather
    from jarvis.tools.system import get_time

    if re.search(r"\b(weather|temperature outside|forecast)\b", normalized):
        match = re.search(r"\b(?:in|for|at)\s+([a-z\s]+)$", normalized)
        return get_weather(match.group(1).strip() if match else "")
    if "gpu" in normalized:
        return get_gpu_stats()
    if re.search(r"\b(what time|current time|what's the time|what is the time)\b", normalized):
        return get_time()
    for action in ("volume up", "volume down", "mute", "play pause", "next track", "previous track"):
        if re.search(rf"\b{re.escape(action)}\b", normalized):
            return system_control(action)
    if re.fullmatch(r"(?:please )?(?:lock|lock pc|lock my pc|lock workstation|lock computer)", normalized):
        return system_control("lock")
    return None

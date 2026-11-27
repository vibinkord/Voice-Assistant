"""Permission-aware tool registration and JSON schema generation."""

from __future__ import annotations

import inspect
import logging
from dataclasses import dataclass
from typing import Any, Callable, get_args, get_origin, get_type_hints

logger = logging.getLogger(__name__)
Risk = str
ConfirmCallback = Callable[[str], bool]


@dataclass(frozen=True)
class ToolSpec:
    function: Callable[..., Any]
    risk: Risk
    description: str


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, function: Callable[..., Any], risk: Risk = "safe") -> Callable[..., Any]:
        if risk not in {"safe", "confirm", "blocked"}:
            raise ValueError(f"Unsupported tool risk: {risk}")
        doc = inspect.getdoc(function) or function.__name__.replace("_", " ")
        self._tools[function.__name__] = ToolSpec(function, risk, doc.split("\n\n", 1)[0])
        return function

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def names(self) -> list[str]:
        return sorted(self._tools)

    def schemas(self) -> list[dict[str, Any]]:
        return [self._schema(name, spec) for name, spec in sorted(self._tools.items()) if spec.risk != "blocked"]

    def _schema(self, name: str, spec: ToolSpec) -> dict[str, Any]:
        signature = inspect.signature(spec.function)
        hints = get_type_hints(spec.function)
        properties: dict[str, Any] = {}
        required: list[str] = []
        for param_name, param in signature.parameters.items():
            if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
                continue
            properties[param_name] = {
                **self._json_type(hints.get(param_name, str)),
                "description": self._parameter_description(spec.function, param_name),
            }
            if param.default is inspect.Parameter.empty:
                required.append(param_name)
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": spec.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                },
            },
        }

    @staticmethod
    def _parameter_description(function: Callable[..., Any], name: str) -> str:
        doc = inspect.getdoc(function) or ""
        for line in doc.splitlines():
            stripped = line.strip()
            if stripped.startswith(f"{name}:"):
                return stripped[len(name) + 1 :].strip()
        return name.replace("_", " ")

    @classmethod
    def _json_type(cls, annotation: Any) -> dict[str, Any]:
        origin = get_origin(annotation)
        args = get_args(annotation)
        if origin is not None and args:
            non_none = [arg for arg in args if arg is not type(None)]
            if len(non_none) == 1:
                return cls._json_type(non_none[0])
            if origin is list:
                return {"type": "array", "items": cls._json_type(args[0])}
        mapping = {str: "string", int: "integer", float: "number", bool: "boolean"}
        if annotation in mapping:
            return {"type": mapping[annotation]}
        if annotation is list:
            return {"type": "array", "items": {"type": "string"}}
        if annotation is dict:
            return {"type": "object"}
        return {"type": "string"}

    def execute(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        confirm: ConfirmCallback | None = None,
    ) -> str:
        spec = self._tools.get(name)
        if spec is None:
            return f"Unknown tool '{name}'."
        if spec.risk == "blocked":
            return f"Safety policy blocked '{name}'; this action cannot be run."
        if spec.risk == "confirm" and (confirm is None or not confirm(name)):
            return f"Cancelled '{name}'; confirmation was not granted."
        try:
            result = spec.function(**(arguments or {}))
            return str(result)
        except Exception as exc:
            logger.exception("Tool %s failed", name)
            return f"Tool '{name}' failed: {exc}"


registry = ToolRegistry()


def tool(*, risk: Risk = "safe") -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Register a function with a required permission level."""
    def decorate(function: Callable[..., Any]) -> Callable[..., Any]:
        return registry.register(function, risk)
    return decorate

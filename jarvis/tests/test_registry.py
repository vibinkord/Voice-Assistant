from jarvis.tools.registry import ToolRegistry


def test_schema_and_permission_gate() -> None:
    registry = ToolRegistry()

    @registry.register
    def safe_action(count: int, label: str = "item") -> str:
        """Do safe work.

        Args:
            count: Number of items
            label: Item label
        """
        return f"{count}:{label}"

    @registry.register
    def confirm_action() -> str:
        return "confirmed"

    registry.register(confirm_action, risk="confirm")

    @registry.register
    def blocked_action() -> str:
        return "must never run"

    registry.register(blocked_action, risk="blocked")

    schema = next(item for item in registry.schemas() if item["function"]["name"] == "safe_action")
    assert schema["function"]["parameters"]["properties"]["count"]["type"] == "integer"
    assert schema["function"]["parameters"]["required"] == ["count"]
    assert registry.execute("safe_action", {"count": 2}) == "2:item"
    assert "confirmation" in registry.execute("confirm_action").lower()
    assert registry.execute("confirm_action", confirm=lambda _: True) == "confirmed"
    assert "blocked" in registry.execute("blocked_action").lower()

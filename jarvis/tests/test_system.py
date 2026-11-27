from jarvis.tools.system import calculate


def test_calculate_accepts_arithmetic() -> None:
    assert calculate("(47 * 83) + 1") == "The exact answer is 3,902."


def test_calculate_rejects_code_injection() -> None:
    result = calculate("__import__('os').system('whoami')")
    assert "Invalid calculation" in result
    assert "whoami" not in result

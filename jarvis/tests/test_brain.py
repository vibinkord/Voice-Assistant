import json
from dataclasses import replace
from types import SimpleNamespace

import jarvis.core.brain as brain_module
from jarvis.core.brain import AgentBrain
from jarvis.core.config import CONFIG


class FakeMemory:
    def __init__(self) -> None:
        self.saved = []

    def load_turns(self):
        return []

    def prompt_block(self, prompt):
        return ""

    def save_turns(self, turns):
        self.saved = turns


def test_routes_code_to_heavy_model_and_runs_tool_loop() -> None:
    config = replace(CONFIG, groq_api_key=None, max_steps=6)
    memory = FakeMemory()
    brain = AgentBrain(memory=memory, config=config)
    assert brain.route("Please write code to parse this file") == ("ollama", config.coding_model)
    assert brain.route("Say hello") == ("ollama", config.fast_model)

    responses = iter(
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call-1",
                        "function": {
                            "name": "calculate",
                            "arguments": '{"expression":"6 * 7"}',
                        },
                    }
                ],
            },
            {"role": "assistant", "content": "The answer is 42.", "tool_calls": []},
        ]
    )
    sent_messages = []

    def invoke(provider, model, messages):
        sent_messages.append(messages)
        return next(responses)

    brain._invoke = invoke
    result = brain.process("Calculate 6 times 7")
    assert result.display_text == "The answer is 42."
    assert result.tool_results == [("calculate", "The exact answer is 42.")]
    assert len(sent_messages) == 2
    assert memory.saved[-1] == {"role": "assistant", "content": "The answer is 42."}


def test_provider_tool_arguments_use_native_formats(monkeypatch) -> None:
    config = replace(CONFIG, groq_api_key=None)
    brain = AgentBrain(memory=FakeMemory(), config=config)
    ollama_part = SimpleNamespace(
        message=SimpleNamespace(
            content="",
            tool_calls=[
                SimpleNamespace(
                    function=SimpleNamespace(
                        name="calculate",
                        arguments='{"expression":"2 + 2"}',
                    )
                )
            ],
        )
    )
    monkeypatch.setattr(brain_module.ollama, "chat", lambda **kwargs: [ollama_part])
    ollama_answer = brain._invoke("ollama", config.fast_model, [])
    assert ollama_answer["tool_calls"][0]["function"]["arguments"] == {"expression": "2 + 2"}

    groq_call = SimpleNamespace(
        id="groq-call",
        function=SimpleNamespace(
            name="calculate",
            arguments={"expression": "2 + 2"},
        ),
    )
    groq_message = SimpleNamespace(content="", tool_calls=[groq_call])
    groq_response = SimpleNamespace(choices=[SimpleNamespace(message=groq_message)])
    groq_requests = []

    def create_groq_request(**kwargs):
        groq_requests.append(kwargs)
        return groq_response

    groq_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=create_groq_request)
        )
    )
    groq_brain = AgentBrain(memory=FakeMemory(), config=config, groq_client=groq_client)
    neutral_history = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "neutral-call",
                    "function": {
                        "name": "calculate",
                        "arguments": {"expression": "2 + 2"},
                    },
                }
            ],
        }
    ]
    groq_answer = groq_brain._invoke("groq", config.groq_model, neutral_history)
    assert groq_answer["tool_calls"][0]["function"]["arguments"] == {"expression": "2 + 2"}
    outgoing_call = groq_requests[0]["messages"][0]
    assert outgoing_call["tool_calls"][0]["function"]["arguments"] == '{"expression": "2 + 2"}'
    assert neutral_history[0]["tool_calls"][0]["function"]["arguments"] == {
        "expression": "2 + 2"
    }


def test_local_raw_json_tool_call_is_executed() -> None:
    brain = AgentBrain(memory=FakeMemory(), config=replace(CONFIG, groq_api_key=None))
    responses = iter(
        [
            {
                "role": "assistant",
                "content": 'Using the calculator: {"name":"calculate","arguments":{"expression":"6 * 7"}}',
                "tool_calls": [],
            },
            {"role": "assistant", "content": "The answer is 42.", "tool_calls": []},
        ]
    )
    brain._invoke = lambda provider, model, messages: next(responses)

    result = brain.process("Calculate 6 times 7")
    assert result.display_text == "The answer is 42."
    assert result.tool_results == [("calculate", "The exact answer is 42.")]


def test_provider_formatters_preserve_neutral_multi_step_history() -> None:
    brain = AgentBrain(memory=FakeMemory(), config=replace(CONFIG, groq_api_key=None))
    history = [
        {"role": "user", "content": "Calculate and check the result."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "calculate",
                        "arguments": {"expression": "6 * 7"},
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "tool_name": "calculate",
            "name": "calculate",
            "content": "42",
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {
                        "name": "calculate",
                        "arguments": '{"expression":"42 + 1"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_2",
            "tool_name": "calculate",
            "name": "calculate",
            "content": "43",
        },
        {"role": "assistant", "content": "The answer is 43."},
    ]

    groq_messages = brain._format_messages_for_groq(history)
    assert groq_messages[2] == {"role": "tool", "tool_call_id": "call_1", "content": "42"}
    assert "tool_name" not in groq_messages[2]
    assert groq_messages[1]["tool_calls"][0]["id"] == "call_1"
    assert groq_messages[1]["tool_calls"][0]["type"] == "function"
    assert json.loads(groq_messages[1]["tool_calls"][0]["function"]["arguments"]) == {
        "expression": "6 * 7"
    }
    assert json.loads(groq_messages[3]["tool_calls"][0]["function"]["arguments"]) == {
        "expression": "42 + 1"
    }

    ollama_messages = brain._format_messages_for_ollama(history)
    assert ollama_messages[2] == {"role": "tool", "tool_name": "calculate", "content": "42"}
    assert "tool_call_id" not in ollama_messages[2]
    assert ollama_messages[1]["tool_calls"][0]["function"]["arguments"] == {
        "expression": "6 * 7"
    }
    assert ollama_messages[3]["tool_calls"][0]["function"]["arguments"] == {
        "expression": "42 + 1"
    }
    assert history[2]["tool_call_id"] == "call_1"
    assert history[1]["tool_calls"][0]["function"]["arguments"] == {"expression": "6 * 7"}
    assert history[3]["tool_calls"][0]["function"]["arguments"] == '{"expression":"42 + 1"}'


def test_spoken_output_summarizes_structured_details() -> None:
    display = (
        "Updated the parser to handle errors cleanly.\n\n"
        "```python\nraise ValueError('bad input')\n```\n\n"
        "- Preserves the original error\n- Adds context to the message"
    )
    spoken = AgentBrain._spoken_text(display)
    assert spoken == (
        "Updated the parser to handle errors cleanly. "
        "I've printed the full details to your terminal, sir."
    )
    assert len(spoken) <= 220
    assert "ValueError" not in spoken


def test_spoken_output_caps_long_plain_answers() -> None:
    display = ("A concise opening sentence. " + "Additional details follow. " * 20).strip()
    spoken = AgentBrain._spoken_text(display)
    assert len(spoken) <= 220
    assert "I've printed the full details to your terminal, sir." in spoken
    assert len([part for part in spoken.split(". ") if part.strip()]) <= 2

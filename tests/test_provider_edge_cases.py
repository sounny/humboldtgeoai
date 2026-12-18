import json

import pytest

from humboldt_geoai.tool_registry import parse_tool_args, create_registry
from humboldt_geoai import humboldt
from humboldt_geoai import geoai_cli

def test_parse_tool_args_malformed():
    """Test that malformed JSON from a provider is handled gracefully."""
    import pytest
    with pytest.raises(ValueError, match="Invalid JSON"):
        parse_tool_args("{invalid json")
    assert parse_tool_args("") == {}
    assert parse_tool_args(None) == {}
    assert parse_tool_args("[]") == {}

def test_tool_failure_propagation():
    """Test that tool exceptions are propagated as text for the provider to see."""
    registry = create_registry()

    def failing_handler(args):
        raise ValueError("Simulated API timeout")

    registry.register_tool(
        name="flaky_tool",
        description="A tool that always fails",
        parameters={},
        handler=failing_handler
    )

    result = registry.invoke("flaky_tool", "{}")
    assert result is not None
    assert "Error running flaky_tool: Simulated API timeout" in result

def _endless_tool_call_completion(coordinates):
    """Return a fake create_completion that always asks for the same offline tool call."""
    calls = []

    def fake_create_completion(self, *, model, messages, tools):
        calls.append(len(messages))
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": f"call_{len(calls)}",
                                "type": "function",
                                "function": {
                                    "name": "convert_dd_to_dms",
                                    "arguments": json.dumps({"coordinates": coordinates}),
                                },
                            }
                        ],
                    }
                }
            ]
        }

    return fake_create_completion, calls


def test_max_steps_exhaustion_humboldt(mocker, capsys):
    """Humboldt stops after --max-steps tool rounds and still prints a final line."""
    fake, calls = _endless_tool_call_completion("48.8566, 2.3522")
    mocker.patch("humboldt_geoai.agent_harness.OpenAICompatibleClient.create_completion", fake)
    mocker.patch("humboldt_geoai.humboldt.check_and_install_dependencies")
    mocker.patch("builtins.input", side_effect=["find Paris", "exit"])
    mocker.patch("sys.argv", ["humboldt.py", "--max-steps", "2"])

    humboldt.main()

    captured = capsys.readouterr()
    assert "Completed maximum tool steps" in captured.out
    assert len(calls) == 2


def test_max_steps_exhaustion_geoai_cli(mocker, capsys):
    """geoai chat stops after --max-steps tool rounds and still prints a final line."""
    fake, calls = _endless_tool_call_completion("51.5074, -0.1278")
    mocker.patch("humboldt_geoai.agent_harness.OpenAICompatibleClient.create_completion", fake)
    mocker.patch("builtins.input", side_effect=["find London", "exit"])
    mocker.patch("sys.argv", ["geoai_cli.py", "chat", "--max-steps", "1"])

    assert geoai_cli.main() == 0

    captured = capsys.readouterr()
    assert "Completed maximum tool steps" in captured.out
    assert len(calls) == 1


def test_malformed_response_missing_choices(mocker):
    """Test that missing choices triggers a retry/failure."""
    from humboldt_geoai.llm_utils import call_llm_with_retry

    mock_client = mocker.MagicMock()
    mock_resp = mocker.MagicMock()
    # Missing choices entirely
    del mock_resp.choices

    mock_client.chat.completions.create.return_value = mock_resp

    # Should exhaust retries and fail
    with pytest.raises(ValueError, match="LLM call failed after"):
        call_llm_with_retry(mock_client, max_retries=2, model="dummy")

    assert mock_client.chat.completions.create.call_count == 2

def test_malformed_response_missing_message(mocker):
    """Test that missing message in choices triggers a retry/failure."""
    from humboldt_geoai.llm_utils import call_llm_with_retry

    mock_client = mocker.MagicMock()

    mock_choice = mocker.MagicMock()
    # Missing message in the choice
    mock_choice.message = None

    mock_resp = mocker.MagicMock()
    mock_resp.choices = [mock_choice]

    mock_client.chat.completions.create.return_value = mock_resp

    # Should exhaust retries and fail
    with pytest.raises(ValueError, match="LLM call failed after"):
        call_llm_with_retry(mock_client, max_retries=2, model="dummy")

    assert mock_client.chat.completions.create.call_count == 2

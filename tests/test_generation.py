import json
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest

from backend.config import Settings, load_settings
from backend.generation import GenerationError, GenerationResult, OllamaGenerator
from backend.generation import __main__ as cli

MODEL = "qwen2.5:3b"


def test_ollama_generation_uses_local_chat_and_returns_model():
    requests = []

    def fake_ollama(request):
        requests.append(request)
        assert request.url.host == "127.0.0.1" and request.url.port == 11434
        assert "Authorization" not in request.headers
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": MODEL}]})
        assert request.url.path == "/api/chat" and request.method == "POST"
        assert json.loads(request.content) == {
            "model": MODEL,
            "messages": [
                {"role": "system", "content": "Use the supplied evidence."},
                {"role": "user", "content": "When is the deadline?"},
            ],
            "stream": False,
            "options": {"temperature": 0.1, "num_ctx": 8192, "num_predict": 1024},
        }
        return httpx.Response(200, json={
            "model": MODEL, "done": True, "message": {"role": "assistant", "content": "The deadline is Friday."},
        })

    generator = OllamaGenerator(Settings(), transport=httpx.MockTransport(fake_ollama))
    result = generator.generate("Use the supplied evidence.", "When is the deadline?")
    assert result == GenerationResult(text="The deadline is Friday.", model=MODEL)
    assert [request.method for request in requests] == ["GET", "POST"]


def test_model_and_generation_budget_are_configurable(tmp_path: Path):
    config = tmp_path / ".env"
    config.write_text(
        "OLLAMA_MODEL=qwen2.5:7b\nOLLAMA_CONTEXT_WINDOW=12288\n"
        "OLLAMA_MAX_OUTPUT_TOKENS=1536\nOLLAMA_TIMEOUT_SECONDS=45\n",
        encoding="utf-8",
    )
    settings = load_settings(config)
    assert (settings.ollama_model, settings.ollama_context_window) == ("qwen2.5:7b", 12288)
    assert (settings.ollama_max_output_tokens, settings.ollama_timeout_seconds) == (1536, 45)


@pytest.mark.parametrize(
    ("exception", "code", "message"),
    [
        (httpx.ConnectError, "ollama_unavailable", "Start Ollama"),
        (httpx.ConnectTimeout, "ollama_timeout", "OLLAMA_TIMEOUT_SECONDS"),
        (httpx.ReadTimeout, "ollama_timeout", "OLLAMA_TIMEOUT_SECONDS"),
    ],
)
def test_connection_and_timeout_errors_are_actionable(exception, code, message):
    def fail(request):
        if exception is httpx.ReadTimeout and request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": MODEL}]})
        raise exception("transport diagnostic", request=request)

    generator = OllamaGenerator(Settings(), transport=httpx.MockTransport(fail))
    with pytest.raises(GenerationError, match=message) as error:
        generator.generate("system", "prompt")
    assert error.value.code == code


@pytest.mark.parametrize("removed_after_listing", [False, True])
def test_missing_model_gives_pull_command(removed_after_listing):
    def fake_ollama(request):
        if request.method == "GET":
            models = [{"name": MODEL}] if removed_after_listing else []
            return httpx.Response(200, json={"models": models})
        assert removed_after_listing
        return httpx.Response(404, json={"error": "model not found"})

    generator = OllamaGenerator(Settings(), transport=httpx.MockTransport(fake_ollama))
    with pytest.raises(GenerationError, match=r"ollama pull 'qwen2\.5:3b'") as error:
        generator.generate("system", "prompt")
    assert error.value.code == "model_not_downloaded"


@pytest.mark.parametrize(
    "settings",
    [Settings(llm_provider="gemini"), Settings(ollama_model="qwen2.5:3b-cloud")],
)
def test_cloud_configuration_is_rejected_before_contacting_any_server(settings):
    fake_ollama = Mock(side_effect=AssertionError("This configuration must not make requests"))
    generator = OllamaGenerator(settings, transport=httpx.MockTransport(fake_ollama))
    with pytest.raises(GenerationError):
        generator.generate("system", "private prompt")
    fake_ollama.assert_not_called()


def test_remote_alias_is_rejected_before_sending_prompts():
    def fake_ollama(request):
        assert request.method == "GET" and not request.content
        return httpx.Response(200, json={
            "models": [{"name": MODEL, "remote_host": "https://example.invalid", "remote_model": "hosted"}],
        })

    generator = OllamaGenerator(Settings(), transport=httpx.MockTransport(fake_ollama))
    with pytest.raises(GenerationError) as error:
        generator.generate("system", "private prompt")
    assert error.value.code == "local_model_required"


def test_ollama_redirect_is_not_followed():
    def fake_ollama(request):
        assert request.url.host == "127.0.0.1" and request.url.path == "/api/tags"
        return httpx.Response(307, headers={"Location": "https://example.invalid/api/tags"})

    generator = OllamaGenerator(Settings(), transport=httpx.MockTransport(fake_ollama))
    with pytest.raises(GenerationError, match="HTTP 307"):
        generator.generate("system", "private prompt")


def test_cli_prints_model_and_answer(monkeypatch, capsys):
    fake_generate = Mock(return_value=GenerationResult(text="A local answer.", model=MODEL))
    monkeypatch.setattr(cli, "generate", fake_generate)
    monkeypatch.setattr(cli.sys, "argv", ["generation", "A question", "--system", "A system prompt"])
    assert cli.main() == 0
    fake_generate.assert_called_once_with("A system prompt", "A question")
    assert capsys.readouterr().out.splitlines() == [f"Model {MODEL}", "A local answer."]

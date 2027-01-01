"""Check the Infron wizard output with the same loader and client used at runtime."""

import argparse
import json
import sys
import urllib.request
from io import BytesIO
from pathlib import Path

import pytest

from researchclaw.cli import _PROVIDER_CHOICES, cmd_init
from researchclaw.config import RCConfig
from researchclaw.llm import PROVIDER_PRESETS, create_llm_client


def test_infron_wizard_and_chat_request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    choice = next(k for k, (name, _) in _PROVIDER_CHOICES.items() if name == "infron")
    monkeypatch.setattr("builtins.input", lambda _: choice)
    monkeypatch.setattr("researchclaw.cli._prompt_opencode_install", lambda: False)
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated")
    monkeypatch.setenv("INFRON_API_KEY", "infron-test-key")

    assert cmd_init(argparse.Namespace(force=False)) == 0
    path = tmp_path / "config.arc.yaml"
    assert "infron-test-key" not in path.read_text(encoding="utf-8")
    config = RCConfig.load(path, check_paths=False)
    assert config.llm.provider == "infron"
    assert config.llm.base_url == PROVIDER_PRESETS["infron"]["base_url"]
    assert config.llm.api_key_env == "INFRON_API_KEY"
    client = create_llm_client(config)
    assert client._model_chain == ["openai/gpt-4.1-mini", "openai/gpt-4o-mini"]

    def respond(request: urllib.request.Request, timeout: int) -> BytesIO:
        assert request.full_url == "https://llm.onerouter.pro/v1/chat/completions"
        assert request.get_header("Authorization") == "Bearer infron-test-key"
        assert json.loads(request.data)["model"] == "openai/gpt-4.1-mini"
        return BytesIO(b'{"choices":[{"message":{"content":"pong"},"finish_reason":"stop"}]}')

    monkeypatch.setattr(urllib.request, "urlopen", respond)
    result = client._raw_call(
        config.llm.primary_model, [{"role": "user", "content": "ping"}], 16, 0.2, False
    )
    assert result.content == "pong"

    monkeypatch.delenv("INFRON_API_KEY")
    assert create_llm_client(config).config.api_key == ""

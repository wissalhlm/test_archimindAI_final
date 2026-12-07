"""Tests du service LLM (sans serveur : _complete est simulé). Membre 1."""
import json

import pytest

from config import settings
from src.core.exceptions import LLMOutputError
from src.services import llm_service as llm


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "LLM_CACHE", False)
    monkeypatch.setattr(settings, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(settings, "LLM_MAX_RETRIES", 2)


def fake(monkeypatch, outputs):
    calls = []

    def _complete(messages, schema):
        calls.append(messages)
        return outputs[min(len(calls) - 1, len(outputs) - 1)]

    monkeypatch.setattr(llm, "_complete", _complete)
    return calls


def test_parse_plain_json():
    assert llm._parse_json('{"a": 1}') == {"a": 1}


def test_parse_strips_fences_think_and_trailing_comma():
    raw = '<think>je réfléchis</think>\n```json\n{"a": [1, 2,], "b": "x",}\n```'
    assert llm._parse_json(raw) == {"a": [1, 2], "b": "x"}


def test_parse_extracts_json_from_chatter():
    assert llm._parse_json('Voici le JSON : {"a": 1} Bonne journée') == {"a": 1}


def test_parse_rejects_garbage():
    with pytest.raises(LLMOutputError):
        llm._parse_json("pas de json ici")


def test_inline_refs_removes_defs():
    schema = {"$defs": {"X": {"type": "string"}}, "properties": {"a": {"$ref": "#/$defs/X"}}}
    out = llm._inline_refs(schema)
    assert out == {"properties": {"a": {"type": "string"}}}


def test_retry_with_error_feedback(monkeypatch):
    calls = fake(monkeypatch, ["n'importe quoi", '{"ok": true}'])
    assert llm.generate_json("p") == {"ok": True}
    assert len(calls) == 2
    assert "invalide" in calls[1][-1]["content"]  # l'erreur est renvoyée au modèle


def test_gives_up_after_retries(monkeypatch):
    calls = fake(monkeypatch, ["rien"])
    with pytest.raises(LLMOutputError):
        llm.generate_json("p")
    assert len(calls) == 3  # 1 + 2 retries


def test_parse_callback_failure_triggers_retry(monkeypatch):
    fake(monkeypatch, ['{"n": 0}', '{"n": 5}'])

    def parse(data):
        if data["n"] < 1:
            raise ValueError("n doit être >= 1")
        return data["n"]

    assert llm.generate_structured("p", None, parse) == 5


def test_cache_avoids_second_call(monkeypatch):
    monkeypatch.setattr(settings, "LLM_CACHE", True)
    calls = fake(monkeypatch, ['{"v": 1}'])
    assert llm.generate_json("même prompt") == {"v": 1}
    assert llm.generate_json("même prompt") == {"v": 1}
    assert len(calls) == 1
    assert json.loads(next((settings.CACHE_DIR).glob("*.json")).read_text()) == {"v": 1}


# ------------------------------- Ollama natif -------------------------------- #
class _Resp:
    def __init__(self, status=200, body=None, text=""):
        self.status_code, self._body, self.text = status, body or {}, text

    def json(self):
        return self._body


def test_ollama_payload_disables_thinking_and_constrains_json(monkeypatch):
    import httpx

    monkeypatch.setattr(settings, "LLM_PROVIDER", "ollama")
    sent = {}

    def fake_post(url, json, timeout):
        sent.update(url=url, body=json)
        return _Resp(body={"message": {"content": '{"ok": true}'}, "done_reason": "stop"})

    monkeypatch.setattr(httpx, "post", fake_post)
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
    assert llm.generate_json("p", schema, system="s") == {"ok": True}
    body = sent["body"]
    assert sent["url"].endswith("/api/chat")
    assert body["think"] is False and body["stream"] is False
    assert body["format"] == schema
    assert body["options"]["temperature"] == 0 and body["options"]["num_ctx"] >= 8192
    assert [m["role"] for m in body["messages"]] == ["system", "user"]


def test_ollama_falls_back_to_thinking_field_and_free_mode(monkeypatch):
    import httpx

    monkeypatch.setattr(settings, "LLM_PROVIDER", "ollama")
    calls = []

    def fake_post(url, json, timeout):
        calls.append("format" in json)
        if len(calls) == 1:
            return _Resp(status=400, text="format not supported")
        return _Resp(body={"message": {"content": "", "thinking": '{"ok": true}'}})

    monkeypatch.setattr(httpx, "post", fake_post)
    assert llm.generate_json("p", {"type": "object"}) == {"ok": True}
    assert calls == [True, False]  # 2e appel sans `format`


def test_ollama_unknown_model_and_server_down(monkeypatch):
    import httpx

    from src.core.exceptions import LLMError

    monkeypatch.setattr(settings, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(httpx, "post", lambda *a, **k: _Resp(status=404))
    with pytest.raises(LLMError, match="introuvable"):
        llm.generate_json("p")

    def boom(*a, **k):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "post", boom)
    with pytest.raises(LLMError, match="injoignable"):
        llm.generate_json("p")

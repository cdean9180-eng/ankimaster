# Copyright: Anki Software, LLC and contributors
# License: GNU AGPL, version 3 or later; http://www.gnu.org/licenses/agpl.html

import json
from typing import Any

import pytest
import requests

from aqt import ai_explain
from aqt.ai_explain import (
    DEFAULT_MODEL,
    DEFAULT_URL,
    AiExplainConfig,
    OllamaModelMissing,
    OllamaNotRunning,
    build_prompt,
    get_config,
    render_markdown,
    set_config,
    stream_explanation,
    strip_thinking,
)


class FakeResponse:
    def __init__(self, status_code: int = 200, lines: list[dict] | None = None):
        self.status_code = status_code
        self._lines = [json.dumps(line).encode() for line in lines or []]
        self.text = ""

    def iter_lines(self):
        return iter(self._lines)

    def json(self) -> Any:
        return json.loads(self.text) if self.text else {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_get_config_uses_defaults_when_profile_has_no_settings(mw) -> None:
    conf = get_config(mw)

    assert conf == AiExplainConfig(enabled=True, url=DEFAULT_URL, model=DEFAULT_MODEL)


def test_set_config_round_trips_through_profile(mw) -> None:
    set_config(mw, AiExplainConfig(enabled=False, url="http://box:1", model="gemma3"))

    assert get_config(mw) == AiExplainConfig(
        enabled=False, url="http://box:1", model="gemma3"
    )


def test_build_prompt_includes_typed_answer_only_when_present() -> None:
    without = build_prompt("Capital of France?", "Paris", "  ")
    with_typed = build_prompt("Capital of France?", "Paris", "Lyon")

    assert "Paris" in without and "typed" not in without
    assert "The student typed this answer:\nLyon" in with_typed


def test_render_markdown_escapes_model_html() -> None:
    out = render_markdown("<img src=x onerror=alert(1)> **key** `code`\n- point")

    assert "<img" not in out
    assert "&lt;img" in out
    assert "<b>key</b>" in out
    assert "<code>code</code>" in out
    assert "• point" in out


def test_strip_thinking_removes_closed_and_unfinished_blocks() -> None:
    assert strip_thinking("<think>hmm</think>\nAnswer") == "Answer"
    assert strip_thinking("<think>still going") == ""


def test_stream_explanation_reports_growing_text(monkeypatch) -> None:
    lines = [{"response": "Hello"}, {"response": " world"}, {"done": True}]
    monkeypatch.setattr(
        ai_explain.requests, "post", lambda *a, **k: FakeResponse(lines=lines)
    )
    seen: list[str] = []

    text = stream_explanation(DEFAULT_URL, "m", "p", seen.append, lambda: False)

    assert text == "Hello world"
    assert seen == ["Hello", "Hello world"]


def test_stream_explanation_stops_when_cancelled(monkeypatch) -> None:
    lines = [{"response": "a"}, {"response": "b"}]
    monkeypatch.setattr(
        ai_explain.requests, "post", lambda *a, **k: FakeResponse(lines=lines)
    )

    text = stream_explanation(DEFAULT_URL, "m", "p", lambda _: None, lambda: True)

    assert text == ""


def test_stream_explanation_raises_not_running_when_ollama_is_closed(
    monkeypatch,
) -> None:
    def refuse(*args, **kwargs):
        raise requests.exceptions.ConnectionError()

    monkeypatch.setattr(ai_explain.requests, "post", refuse)

    with pytest.raises(OllamaNotRunning):
        stream_explanation(DEFAULT_URL, "m", "p", lambda _: None, lambda: False)


def test_stream_explanation_raises_model_missing_on_404(monkeypatch) -> None:
    monkeypatch.setattr(
        ai_explain.requests, "post", lambda *a, **k: FakeResponse(status_code=404)
    )

    with pytest.raises(OllamaModelMissing):
        stream_explanation(DEFAULT_URL, "m", "p", lambda _: None, lambda: False)

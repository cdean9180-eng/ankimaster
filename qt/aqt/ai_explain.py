# Copyright: Ankitects Pty Ltd and contributors
# License: GNU AGPL, version 3 or later; http://www.gnu.org/licenses/agpl.html

"""Explain card answers with a local AI model served by Ollama.

Nothing leaves the computer: requests go to an Ollama server, which by default
listens on localhost. The reviewer shows an "Explain with AI" button under the
answer, and streams the model's explanation into the card as it arrives.
"""

from __future__ import annotations

import html
import json
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import requests

from anki.cards import Card
from anki.utils import strip_html
from aqt.qt import *
from aqt.qt import sip
from aqt.utils import disable_help_button, tr

if TYPE_CHECKING:
    from aqt.main import AnkiQt

DEFAULT_URL = "http://localhost:11434"
DEFAULT_MODEL = "qwen3:8b"
PROFILE_KEY = "aiExplain"

SYSTEM_PROMPT = """\
You are a patient tutor helping a student review flashcards.
You are given the front and back of a flashcard. Explain why the answer is \
correct: the key idea, the reasoning or mechanism behind it, and one short tip \
to remember it. If the student typed an answer, first say whether it matches, \
and if not, what the difference is.
Be accurate and concise: at most about 150 words. Use plain text. You may use \
**bold** for key terms and short "- " bullet points. Do not repeat the card \
back to the student word for word."""


# Config
##########################################################################


@dataclass
class AiExplainConfig:
    enabled: bool = True
    url: str = DEFAULT_URL
    model: str = DEFAULT_MODEL


def get_config(mw: AnkiQt) -> AiExplainConfig:
    stored = (mw.pm.profile or {}).get(PROFILE_KEY) or {}
    return AiExplainConfig(
        enabled=bool(stored.get("enabled", True)),
        url=str(stored.get("url") or DEFAULT_URL),
        model=str(stored.get("model") or DEFAULT_MODEL),
    )


def set_config(mw: AnkiQt, conf: AiExplainConfig) -> None:
    mw.pm.profile[PROFILE_KEY] = dict(
        enabled=conf.enabled, url=conf.url, model=conf.model
    )


# Prompt
##########################################################################

_ANSWER_DIVIDER = re.compile(r"<hr[^>]*id\s*=\s*['\"]?answer['\"]?[^>]*>", re.I)
_AV_TAG = re.compile(r"\[anki:play:[^\]]*\]|\[sound:[^\]]*\]")


def _clean(text: str) -> str:
    text = _AV_TAG.sub("", text)
    text = strip_html(text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def card_texts(card: Card) -> tuple[str, str]:
    """Plain-text front and back of the card. The back has the front removed
    when the template repeats it above an <hr id=answer>."""
    question = _clean(card.question())
    answer_html = card.answer()
    parts = _ANSWER_DIVIDER.split(answer_html, maxsplit=1)
    if len(parts) == 2:
        answer_html = parts[1]
    return question, _clean(answer_html)


def build_prompt(question: str, answer: str, typed: str | None) -> str:
    prompt = f"Front of the card:\n{question}\n\nBack of the card (correct answer):\n{answer}\n"
    if typed and typed.strip():
        prompt += f"\nThe student typed this answer:\n{typed.strip()}\n"
    prompt += "\nExplain why the answer is correct."
    return prompt


# Talking to Ollama
##########################################################################


class OllamaNotRunning(Exception):
    pass


class OllamaModelMissing(Exception):
    pass


_THINK_BLOCK = re.compile(r"<think>.*?(</think>|$)", re.S)


def strip_thinking(text: str) -> str:
    "Remove <think> sections that some reasoning models put in their output."
    return _THINK_BLOCK.sub("", text).lstrip()


def _check_response(resp: requests.Response, model: str) -> None:
    if resp.status_code == 404:
        raise OllamaModelMissing(model)
    if resp.status_code >= 400:
        try:
            message = resp.json().get("error") or resp.text
        except ValueError:
            message = resp.text
        if "not found" in message and "model" in message:
            raise OllamaModelMissing(model)
        raise Exception(message.strip() or f"HTTP {resp.status_code}")


def stream_explanation(
    url: str,
    model: str,
    prompt: str,
    on_text: Callable[[str], None],
    should_stop: Callable[[], bool],
) -> str:
    """Ask Ollama for an explanation, calling on_text with the full text so far
    as it streams in. Runs on a background thread. Returns the final text."""
    payload = dict(model=model, prompt=prompt, system=SYSTEM_PROMPT, stream=True)
    try:
        resp = requests.post(
            url.rstrip("/") + "/api/generate",
            json=payload,
            stream=True,
            timeout=(5, 300),
        )
    except requests.exceptions.ConnectionError as err:
        raise OllamaNotRunning(url) from err

    with resp:
        _check_response(resp, model)
        text = ""
        for line in resp.iter_lines():
            if should_stop():
                break
            if not line:
                continue
            chunk: dict[str, Any] = json.loads(line)
            if chunk.get("error"):
                raise Exception(chunk["error"])
            piece = chunk.get("response") or ""
            if piece:
                text += piece
                on_text(text)
            if chunk.get("done"):
                break
    return text


def list_models(url: str) -> list[str]:
    try:
        resp = requests.get(url.rstrip("/") + "/api/tags", timeout=5)
    except requests.exceptions.ConnectionError as err:
        raise OllamaNotRunning(url) from err
    resp.raise_for_status()
    return sorted(m["name"] for m in resp.json().get("models", []))


def error_text(err: BaseException, conf: AiExplainConfig) -> str:
    if isinstance(err, OllamaNotRunning):
        return tr.ai_explain_not_running(url=conf.url)
    if isinstance(err, OllamaModelMissing):
        return tr.ai_explain_model_missing(model=conf.model)
    return tr.ai_explain_error(error=str(err))


# Rendering
##########################################################################


def render_markdown(text: str) -> str:
    """Turn the small subset of Markdown that models tend to emit into HTML.
    Everything is escaped first, so model output can't inject markup."""
    out = html.escape(strip_thinking(text))
    out = re.sub(r"^#{1,6}\s*(.+)$", r"<b>\1</b>", out, flags=re.M)
    out = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", out)
    out = re.sub(r"`([^`\n]+)`", r"<code>\1</code>", out)
    out = re.sub(r"^(\s*)[-*]\s+", r"\1• ", out, flags=re.M)
    return out


def placeholder_html() -> str:
    "Appended to the answer side when the explainer is enabled."
    return f"""
<div id="ai-explain" style="margin: 1.5em auto 0; max-width: 42em; text-align: center;">
  <button id="ai-explain-btn" type="button"
    onclick="pycmd('aiExplain'); return false;"
    style="font-size: 0.8em; padding: 0.35em 1em; border-radius: 999px; cursor: pointer;">
    ✨ {html.escape(tr.ai_explain_button())} <span style="opacity: 0.6;">(X)</span>
  </button>
  <div id="ai-explain-output" hidden
    style="text-align: left; margin-top: 0.8em; padding: 0.8em 1em; border-radius: 8px;
           border: 1px solid rgba(128, 128, 128, 0.4); font-size: 0.85em;
           line-height: 1.5; white-space: pre-wrap;"></div>
  <div id="ai-explain-note" hidden
    style="font-size: 0.7em; opacity: 0.6; margin-top: 0.4em;">{html.escape(tr.ai_explain_disclaimer())}</div>
</div>
"""


def update_js(body_html: str, done: bool) -> str:
    "JS that shows body_html in the explanation box on the card."
    return f"""(function () {{
  const out = document.getElementById("ai-explain-output");
  if (!out) return;
  out.innerHTML = {json.dumps(body_html)};
  out.hidden = false;
  const btn = document.getElementById("ai-explain-btn");
  if (btn) btn.hidden = true;
  const note = document.getElementById("ai-explain-note");
  if (note) note.hidden = {json.dumps(not done)};
}})();"""


# Running a request
##########################################################################


class ExplainRequest:
    """One explanation being generated. on_update is called on the main thread
    with HTML to show, and done=True once finished (or failed)."""

    UPDATE_INTERVAL = 0.1

    def __init__(
        self,
        mw: AnkiQt,
        conf: AiExplainConfig,
        prompt: str,
        on_update: Callable[[str, bool], None],
    ) -> None:
        self.mw = mw
        self.conf = conf
        self.prompt = prompt
        self.on_update = on_update
        self._stopped = threading.Event()
        self._last_update = 0.0

    def start(self) -> None:
        self.on_update(html.escape(tr.ai_explain_thinking()), False)
        self.mw.taskman.run_in_background(
            self._run, self._on_done, uses_collection=False
        )

    def cancel(self) -> None:
        self._stopped.set()

    def _send(self, body: str, done: bool) -> None:
        def update() -> None:
            if not self._stopped.is_set():
                self.on_update(body, done)

        self.mw.taskman.run_on_main(update)

    def _on_text(self, text: str) -> None:
        now = time.monotonic()
        if now - self._last_update < self.UPDATE_INTERVAL:
            return
        self._last_update = now
        body = render_markdown(text)
        # reasoning models can spend a while in <think> before answering
        self._send(body or html.escape(tr.ai_explain_thinking()), False)

    def _run(self) -> str:
        return stream_explanation(
            self.conf.url,
            self.conf.model,
            self.prompt,
            self._on_text,
            self._stopped.is_set,
        )

    def _on_done(self, fut: Any) -> None:
        if self._stopped.is_set():
            return
        try:
            text = fut.result()
        except Exception as err:
            self.on_update(html.escape(error_text(err, self.conf)), True)
            return
        self.on_update(render_markdown(text), True)


# Settings dialog
##########################################################################


class AiExplainDialog(QDialog):
    def __init__(self, mw: AnkiQt) -> None:
        super().__init__(mw)
        self.mw = mw
        self.conf = get_config(mw)
        disable_help_button(self)
        self.setWindowTitle(tr.ai_explain_settings_title())
        self.setMinimumWidth(480)

        layout = QVBoxLayout(self)
        intro = QLabel(tr.ai_explain_settings_intro(model=DEFAULT_MODEL))
        intro.setWordWrap(True)
        intro.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(intro)

        self.enabled = QCheckBox(tr.ai_explain_enabled())
        self.enabled.setChecked(self.conf.enabled)
        layout.addWidget(self.enabled)

        form = QFormLayout()
        self.url = QLineEdit(self.conf.url)
        form.addRow(tr.ai_explain_server(), self.url)
        self.model = QComboBox()
        self.model.setEditable(True)
        self.model.addItem(self.conf.model)
        self.model.setCurrentText(self.conf.model)
        form.addRow(tr.ai_explain_model(), self.model)
        layout.addLayout(form)

        row = QHBoxLayout()
        refresh = QPushButton(tr.ai_explain_refresh_models())
        qconnect(refresh.clicked, self.on_refresh)
        row.addWidget(refresh)
        self.status = QLabel()
        self.status.setWordWrap(True)
        row.addWidget(self.status, 1)
        layout.addLayout(row)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        qconnect(buttons.accepted, self.accept)
        qconnect(buttons.rejected, self.reject)
        layout.addWidget(buttons)

        self.on_refresh()

    def on_refresh(self) -> None:
        url = self.url.text().strip() or DEFAULT_URL
        self.status.setText("...")

        def on_done(fut: Any) -> None:
            if sip.isdeleted(self.status):
                # dialog closed before Ollama answered
                return
            try:
                models = fut.result()
            except Exception as err:
                conf = AiExplainConfig(url=url, model=self.model.currentText())
                self.status.setText(error_text(err, conf))
                return
            current = self.model.currentText()
            self.model.clear()
            self.model.addItems(models)
            self.model.setCurrentText(current)
            if models:
                self.status.setText(tr.ai_explain_found_models(count=len(models)))
            else:
                self.status.setText(tr.ai_explain_no_models(model=DEFAULT_MODEL))

        self.mw.taskman.run_in_background(
            lambda: list_models(url), on_done, uses_collection=False
        )

    def accept(self) -> None:
        set_config(
            self.mw,
            AiExplainConfig(
                enabled=self.enabled.isChecked(),
                url=self.url.text().strip() or DEFAULT_URL,
                model=self.model.currentText().strip() or DEFAULT_MODEL,
            ),
        )
        super().accept()


def show_settings(mw: AnkiQt) -> None:
    AiExplainDialog(mw).exec()

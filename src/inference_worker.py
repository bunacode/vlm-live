"""Runs VLM questions in a background thread so the video never waits on the model."""

import queue
import sys
import threading
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable

import cv2
import numpy as np
from PIL import Image

from src.models import VisionLanguageModel


@dataclass
class Question:
    text: str
    frame_bgr: np.ndarray
    source: str  # "typed", "preset" or "voice"
    asked_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    speech_to_text_ms: float | None = None


@dataclass
class Reply:
    question: Question
    answer: str
    latency_ms: float


class InferenceWorker:
    """Answers queued questions one at a time and reports each reply via `on_reply`."""

    def __init__(self, model: VisionLanguageModel, max_new_tokens: int,
                 on_reply: Callable[[Reply], None]):
        self.model = model
        self.max_new_tokens = max_new_tokens
        self.on_reply = on_reply
        self._questions: queue.Queue[Question | None] = queue.Queue()
        self._lock = threading.Lock()
        self._in_progress: Question | None = None
        self._last_reply: Reply | None = None
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> "InferenceWorker":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._questions.put(None)
        self._thread.join(timeout=10)

    def ask(self, question: Question) -> None:
        self._questions.put(question)

    def status(self) -> tuple[Question | None, Reply | None]:
        """The question being answered right now (if any) and the latest reply."""
        with self._lock:
            return self._in_progress, self._last_reply

    def _run(self) -> None:
        while (question := self._questions.get()) is not None:
            try:
                self._handle(question)
            except Exception:  # one failed question (model error, full disk) must not stop the worker
                print(f"\nworker: question {question.text!r} failed:", file=sys.stderr)
                traceback.print_exc()
            finally:
                with self._lock:
                    self._in_progress = None

    def _handle(self, question: Question) -> None:
        with self._lock:
            self._in_progress = question
        reply = self._answer(question)
        with self._lock:
            self._in_progress = None
            self._last_reply = reply
        self.on_reply(reply)

    def _answer(self, question: Question) -> Reply:
        image = Image.fromarray(cv2.cvtColor(question.frame_bgr, cv2.COLOR_BGR2RGB))
        result = self.model.answer(image, question.text, self.max_new_tokens)
        return Reply(question=question, answer=result.text, latency_ms=result.latency_ms)

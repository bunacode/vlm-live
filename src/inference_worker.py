"""Runs VLM questions in a background thread so the video never waits on the model."""

import gc
import queue
import sys
import threading
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable

import cv2
import numpy as np
import torch
from PIL import Image

from src.models import VisionLanguageModel


@dataclass
class Question:
    text: str
    frame_bgr: np.ndarray
    source: str  # "typed", "preset", "voice" or "web"
    asked_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    speech_to_text_ms: float | None = None


@dataclass
class Reply:
    question: Question
    answer: str
    latency_ms: float
    model_name: str  # registry key, e.g. "smolvlm-500m"
    model_id: str


@dataclass
class ModelSwitch:
    name: str
    load: Callable[[], VisionLanguageModel]


class InferenceWorker:
    """Answers queued questions one at a time and reports each reply via `on_reply`."""

    def __init__(self, model: VisionLanguageModel, max_new_tokens: int,
                 on_reply: Callable[[Reply], None]):
        self.model = model
        self.max_new_tokens = max_new_tokens
        self.on_reply = on_reply
        self._questions: queue.Queue[Question | ModelSwitch | None] = queue.Queue()
        self._model_notice: str | None = None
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

    def switch_model(self, switch: ModelSwitch) -> None:
        """Queued like a question, so the swap never happens in the middle of an answer."""
        self._questions.put(switch)

    def model_notice(self) -> str | None:
        """"loading ..." while a switch is running, or the failure of the last one."""
        with self._lock:
            return self._model_notice

    def status(self) -> tuple[Question | None, Reply | None]:
        """The question being answered right now (if any) and the latest reply."""
        with self._lock:
            return self._in_progress, self._last_reply

    def _run(self) -> None:
        while (question := self._questions.get()) is not None:
            if isinstance(question, ModelSwitch):
                self._switch(question)
                continue
            try:
                self._handle(question)
            except Exception:  # one failed question (model error, full disk) must not stop the worker
                print(f"\nworker: question {question.text!r} failed:", file=sys.stderr)
                traceback.print_exc()
            finally:
                with self._lock:
                    self._in_progress = None

    def _switch(self, switch: ModelSwitch) -> None:
        with self._lock:
            self._model_notice = f"loading {switch.name}..."
        try:
            new_model = switch.load()  # load before dropping the old one, so a failure keeps it
        except Exception:
            print(f"\nworker: loading {switch.name} failed, keeping {self.model.name}:", file=sys.stderr)
            traceback.print_exc()
            with self._lock:
                self._model_notice = f"could not load {switch.name}, still on {self.model.name}"
            return
        old_model, self.model = self.model, new_model
        del old_model
        gc.collect()
        torch.cuda.empty_cache()
        with self._lock:
            self._model_notice = None
        print(f"\nNow answering with {new_model.name}.")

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
        return Reply(question=question, answer=result.text, latency_ms=result.latency_ms,
                     model_name=self.model.name, model_id=self.model.model_id)

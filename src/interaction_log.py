"""Append-only JSONL log of live Q&A interactions, with the frame saved as JPEG.

Each line is one interaction; `frame` is relative to the log directory, so the
folder can be moved or copied as a self-contained dataset.
"""

import json
from pathlib import Path

import cv2

from src.inference_worker import Reply


class InteractionLog:
    def __init__(self, log_dir: Path, model_id: str, precision: str):
        self.log_dir = log_dir
        self.frames_dir = log_dir / "frames"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = log_dir / "interactions.jsonl"
        self.model_id = model_id
        self.precision = precision

    def record(self, reply: Reply) -> dict:
        question = reply.question
        interaction_id = question.asked_at.strftime("%Y%m%dT%H%M%S_%fZ")
        frame_path = self.frames_dir / f"{interaction_id}.jpg"
        cv2.imwrite(str(frame_path), question.frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])

        height, width = question.frame_bgr.shape[:2]
        entry = {
            "id": interaction_id,
            "timestamp": question.asked_at.isoformat(),
            "question": question.text,
            "answer": reply.answer,
            "latency_ms": round(reply.latency_ms, 1),
            "speech_to_text_ms": _round_or_none(question.speech_to_text_ms),
            "question_source": question.source,
            "frame": str(frame_path.relative_to(self.log_dir)),
            "frame_width": width,
            "frame_height": height,
            "model": self.model_id,
            "precision": self.precision,
        }
        with self.jsonl_path.open("a") as f:
            f.write(json.dumps(entry) + "\n")
        return entry


def _round_or_none(value: float | None) -> float | None:
    return None if value is None else round(value, 1)

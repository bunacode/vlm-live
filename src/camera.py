"""Background frame grabber that always holds the most recent frame."""

import threading
import time
from pathlib import Path

import cv2
import numpy as np

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class LatestFrameCamera:
    """Reads frames in a thread so the newest frame is always ready to grab.

    `source` is a webcam index ("0"), a video file (looped at its own fps),
    or a still image (repeated) for testing without a camera.
    """

    def __init__(self, source: str):
        self.source = source
        self._frame: np.ndarray | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> "LatestFrameCamera":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)

    def latest(self) -> np.ndarray | None:
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def _set_frame(self, frame: np.ndarray) -> None:
        with self._lock:
            self._frame = frame

    def _run(self) -> None:
        if Path(self.source).suffix.lower() in IMAGE_SUFFIXES:
            self._repeat_image()
        else:
            self._read_stream()

    def _repeat_image(self) -> None:
        image = cv2.imread(self.source)
        if image is None:
            raise FileNotFoundError(f"Could not read image {self.source}")
        self._set_frame(image)

    def _read_stream(self) -> None:
        is_webcam = self.source.isdigit()
        capture = cv2.VideoCapture(int(self.source) if is_webcam else self.source)
        if not capture.isOpened():
            raise RuntimeError(f"Could not open video source {self.source!r}")
        # Webcams deliver frames in real time; files must be paced to their fps.
        frame_interval = 0.0 if is_webcam else 1.0 / (capture.get(cv2.CAP_PROP_FPS) or 30.0)
        while not self._stop.is_set():
            ok, frame = capture.read()
            if not ok:
                if is_webcam:
                    time.sleep(0.01)
                else:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)  # loop the video
                continue
            self._set_frame(frame)
            if frame_interval:
                time.sleep(frame_interval)
        capture.release()

"""Push-to-talk recording (arecord), local speech-to-text (faster-whisper) and text-to-speech (pyttsx3).

Recording goes through ALSA's `arecord` CLI rather than a Python audio library,
which avoids needing the PortAudio system package.
"""

import queue
import subprocess
import threading
import time

import numpy as np
from faster_whisper import WhisperModel

SAMPLE_RATE = 16_000  # what Whisper expects, so no resampling is needed


class MicrophoneRecorder:
    def __init__(self, device: str = "default"):
        self.device = device
        self._process: subprocess.Popen | None = None
        self._chunks: list[bytes] = []
        self._reader: threading.Thread | None = None

    @property
    def is_recording(self) -> bool:
        return self._process is not None

    def start(self) -> None:
        self._chunks = []
        self._process = subprocess.Popen(
            ["arecord", "-q", "-D", self.device, "-f", "S16_LE", "-r", str(SAMPLE_RATE), "-c", "1", "-t", "raw"],
            stdout=subprocess.PIPE,
        )
        self._reader = threading.Thread(target=self._read_audio, daemon=True)
        self._reader.start()

    def stop(self) -> np.ndarray:
        """Stop recording and return mono float32 samples in [-1, 1]."""
        assert self._process is not None and self._reader is not None, "not recording"
        self._process.terminate()
        self._reader.join(timeout=2)
        self._process.wait(timeout=2)
        self._process = None
        pcm = np.frombuffer(b"".join(self._chunks), dtype=np.int16)
        return pcm.astype(np.float32) / 32768

    def _read_audio(self) -> None:
        while chunk := self._process.stdout.read(4096):
            self._chunks.append(chunk)


class SpeechToText:
    def __init__(self, model_size: str = "small", device: str = "cuda"):
        self.model = WhisperModel(model_size, device=device, compute_type="float16")
        self.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32))  # warm-up

    def transcribe(self, audio: np.ndarray) -> tuple[str, float]:
        """Returns (text, latency in ms)."""
        start = time.perf_counter()
        segments, _ = self.model.transcribe(audio, language="en", beam_size=1)
        text = " ".join(segment.text.strip() for segment in segments)  # segments is lazy: decoding happens here
        return text.strip(), (time.perf_counter() - start) * 1000


class Speaker:
    """Speaks text in its own thread; a pyttsx3 engine must stay on the thread that created it."""

    def __init__(self):
        self._texts: queue.Queue[str] = queue.Queue()
        threading.Thread(target=self._run, daemon=True).start()

    def say(self, text: str) -> None:
        self._texts.put(text)

    def _run(self) -> None:
        import pyttsx3  # imported here so the rest of the app works without espeak installed

        engine = pyttsx3.init()
        while True:
            engine.say(self._texts.get())
            engine.runAndWait()


class PushToTalk:
    """Toggle recording on and off. When recording stops, the transcript goes to `on_question` from a background thread."""

    def __init__(self, on_question, mic_device: str = "default", whisper_size: str = "small"):
        self.on_question = on_question  # called as on_question(text, speech_to_text_ms)
        self.recorder = MicrophoneRecorder(mic_device)
        self.speech_to_text = SpeechToText(whisper_size)
        self.is_transcribing = False

    @property
    def is_recording(self) -> bool:
        return self.recorder.is_recording

    def toggle(self) -> None:
        if self.is_recording:
            audio = self.recorder.stop()
            self.is_transcribing = True
            threading.Thread(target=self._transcribe, args=(audio,), daemon=True).start()
        elif not self.is_transcribing:
            self.recorder.start()

    def _transcribe(self, audio: np.ndarray) -> None:
        try:
            text, latency_ms = self.speech_to_text.transcribe(audio)
        finally:
            self.is_transcribing = False
        if text:
            self.on_question(text, latency_ms)
        else:
            print("(heard nothing, try again)")

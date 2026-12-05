"""Live webcam question answering with a small vision-language model (SmolVLM-500M by default).

Type a question in the terminal; the latest frame is answered in the background
while the video keeps playing. Keys in the video window:
    n      ask the next preset "task analysis" question
    v      start / stop recording a spoken question (with --voice)
    q/Esc  quit

Example:
    python live.py --model smolvlm-500m --precision fp16 --source 0
"""

import argparse
import sys
import textwrap
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.camera import LatestFrameCamera
from src.inference_worker import InferenceWorker, Question, Reply
from src.interaction_log import InteractionLog
from src.models import MODEL_IDS, PRECISIONS, VisionLanguageModel
from src.voice import PushToTalk, Speaker

WINDOW_NAME = "vlm-live"
PRESET_QUESTIONS = [
    "What is the person doing?",
    "What objects are on the desk?",
    "Is the person using a phone?",
    "Describe the scene in one sentence.",
]
FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE, YELLOW, GREEN = (255, 255, 255), (0, 220, 255), (120, 230, 120)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=list(MODEL_IDS), default="smolvlm-500m")
    parser.add_argument("--precision", choices=PRECISIONS, default="fp16")
    parser.add_argument("--source", default="0", help="webcam index, video file or image file")
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--no-image-splitting", action="store_true",
                        help="one 512 px view per frame instead of tiling (faster; SmolVLM and LFM only)")
    parser.add_argument("--log-dir", type=Path, default=Path("logs"))
    parser.add_argument("--voice", action="store_true", help="enable push-to-talk questions (faster-whisper)")
    parser.add_argument("--speak", action="store_true", help="read answers aloud (pyttsx3 / espeak-ng)")
    parser.add_argument("--mic", default="default", help="ALSA capture device for --voice, e.g. plughw:0,0")
    return parser.parse_args()


# --- drawing ------------------------------------------------------------------

def wrap(text: str, frame_width: int, font_scale: float) -> list[str]:
    approx_char_width = 19 * font_scale  # Hershey simplex glyphs are ~19px wide at scale 1
    return textwrap.wrap(text, width=max(20, int((frame_width - 20) / approx_char_width))) or [""]


def labelled_lines(label: str, text: str, frame_width: int, font_scale: float,
                   color: tuple[int, int, int]) -> list[tuple[str, tuple[int, int, int]]]:
    indent = " " * len(label)
    return [((label if i == 0 else indent) + line, color)
            for i, line in enumerate(wrap(text, frame_width, font_scale))]


def draw_overlay(frame: np.ndarray, in_progress: Question | None, last_reply: Reply | None,
                 model_label: str, notice: str | None, help_text: str) -> np.ndarray:
    scale, line_height = 0.6, 24
    width = frame.shape[1]
    lines: list[tuple[str, tuple[int, int, int]]] = []
    if last_reply:
        lines += labelled_lines("Q: ", last_reply.question.text, width, scale, WHITE)
        lines += labelled_lines("A: ", last_reply.answer, width, scale, GREEN)
        latency = f"answer latency {last_reply.latency_ms:.0f} ms"
        if last_reply.question.speech_to_text_ms is not None:
            latency += f" (+ speech-to-text {last_reply.question.speech_to_text_ms:.0f} ms)"
        lines.append((f"{latency}  |  {model_label}", YELLOW))
    if in_progress:
        waited = time.time() - in_progress.asked_at.timestamp()
        lines.append((f"thinking ({waited:.1f}s): {in_progress.text}"[:90], YELLOW))
    if notice:
        lines.append((notice, YELLOW))
    lines.append((help_text, WHITE))

    panel_top = frame.shape[0] - line_height * len(lines) - 10
    shaded = frame.copy()
    cv2.rectangle(shaded, (0, panel_top), (width, frame.shape[0]), (0, 0, 0), -1)
    frame = cv2.addWeighted(shaded, 0.6, frame, 0.4, 0)
    for i, (text, color) in enumerate(lines):
        y = panel_top + 20 + i * line_height
        cv2.putText(frame, text, (10, y), FONT, scale, color, 1, cv2.LINE_AA)
    return frame


# --- question sources ----------------------------------------------------------

def read_terminal_questions(on_question) -> None:
    """Blocking stdin loop; runs in its own thread."""
    print("Type a question and press Enter (Ctrl-D to stop typing).")
    for line in sys.stdin:
        if line.strip():
            on_question(line.strip())


def voice_notice(push_to_talk: PushToTalk | None) -> str | None:
    if push_to_talk is None:
        return None
    if push_to_talk.is_recording:
        return "RECORDING... press [v] to stop"
    if push_to_talk.is_transcribing:
        return "transcribing..."
    return None


def window_was_closed() -> bool:
    # The Qt backend raises instead of returning 0 once the user has closed the window.
    try:
        return cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def warm_up(model: VisionLanguageModel, max_new_tokens: int) -> None:
    """The first CUDA generate() is several times slower; pay that before the demo starts."""
    blank = Image.new("RGB", (640, 480))
    for _ in range(2):
        model.answer(blank, "Describe the image.", max_new_tokens)


def main() -> None:
    args = parse_args()
    camera = LatestFrameCamera(args.source).start()
    print(f"Loading {MODEL_IDS[args.model]} ({args.precision})...")
    model = VisionLanguageModel(args.model, args.precision, image_splitting=not args.no_image_splitting)
    log = InteractionLog(args.log_dir, model.model_id, args.precision)

    speaker = Speaker() if args.speak else None

    def on_reply(reply: Reply) -> None:
        entry = log.record(reply)
        print(f"\nQ: {reply.question.text}\nA: {reply.answer}  ({reply.latency_ms:.0f} ms, logged {entry['frame']})")
        if speaker:
            speaker.say(reply.answer)

    warm_up(model, args.max_new_tokens)
    worker = InferenceWorker(model, args.max_new_tokens, on_reply).start()

    def ask(text: str, source: str, speech_to_text_ms: float | None = None) -> None:
        frame = camera.latest()
        if frame is None:
            print("No camera frame yet, try again in a moment.")
            return
        worker.ask(Question(text=text, frame_bgr=frame, source=source, speech_to_text_ms=speech_to_text_ms))

    threading.Thread(target=read_terminal_questions, args=(lambda t: ask(t, "typed"),), daemon=True).start()

    push_to_talk = None
    if args.voice:
        print("Loading faster-whisper (small)...")
        push_to_talk = PushToTalk(lambda text, ms: ask(text, "voice", ms), mic_device=args.mic)
    help_text = "[n] next preset  " + ("[v] talk  " if push_to_talk else "") + "[q] quit  or type in the terminal"

    model_label = f"{args.model} {args.precision}" + (" no-split" if args.no_image_splitting else "")
    next_preset = 0
    window_shown = False
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    try:
        while True:
            frame = camera.latest()
            if frame is not None:
                in_progress, last_reply = worker.status()
                overlay = draw_overlay(frame, in_progress, last_reply, model_label,
                                       voice_notice(push_to_talk), help_text)
                cv2.imshow(WINDOW_NAME, overlay)
                window_shown = True
            key = cv2.waitKey(15) & 0xFF
            if key in (ord("q"), 27) or (window_shown and window_was_closed()):
                break
            if key == ord("n"):
                ask(PRESET_QUESTIONS[next_preset], "preset")
                next_preset = (next_preset + 1) % len(PRESET_QUESTIONS)
            if key == ord("v") and push_to_talk:
                push_to_talk.toggle()
    finally:
        worker.stop()
        camera.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

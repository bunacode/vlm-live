"""Live webcam question answering with a small vision-language model (SmolVLM-500M by default).

Type a question in the terminal; the latest frame is answered in the background
while the video keeps playing. Keys in the video window:
    n      ask the next preset "task analysis" question
    v      start / stop recording a spoken question (with --voice)
    q/Esc  quit

With --stream PORT there is no window: open http://127.0.0.1:PORT in a browser
(over an SSH tunnel when remote) and type questions in the box under the video.
With --voice the page also has a Talk button: click to start and stop recording on this machine's mic.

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
from src.inference_worker import InferenceWorker, ModelSwitch, Question, Reply
from src.interaction_log import InteractionLog
from src.stream import MjpegStream
from src.models import MODEL_IDS, MODELS, PRECISIONS, VisionLanguageModel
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
    parser.add_argument("--stream", type=int, metavar="PORT",
                        help="serve the video on http://127.0.0.1:PORT instead of opening a window")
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


def voice_notice(push_to_talk: PushToTalk | None, stop_hint: str) -> str | None:
    if push_to_talk is None:
        return None
    if push_to_talk.is_recording:
        return f"RECORDING... {stop_hint} to stop"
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

    def uses_splitting(name: str) -> bool:
        # --no-image-splitting only applies to models that tile; Qwen always gets its default.
        return not (args.no_image_splitting and MODELS[name].has_image_splitting)

    def model_label(name: str) -> str:
        return f"{name} {args.precision}" + ("" if uses_splitting(name) else " no-split")

    def load_model(name: str) -> VisionLanguageModel:
        print(f"Loading {MODEL_IDS[name]} ({args.precision})...")
        model = VisionLanguageModel(name, args.precision, image_splitting=uses_splitting(name))
        warm_up(model, args.max_new_tokens)
        return model

    model = load_model(args.model)
    log = InteractionLog(args.log_dir, args.precision)

    speaker = Speaker() if args.speak else None

    def on_reply(reply: Reply) -> None:
        entry = log.record(reply)
        print(f"\nQ: {reply.question.text}\nA: {reply.answer}  ({reply.latency_ms:.0f} ms, logged {entry['frame']})")
        if speaker:
            speaker.say(reply.answer)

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
    if args.stream:
        help_text = "type questions below the video or in the terminal" + (", or click Talk" if push_to_talk else "")
    else:
        help_text = "[n] next preset  " + ("[v] talk  " if push_to_talk else "") + "[q] quit  or type in the terminal"

    next_preset = 0
    window_shown = False

    def switch_model(name: str) -> None:
        worker.switch_model(ModelSwitch(name, lambda: load_model(name)))

    stream = None
    if args.stream:
        stream = MjpegStream(args.stream, on_question=lambda t: ask(t, "web"), models=list(MODELS),
                             current_model=lambda: worker.model.name, on_model=switch_model,
                              on_talk=push_to_talk.toggle if push_to_talk else None)
        print(f"Streaming on http://127.0.0.1:{args.stream}")
    else:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    try:
        while True:
            frame = camera.latest()
            if frame is not None:
                in_progress, last_reply = worker.status()
                label = model_label(last_reply.model_name) if last_reply else ""
                notice = worker.model_notice() or voice_notice(push_to_talk, "click Talk" if stream else "press [v]")
                overlay = draw_overlay(frame, in_progress, last_reply, label, notice, help_text)
                if stream:
                    stream.publish(overlay)
                else:
                    cv2.imshow(WINDOW_NAME, overlay)
                    window_shown = True
            if stream:
                time.sleep(1 / 15)
                continue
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
        if stream:
            stream.stop()
        else:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

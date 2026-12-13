"""Serve the overlay video as MJPEG over HTTP, for watching the demo from another machine."""

import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

TALK_BUTTON = '<button type="button" id="t" style="padding:10px 16px;font-size:16px">Talk</button>'

PAGE = """<!doctype html><title>vlm-live</title>
<body style="margin:0;background:#111;font:16px sans-serif">
<img src="/video" style="display:block;max-width:100%;max-height:85vh;margin:auto">
<form id="f" style="display:flex;gap:8px;max-width:900px;margin:10px auto;padding:0 8px">
<select id="m" title="model" style="padding:10px;font-size:16px">{options}</select>
<input id="q" autofocus autocomplete="off" placeholder="Ask about the current frame, press Enter"
 style="flex:1;padding:10px;font-size:16px">
<button style="padding:10px 16px;font-size:16px">Ask</button>{talk_button}</form>
<script>
f.onsubmit = e => {
  e.preventDefault();
  if (!q.value.trim()) return;
  fetch("/ask", {method: "POST", body: q.value});
  q.value = "";
};
m.onchange = () => fetch("/model", {method: "POST", body: m.value});
if (window.t) t.onclick = () => fetch("/talk", {method: "POST"});
</script></body>"""


class MjpegStream:
    def __init__(self, port: int, on_question: Callable[[str], None], models: list[str],
                 current_model: Callable[[], str], on_model: Callable[[str], None],
                 on_talk: Callable[[], None] | None = None, host: str = "127.0.0.1"):
        self._jpeg: bytes | None = None
        self._new_frame = threading.Condition()
        stream = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                text = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8").strip()
                if self.path == "/ask" and text:
                    on_question(text)
                elif self.path == "/model" and text in models:
                    on_model(text)
                elif self.path == "/talk" and on_talk:
                    on_talk()
                else:
                    self.send_error(400)
                    return
                self.send_response(204)
                self.end_headers()

            def do_GET(self):
                if self.path != "/video":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.end_headers()
                    current = current_model()
                    options = "".join(f'<option{" selected" if name == current else ""}>{name}</option>'
                                      for name in models)
                    page = PAGE.replace("{options}", options).replace("{talk_button}", TALK_BUTTON if on_talk else "")
                    self.wfile.write(page.encode())
                    return
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        jpeg = stream.wait_for_frame()
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self._server = ThreadingHTTPServer((host, port), Handler)
        self._server.daemon_threads = True
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def publish(self, frame_bgr: np.ndarray) -> None:
        ok, jpeg = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with self._new_frame:
                self._jpeg = jpeg.tobytes()
                self._new_frame.notify_all()

    def wait_for_frame(self) -> bytes:
        with self._new_frame:
            self._new_frame.wait()
            return self._jpeg

    def stop(self) -> None:
        self._server.shutdown()

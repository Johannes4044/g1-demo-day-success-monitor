"""Demo-day screen: camera video (MJPEG) and monitor events (SSE) for one browser page.

    # replay recorded episodes, no simulator and no GPU (fallback; the screen says REPLAY)
    uv run python demo/server.py replay DIR --model models/predictor.joblib
    # live simulation: see demo/README.md for the environment
    python demo/server.py live --model models/predictor.joblib [--policy MODULE:ATTR]

Then open http://localhost:8000 (from another machine: ssh -L 8000:localhost:8000 HOST).
Not part of the graded library: no tests, no strict typing. It only wires the library to a
video source and a page.
"""

from __future__ import annotations

import argparse
import dataclasses
import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from success_monitor.arm import Arm
from success_monitor.episodes import load_episode
from success_monitor.monitor import LiveMonitor
from success_monitor.predictor import SklearnPredictor
from success_monitor.scoreboard import Scoreboard

PAGE = Path(__file__).with_name("index.html")
CANVAS = (1280, 1000)  # the shape of the video area on a 16:9 screen, so nothing is letterboxed
BIG = (1280, 720)
GAP = 8
SMALL = ((CANVAS[0] - 2 * GAP) // 3, CANVAS[1] - BIG[1] - GAP)
VERDICT_PAUSE_S = 6.0


class Broadcaster:
    """The latest video frame and every event so far, for any number of browser tabs."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._jpeg = b""
        self._frame_no = 0
        self._events: list[str] = []
        self._episode_start = 0  # a tab that connects late starts at the current episode

    def frame(self, jpeg: bytes) -> None:
        with self._cond:
            self._jpeg, self._frame_no = jpeg, self._frame_no + 1
            self._cond.notify_all()

    def event(self, kind: str, **data) -> None:
        with self._cond:
            if kind == "episode":
                self._episode_start = len(self._events)
            self._events.append(json.dumps({"type": kind, **data}))
            self._cond.notify_all()

    def next_frame(self, after: int) -> tuple[int, bytes]:
        with self._cond:
            self._cond.wait_for(lambda: self._frame_no != after, timeout=5)
            return self._frame_no, self._jpeg

    def events_from(self, index: int | None) -> tuple[int, list[str]]:
        with self._cond:
            start = self._episode_start if index is None else index
            self._cond.wait_for(lambda: len(self._events) > start, timeout=5)
            return len(self._events), self._events[start:]


def serve(broadcaster: Broadcaster, host: str, port: int) -> None:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass

        def do_GET(self) -> None:
            try:
                if self.path == "/":
                    self._send(PAGE.read_bytes(), "text/html; charset=utf-8")
                elif self.path == "/video.mjpg":
                    self._video()
                elif self.path == "/events":
                    self._events()
                else:
                    self.send_error(404)
            except (BrokenPipeError, ConnectionResetError):
                pass  # the tab was closed

        def _send(self, body: bytes, content_type: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _video(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            number = -1
            while True:
                number, jpeg = broadcaster.next_frame(number)
                if jpeg:
                    head = b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n"
                    self.wfile.write(head % len(jpeg) + jpeg + b"\r\n")

        def _events(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            index = None
            while True:
                index, items = broadcaster.events_from(index)
                payload = "".join(f"data: {e}\n\n" for e in items) or ": keepalive\n\n"
                self.wfile.write(payload.encode())
                self.wfile.flush()

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"screen at http://{host}:{port}", flush=True)


def _font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for path in ("/System/Library/Fonts/Helvetica.ttc", "/usr/share/fonts/TTF/DejaVuSans.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


FONT = _font(18)


def compose(views: list[tuple[str, np.ndarray | Image.Image | None]]) -> bytes:
    """One JPEG: the first view large on top, up to three small ones below, each labelled."""
    canvas = Image.new("RGB", CANVAS, "#0b0f17")
    draw = ImageDraw.Draw(canvas)
    boxes = [(0, 0, *BIG)] + [
        (i * (SMALL[0] + GAP), BIG[1] + GAP, *SMALL) for i in range(3)
    ]
    for (label, image), (x, y, w, h) in zip(views, boxes, strict=False):
        if image is not None:
            picture = image if isinstance(image, Image.Image) else Image.fromarray(image)
            canvas.paste(ImageOps.fit(picture.convert("RGB"), (w, h)), (x, y))
        else:
            draw.rectangle((x, y, x + w - 1, y + h - 1), outline="#1f2a3d")
            draw.text((x + w // 2, y + h // 2), "no video for this view", "#8494ad", FONT, "mm")
        left, top, right, bottom = draw.textbbox((x + 14, y + 12), label, font=FONT)
        draw.rounded_rectangle((left - 8, top - 6, right + 8, bottom + 6), 6, fill="#000000")
        draw.text((x + 14, y + 12), label, "#e6edf7", FONT)
    out = io.BytesIO()
    canvas.save(out, "JPEG", quality=80)
    return out.getvalue()


def joint_trace(state: np.ndarray, arm: Arm) -> list[float]:
    """Shoulder pitch, elbow and mean hand closure of the active arm, for the side panel."""
    columns = arm.columns
    return [float(state[columns[0]]), float(state[columns[3]]), float(np.mean(state[columns[7:]]))]


def publish_frame(broadcaster: Broadcaster, monitor: LiveMonitor, arm: Arm, index: int,
                  t: float, state: np.ndarray) -> None:
    """Feed one frame to the monitor and send what the page shows about it."""
    prediction = monitor.on_frame(t, state)
    if prediction is not None:
        broadcaster.event("prediction", t=prediction.t, p=prediction.probability, raw=prediction.raw)
    if index % 3 == 0:
        broadcaster.event("joints", t=float(t), values=joint_trace(state, arm))


def publish_verdict(broadcaster: Broadcaster, monitor: LiveMonitor, board: Scoreboard,
                    success: bool, reason: str) -> Scoreboard:
    verdict = monitor.finish(success)
    board = board.record(verdict)
    broadcaster.event("verdict", **dataclasses.asdict(verdict), agrees=verdict.agrees,
                      reason=reason, scoreboard=dataclasses.asdict(board))
    return board


def run_replay(broadcaster: Broadcaster, directory: Path, predictor: SklearnPredictor) -> None:
    """Play recorded episodes at their recorded speed, forever. Video: the episode's clip."""
    board = Scoreboard()
    paths = sorted(directory.glob("*.npz"))
    if not paths:
        raise SystemExit(f"no episodes in {directory}")
    while True:
        for path in paths:
            episode = load_episode(path)
            meta = json.loads(path.with_suffix(".json").read_text())
            clip = _clip_frames(path)
            broadcaster.event("episode", mode="replay", source=path.stem, instruction=meta.get("task", ""),
                              arm=episode.arm.value, scoreboard=dataclasses.asdict(board))
            monitor = LiveMonitor(predictor, episode.arm)
            start = time.monotonic()
            for i, (t, state) in enumerate(zip(episode.times, episode.states, strict=True)):
                time.sleep(max(0.0, start + t - time.monotonic()))
                publish_frame(broadcaster, monitor, episode.arm, i, float(t), state)
                if i % 2 == 0:
                    broadcaster.frame(compose(_replay_views(clip, i / len(episode.times))))
            reason = meta.get("outcome", {}).get("reason", "")
            board = publish_verdict(broadcaster, monitor, board, episode.success, reason)
            time.sleep(VERDICT_PAUSE_S)


def _clip_frames(npz: Path) -> list[Image.Image] | None:
    """The episode's WebP clip (eval_policy.py --clips all), next to it or in ../clips."""
    for clip in (npz.with_suffix(".webp"), npz.parent.parent / "clips" / f"{npz.stem}.webp"):
        if clip.exists():
            with Image.open(clip) as animation:
                frames = []
                for k in range(animation.n_frames):
                    animation.seek(k)
                    frames.append(animation.convert("RGB").copy())
                return frames
    return None


def _replay_views(clip: list[Image.Image] | None, progress: float) -> list:
    if clip is None:
        return [("REPLAY · no clip recorded", None)]
    frame = clip[min(int(progress * len(clip)), len(clip) - 1)]
    half = frame.width // 2  # eval_policy clips: side view left, chest camera right
    return [("SIDE · external", frame.crop((0, 0, half, frame.height))),
            ("CHEST d455 · VLA input", frame.crop((half, 0, frame.width, frame.height)))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=["replay", "live"])
    parser.add_argument("data", nargs="?", type=Path, help="replay: directory of episodes")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--policy", default="vla_policy:SmolVLAPolicy", help="live: MODULE:ATTR")
    parser.add_argument("--seed", type=int, default=400000, help="live: first layout seed")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    broadcaster = Broadcaster()
    predictor = SklearnPredictor.load(args.model)
    serve(broadcaster, args.host, args.port)
    if args.mode == "replay":
        if args.data is None:
            parser.error("replay needs a directory of episodes")
        run_replay(broadcaster, args.data, predictor)
    else:
        from live import run_live  # imports the simulator: only in live mode

        run_live(broadcaster, predictor, args.policy, args.seed)


if __name__ == "__main__":
    main()

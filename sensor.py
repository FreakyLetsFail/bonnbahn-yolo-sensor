"""BonnBahn YOLO sensor. Local by default. Camera timestamps are UTC receive times."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import logging
import math
import os
from pathlib import Path
import sys
import threading
import time

os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")
import cv2
import numpy as np
from events import Triggers
from modelsync import sync
from outbox import Outbox
from passage import Passages


class Detector:
    def __init__(self, path):
        import torch

        torch.set_num_threads(2)
        from ultralytics import YOLO

        self.yolo = YOLO(str(path), task="detect")
        self.classes = [n for n, label in self.yolo.names.items() if label == "train"]
        if len(self.classes) != 1:
            raise ValueError("Klasse train fehlt")
        self(np.zeros((358, 680, 3), dtype=np.uint8))

    def __call__(self, frame):
        result = self.yolo.predict(
            frame,
            classes=self.classes,
            imgsz=640,
            conf=0.4,
            device="cpu",
            verbose=False,
        )[0]
        boxes = result.boxes.xyxy.round().int().tolist()
        return (boxes[0] if len(boxes) == 1 else None), len(boxes) > 1


def pilot(directory, barriers):
    # Explicit, trusted local pilot installation only, never downloaded by this client.
    required = [
        "kind.py",
        "occupancy.py",
        "model.py",
        "kind.npz",
        "presence.npz",
        "yolo26n.pt",
    ]
    if barriers:
        required += ["crossing.py", "night_gate.py"]
    if not all((directory / f).is_file() for f in required):
        raise ValueError("Unvollständiges Pilotpaket")
    import torch

    torch.set_num_threads(2)
    sys.path.insert(0, str(directory.resolve()))
    try:
        from kind import Kind
        from occupancy import Presence

        crossing = None
        if barriers:
            from crossing import Crossing

            crossing = Crossing()
        tracker = Passages(
            kind=Kind(), presence=Presence(crossing.encoder if crossing else None)
        )
        return tracker, crossing
    finally:
        sys.path.pop(0)


def frames(capture, start):
    fps = capture.get(cv2.CAP_PROP_FPS)
    if start is not None and (not math.isfinite(fps) or fps <= 0):
        raise ValueError("Video mit konstanter Bildrate erforderlich")
    i = 0
    while True:
        ok, im = capture.read()
        if not ok:
            if not i or start is None:
                raise RuntimeError("Kamerabild fehlt oder Stream abgebrochen")
            return
        yield im, time.time() if start is None else start + i / fps
        i += 1


class LiveFrames:
    """Drain live streams independently. Never process an ever-growing frame backlog."""

    def __init__(self, source):
        self.source = source
        self.condition = threading.Condition()
        self.stopped = False
        self.latest = None
        self.thread = threading.Thread(target=self.read, daemon=True)
        self.thread.start()

    def read(self):
        capture = None
        try:
            capture = cv2.VideoCapture(self.source)
            while not self.stopped:
                ok, im = capture.read()
                if not ok:
                    break
                with self.condition:
                    self.latest = (im, time.time())
                    self.condition.notify()
        finally:
            with self.condition:
                self.stopped = True
                self.condition.notify()
            if capture is not None:
                capture.release()

    def __iter__(self):
        while True:
            with self.condition:
                self.condition.wait_for(
                    lambda: self.stopped or self.latest is not None, timeout=30
                )
                if self.latest is None:
                    raise RuntimeError("Kein Kamerabild, Sensor neu starten")
                result, self.latest = self.latest, None
            yield result

    def close(self):
        self.stopped = True
        self.thread.join(timeout=2)


def observe_crossing(crossing, image, t):
    # Reject badly obscured views before evaluating a site-specific head.
    corners = cv2.goodFeaturesToTrack(
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 40, 0.02, 9
    )
    if corners is None or len(corners) < 12:
        crossing.reset()
        return dict(valid=False, barrier="unknown")
    return crossing.update(image, t)


def options():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--snapshot", action="store_true", help="HTTPS-JPEG aus CAMERA_URL, max. 1 Hz"
    )
    source.add_argument("--camera", type=int, help="Lokale Kamera, z. B. 0")
    source.add_argument(
        "--stream", action="store_true", help="RTSP-Adresse aus CAMERA_URL"
    )
    source.add_argument("--video", type=Path)
    source.add_argument("--check-model", action="store_true")
    p.add_argument("--start", type=datetime.fromisoformat)
    p.add_argument("--profile", choices=["track", "fixed"], default="track")
    p.add_argument(
        "--trains-only", action="store_true", help="Profil fixed ohne Schrankenlogik"
    )
    p.add_argument("--pilot-dir", type=Path)
    p.add_argument("--barriers", action="store_true")
    p.add_argument("--config", type=Path, default=Path("sensor.toml"))
    p.add_argument("--state", type=Path, default=Path("state"))
    p.add_argument(
        "--offline", action="store_true", help="Nur bereits geladene Modelle verwenden"
    )
    p.add_argument(
        "--preview",
        action="store_true",
        help="Experimentelle Nachtgewichte lokal testen",
    )
    p.add_argument("--send", action="store_true")
    a = p.parse_args()
    if a.video and (not a.video.is_file() or a.start is None or a.start.tzinfo is None):
        p.error("--video benötigt eine Datei und --start mit Zeitzone")
    if a.start and not a.video:
        p.error("--start nur für Videodateien")
    if a.preview and (a.send or a.profile != "fixed" or a.trains_only):
        p.error(
            "--preview erfordert --profile fixed ohne --send und ohne --trains-only"
        )
    if a.send and (a.video or a.check_model or a.offline):
        p.error("--send nur im Online-Kamerabetrieb")
    if a.profile == "fixed" and (a.pilot_dir or a.barriers):
        p.error("Das Profil fixed enthält die Schrankenlogik bereits")
    if a.trains_only and a.profile != "fixed":
        p.error("--trains-only benötigt --profile fixed")
    if a.barriers and not a.pilot_dir:
        p.error("--barriers benötigt --pilot-dir")
    if a.snapshot and not os.getenv("CAMERA_URL", "").startswith("https://"):
        p.error("CAMERA_URL als HTTPS-Adresse setzen")
    if a.stream and not os.getenv("CAMERA_URL", "").startswith(("rtsp://", "rtsps://")):
        p.error("CAMERA_URL als RTSP-Adresse setzen")
    return a


MODEL_POLL_SECONDS = 3600


def run(a):
    os.umask(0o077)
    a.state.mkdir(exist_ok=True, parents=True, mode=0o700)
    cache = a.state / "detectors"
    cache.mkdir(mode=0o700, exist_ok=True)
    calibrated = a.profile == "fixed"
    if calibrated:
        from fixed import view, profile

    def factory(path, heads=None):
        detector = Detector(path)
        if calibrated:
            return detector, *profile(detector, heads, a.trains_only)
        return detector, None, None

    revision, (detector, tracker, crossing) = sync(
        cache, factory, offline=a.offline, fixed=calibrated, preview=a.preview
    )
    logging.info(
        "Profil %s%s r%d bereit", a.profile, " preview" if a.preview else "", revision
    )
    if a.check_model:
        return
    triggers = Triggers(a.config)
    if not calibrated:
        tracker, crossing = (
            pilot(a.pilot_dir, a.barriers) if a.pilot_dir else (Passages(), None)
        )
    sequence = None
    if calibrated:
        from fixed.sequence import Sequence

        sequence = Sequence(video=bool(a.video))
    out = None
    if a.send:
        if triggers.crossing == "demo":
            raise ValueError("Übergangs-ID konfigurieren")
        out = Outbox(
            a.state,
            os.environ["SENSOR_ENDPOINT"],
            os.environ["SENSOR_API_KEY"],
            triggers.crossing,
        )
        out.thread.start()
    source = (
        str(a.video.resolve())
        if a.video
        else os.environ["CAMERA_URL"]
        if a.stream
        else a.camera
    )
    if a.snapshot:
        from snapshots import snapshots

        capture = snapshots(os.environ["CAMERA_URL"])
    else:
        capture = cv2.VideoCapture(source) if a.video else LiveFrames(source)

    def emit(rows):
        for stamp, end, status in rows:
            if end:
                logging.info(
                    "Bildrichtung %s, Ende %s", end["direction_image"], end["reason"]
                )
            for event in triggers.update(stamp, end, status):
                if out:
                    out.add(event)
                print(event.encode().decode(), flush=True)

    pool = ThreadPoolExecutor(max_workers=1)
    job = None
    check = time.monotonic() + MODEL_POLL_SECONDS
    try:
        for image, t in frames(capture, a.start.timestamp()) if a.video else capture:
            if calibrated:
                image = view(image)
            if a.pilot_dir and image.shape != (358, 680, 3):
                raise ValueError("Kalibrierter Pilot-Ausschnitt erforderlich")
            if (
                not a.offline
                and not a.video
                and job is None
                and time.monotonic() >= check
            ):
                job = pool.submit(
                    sync, cache, factory, revision, fixed=calibrated, preview=a.preview
                )
                check = time.monotonic() + MODEL_POLL_SECONDS
            if job and job.done() and tracker.first is None:
                try:
                    change = job.result()
                    if change:
                        revision, (detector, new_tracker, new_crossing) = change
                        if calibrated:
                            emit(sequence.flush())
                            sequence = Sequence()
                            tracker, crossing = new_tracker, new_crossing
                        else:
                            tracker.reset()
                        logging.info("Detektor r%d aktiviert", revision)
                except Exception as exc:
                    logging.warning("Update übersprungen (%s)", type(exc).__name__)
                job = None
            box, multiple = detector(image)
            result = tracker.update(image, t, box, multiple=multiple)
            status = observe_crossing(crossing, image, t) if crossing else None
            end = result["ended"]
            emit(
                sequence.update(image, t, end, status)
                if sequence
                else [(t, end, status)]
            )
    finally:
        if sequence:
            emit(sequence.flush())
        pool.shutdown(wait=False, cancel_futures=True)
        if out:
            out.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        run(options())
    except KeyboardInterrupt:
        pass

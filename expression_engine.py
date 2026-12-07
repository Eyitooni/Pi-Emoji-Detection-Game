"""
expression_engine.py  (v2, 60 FPS pipeline)
Camera capture, face detection and facial-expression analysis for
Raspberry Pi 5 + Camera Module 3.

Why this version is faster
  The old version did everything in one loop, so the video could never run
  faster than the face analysis (roughly 20-30 fps on a Pi). Now there are
  two independent threads:

  1. CAPTURE thread  - runs at camera speed (60 fps). It grabs a frame,
     draws the face boxes from the latest analysis result, and publishes
     the frame (and a JPEG for the web page).
  2. ANALYSIS thread - runs as fast as the CPU allows (typically 25-40 fps)
     on a small 640x360 copy of the picture. The camera's ISP produces that
     small copy for free (the "lores" stream), so there is no resize cost.

  Other speed settings
  * The camera is forced to 60 fps (FrameDurationLimits) and to the sensor
    mode that supports it. Camera Module 3 modes: 1536x864 up to 120 fps,
    2304x1296 up to 56 fps, 4608x2592 up to 14 fps.
  * JPEG encoding only happens while a browser is watching the video.
  * The default picture is 960x540, which encodes quickly.
"""

import os
import threading
import time
import urllib.request
from datetime import datetime

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "face_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

EXPRESSIONS = ["happy", "surprised", "sad", "angry", "disgust", "neutral"]

COLORS_HEX = {
    "happy": "#E3A008",
    "surprised": "#7A5AF8",
    "sad": "#2F7FC1",
    "angry": "#D64545",
    "disgust": "#3E9B64",
    "neutral": "#8693A1",
}


def hex_to_bgr(h):
    h = h.lstrip("#")
    return (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))


COLORS_BGR = {k: hex_to_bgr(v) for k, v in COLORS_HEX.items()}


def ensure_model():
    """Download the MediaPipe face model once (about 4 MB)."""
    if os.path.exists(MODEL_PATH):
        return MODEL_PATH
    os.makedirs(MODEL_DIR, exist_ok=True)
    print("Downloading face model (one time only)...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


# --------------------------------------------------------------------------
# Expression scoring
# --------------------------------------------------------------------------
def _avg(bs, *names):
    return sum(bs.get(n, 0.0) for n in names) / len(names)


def _clip(v):
    return max(0.0, min(1.0, v))


def score_expressions(bs):
    """Map MediaPipe blendshape scores (0..1) to six expression scores (0..1)."""
    smile = _avg(bs, "mouthSmileLeft", "mouthSmileRight")
    cheek = _avg(bs, "cheekSquintLeft", "cheekSquintRight")
    frown = _avg(bs, "mouthFrownLeft", "mouthFrownRight")
    brow_down = _avg(bs, "browDownLeft", "browDownRight")
    brow_inner = bs.get("browInnerUp", 0.0)
    brow_outer = _avg(bs, "browOuterUpLeft", "browOuterUpRight")
    jaw = bs.get("jawOpen", 0.0)
    eye_wide = _avg(bs, "eyeWideLeft", "eyeWideRight")
    squint = _avg(bs, "eyeSquintLeft", "eyeSquintRight")
    sneer = _avg(bs, "noseSneerLeft", "noseSneerRight")
    up_lip = _avg(bs, "mouthUpperUpLeft", "mouthUpperUpRight")
    press = _avg(bs, "mouthPressLeft", "mouthPressRight")
    shrug = bs.get("mouthShrugLower", 0.0)

    scores = {
        "happy": _clip(smile * 1.7 + cheek * 0.3),
        "surprised": _clip(0.45 * jaw + 0.45 * eye_wide + 0.5 * max(brow_outer, brow_inner) - 0.5 * smile),
        "sad": _clip(frown * 1.3 + brow_inner * 0.45 + shrug * 0.3 - smile),
        "angry": _clip(brow_down * 1.2 + squint * 0.35 + press * 0.4 - smile * 0.5),
        "disgust": _clip(sneer * 1.4 + up_lip * 0.6 - smile * 0.3),
    }
    scores["neutral"] = _clip(1.0 - max(scores.values()) * 2.2)  # wins when nothing is clearly active
    return scores


def extract_features(bs):
    """Simple 0..1 face-movement features, used by the emoji game."""
    g = bs.get
    bl, br = g("eyeBlinkLeft", 0.0), g("eyeBlinkRight", 0.0)
    ol, orr = g("browOuterUpLeft", 0.0), g("browOuterUpRight", 0.0)
    return {
        "smile": _avg(bs, "mouthSmileLeft", "mouthSmileRight"),
        "frown": _avg(bs, "mouthFrownLeft", "mouthFrownRight"),
        "brow_down": _avg(bs, "browDownLeft", "browDownRight"),
        "brow_inner": g("browInnerUp", 0.0),
        "brow_up": max(g("browInnerUp", 0.0), (ol + orr) / 2),
        "brow_asym": abs(ol - orr),          # one eyebrow higher than the other
        "jaw": g("jawOpen", 0.0),
        "eye_wide": _avg(bs, "eyeWideLeft", "eyeWideRight"),
        "squint": _avg(bs, "eyeSquintLeft", "eyeSquintRight"),
        "sneer": _avg(bs, "noseSneerLeft", "noseSneerRight"),
        "pucker": g("mouthPucker", 0.0),
        "funnel": g("mouthFunnel", 0.0),
        "tongue": g("tongueOut", 0.0),
        "cheek_puff": g("cheekPuff", 0.0),
        "press": _avg(bs, "mouthPressLeft", "mouthPressRight"),
        "wink": abs(bl - br),                # one eye closed, the other open
        "blink": (bl + br) / 2,
    }


# --------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------
class ExpressionEngine:
    def __init__(self, size=(960, 540), analysis_size=(640, 360), fps=60,
                 mirror=True, max_faces=4, snapshot_dir=None, smoothing=0.35):
        """
        size           picture size shown to the user (smaller = faster)
        analysis_size  size the face analysis sees. Keep the width a multiple of 64.
        fps            requested camera frame rate
        max_faces      how many faces to track (the game uses 2)
        """
        self.size = tuple(size)
        self.analysis_size = tuple(analysis_size)
        self.fps = fps
        self.mirror = mirror
        self.max_faces = max_faces
        self.smoothing = smoothing
        self.snapshot_dir = snapshot_dir or os.path.join(BASE_DIR, "snapshots")

        # Optional hook: overlay_fn(frame, faces) draws on each frame instead of
        # the default expression boxes. The game uses this.
        self.overlay_fn = None
        # The web server raises this while a browser is watching /video.
        self.jpeg_clients = 0

        self.running = False
        self._threads = []
        self._landmarker = None
        self._grab = None
        self._close_cam = None
        self._error = None

        self._cond = threading.Condition()
        self._seq = 0
        self._jpeg = None
        self._frame = None

        self._an_cond = threading.Condition()
        self._an_frame = None
        self._an_id = 0

        self._faces = []
        self._primary = None
        self._state = self._empty_state()
        self._smooth = {}
        self._fsmooth = {}
        self._session = {e: 0.0 for e in EXPRESSIONS}
        self._fps = 0.0
        self._afps = 0.0

    # ---- lifecycle -------------------------------------------------------
    def start(self):
        if self.running:
            return
        self._open_camera()
        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=ensure_model()),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=self.max_faces,
            output_face_blendshapes=True,
            min_face_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self.running = True
        self._threads = [
            threading.Thread(target=self._capture_loop, daemon=True),
            threading.Thread(target=self._analysis_loop, daemon=True),
        ]
        for t in self._threads:
            t.start()

    def stop(self):
        self.running = False
        with self._an_cond:
            self._an_cond.notify_all()
        for t in self._threads:
            t.join(timeout=3)
        if self._close_cam:
            try:
                self._close_cam()
            except Exception:
                pass
        if self._landmarker:
            self._landmarker.close()

    # ---- camera ----------------------------------------------------------
    def _open_camera(self):
        try:
            from picamera2 import Picamera2
            from libcamera import controls
        except ImportError:
            print("Picamera2 not found, falling back to a USB webcam.")
            return self._open_usb()

        cam = Picamera2()
        frame_us = int(1_000_000 / self.fps)
        # 1536x864 is the Camera Module 3 mode that can reach 60+ fps.
        sensor = (1536, 864) if self.fps > 56 else (2304, 1296)
        cfg = cam.create_video_configuration(
            main={"size": self.size, "format": "RGB888"},
            lores={"size": self.analysis_size, "format": "YUV420"},
            raw={"size": sensor},
            controls={"FrameDurationLimits": (frame_us, frame_us)},
            buffer_count=6,
        )
        cam.configure(cfg)
        cam.start()
        try:
            cam.set_controls({"AfMode": controls.AfModeEnum.Continuous})
        except Exception:
            pass
        try:
            print("Sensor mode: %s, requested %d fps" %
                  (cam.camera_configuration()["raw"]["size"], self.fps))
        except Exception:
            pass

        def grab():
            req = cam.capture_request()
            try:
                # Picamera2's "RGB888" is stored as B,G,R, which is what OpenCV wants.
                main = req.make_array("main")[:, :, :3].copy()
                yuv = req.make_array("lores")
            finally:
                req.release()
            return main, cv2.cvtColor(yuv, cv2.COLOR_YUV420p2RGB)

        def close():
            cam.stop()
            cam.close()

        self._grab, self._close_cam = grab, close
        print("Camera: Raspberry Pi Camera (Picamera2)")

    def _open_usb(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise RuntimeError("No camera found. Check the ribbon cable and run: rpicam-hello")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
        cap.set(cv2.CAP_PROP_FPS, self.fps)

        def grab():
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Camera read failed")
            frame = cv2.resize(frame, self.size)
            small = cv2.resize(frame, self.analysis_size)
            return frame, cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

        self._grab, self._close_cam = grab, cap.release
        print("Camera: USB webcam (OpenCV)")

    # ---- thread 1: capture + display (camera speed) ----------------------
    def _capture_loop(self):
        last = time.monotonic()
        while self.running:
            try:
                main, rgb = self._grab()
                self._error = None
            except Exception as exc:  # camera unplugged etc.
                self._error = str(exc)
                time.sleep(0.2)
                continue

            if self.mirror:
                main = cv2.flip(main, 1)
                rgb = cv2.flip(rgb, 1)

            with self._an_cond:                 # hand the small picture to analysis
                self._an_frame = rgb
                self._an_id += 1
                self._an_cond.notify()

            overlay = self.overlay_fn or self._default_overlay
            overlay(main, self._faces)          # boxes from the latest analysis

            jpeg = None
            if self.jpeg_clients > 0:
                ok, buf = cv2.imencode(".jpg", main, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok:
                    jpeg = buf.tobytes()

            now = time.monotonic()
            dt = now - last
            last = now
            if dt > 0:
                inst = 1.0 / dt
                self._fps = inst if not self._fps else 0.95 * self._fps + 0.05 * inst

            with self._cond:
                self._frame = main
                if jpeg is not None:
                    self._jpeg = jpeg
                self._seq += 1
                self._cond.notify_all()

    # ---- thread 2: face analysis (as fast as the CPU allows) -------------
    def _analysis_loop(self):
        t_start = time.monotonic()
        last_id, last_ts, last_t = -1, -1, t_start
        while self.running:
            with self._an_cond:
                self._an_cond.wait_for(
                    lambda: self._an_id != last_id or not self.running, timeout=0.5)
                if not self.running or self._an_id == last_id:
                    continue
                last_id = self._an_id
                rgb = self._an_frame

            now = time.monotonic()
            ts = max(int((now - t_start) * 1000), last_ts + 1)
            last_ts = ts
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = self._landmarker.detect_for_video(mp_img, ts)

            dt = now - last_t
            last_t = now
            if 0 < dt < 1:
                inst = 1.0 / dt
                self._afps = inst if not self._afps else 0.9 * self._afps + 0.1 * inst

            faces = self._analyse(result)
            primary = self._primary_index(faces)
            if primary is not None and 0 < dt < 1:
                self._session[faces[primary]["expression"]] += dt

            self._faces = faces
            self._primary = primary
            self._state = {
                "face_count": len(faces),
                "primary": primary,
                "faces": faces,
                "session": self._session_percent(),
                "time": time.time(),
            }

    def _analyse(self, result):
        W, H = self.size
        raw_faces = []
        for i, lms in enumerate(result.face_landmarks or []):
            xs = [p.x for p in lms]
            ys = [p.y for p in lms]
            bs = {c.category_name: c.score for c in result.face_blendshapes[i]}
            raw_faces.append({
                "box": (min(xs), min(ys), max(xs), max(ys)),
                "nose_x": lms[1].x,
                "scores": score_expressions(bs),
                "features": extract_features(bs),
                "blink": _avg(bs, "eyeBlinkLeft", "eyeBlinkRight"),
                "jaw": bs.get("jawOpen", 0.0),
            })

        # Left-to-right order keeps each person's smoothing slot stable.
        raw_faces.sort(key=lambda f: f["box"][0] + f["box"][2])
        self._smooth = {k: v for k, v in self._smooth.items() if k < len(raw_faces)}
        self._fsmooth = {k: v for k, v in self._fsmooth.items() if k < len(raw_faces)}

        faces = []
        a = self.smoothing
        for i, f in enumerate(raw_faces):
            prev = self._smooth.get(i, f["scores"])
            sm = {e: prev[e] + a * (f["scores"][e] - prev[e]) for e in EXPRESSIONS}
            self._smooth[i] = sm

            fprev = self._fsmooth.get(i, f["features"])
            fsm = {k: fprev[k] + 0.5 * (f["features"][k] - fprev[k]) for k in f["features"]}
            self._fsmooth[i] = fsm

            total = sum(sm.values()) or 1.0
            pct = {e: round(sm[e] / total, 3) for e in EXPRESSIONS}
            dominant = max(sm, key=sm.get)

            x0, y0, x1, y1 = f["box"]
            ratio = (f["nose_x"] - x0) / max(x1 - x0, 1e-6)
            gaze = "Looking left" if ratio < 0.40 else "Looking right" if ratio > 0.60 else "Facing camera"

            px, py = (x1 - x0) * 0.06, (y1 - y0) * 0.10
            bx0, by0 = max(0.0, x0 - px), max(0.0, y0 - py)
            bx1, by1 = min(1.0, x1 + px), min(1.0, y1 + py)

            faces.append({
                "id": i,
                "expression": dominant,
                "confidence": pct[dominant],
                "scores": pct,
                "features": {k: round(v, 3) for k, v in fsm.items()},
                "eyes": "Closed" if f["blink"] > 0.5 else "Open",
                "mouth": "Open" if f["jaw"] > 0.25 else "Closed",
                "gaze": gaze,
                "cx": round((x0 + x1) / 2, 3),
                "nbox": (bx0, by0, bx1, by1),     # 0..1, scales to any picture size
                "box": [int(bx0 * W), int(by0 * H), int((bx1 - bx0) * W), int((by1 - by0) * H)],
            })
        return faces

    @staticmethod
    def _primary_index(faces):
        if not faces:
            return None
        return max(range(len(faces)), key=lambda i: faces[i]["box"][2] * faces[i]["box"][3])

    def _session_percent(self):
        total = sum(self._session.values())
        if total <= 0:
            return {e: 0.0 for e in EXPRESSIONS}
        return {e: round(v / total, 3) for e, v in self._session.items()}

    # ---- default drawing -------------------------------------------------
    def _default_overlay(self, frame, faces):
        H, W = frame.shape[:2]
        for i, f in enumerate(faces):
            x0, y0, x1, y1 = f["nbox"]
            x, y, w, h = int(x0 * W), int(y0 * H), int((x1 - x0) * W), int((y1 - y0) * H)
            color = COLORS_BGR[f["expression"]]
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 3 if i == self._primary else 2)

            label = "%s %d%%" % (f["expression"].capitalize(), round(f["confidence"] * 100))
            font = cv2.FONT_HERSHEY_SIMPLEX
            (tw, th), base = cv2.getTextSize(label, font, 0.7, 2)
            ly = y - 8 if y - th - base - 8 > 0 else y + h + th + 8
            cv2.rectangle(frame, (x, ly - th - 6), (x + tw + 12, ly + base), color, -1)
            cv2.putText(frame, label, (x + 6, ly - 2), font, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

    # ---- shared output ---------------------------------------------------
    @staticmethod
    def _empty_state():
        return {
            "face_count": 0, "primary": None, "faces": [],
            "session": {e: 0.0 for e in EXPRESSIONS}, "time": time.time(),
        }

    def get_state(self):
        s = dict(self._state)
        s["fps"] = round(self._fps, 1)              # camera / display speed
        s["analysis_fps"] = round(self._afps, 1)    # face analysis speed
        s["error"] = self._error
        return s

    @property
    def frame_seq(self):
        return self._seq

    def get_frame(self):
        """Latest annotated BGR frame (numpy array). Treat as read-only."""
        with self._cond:
            return self._frame

    def wait_jpeg(self, last_seq, timeout=2.0):
        """Block until a newer frame exists. Returns (seq, jpeg_bytes)."""
        with self._cond:
            self._cond.wait_for(lambda: self._seq != last_seq, timeout)
            return self._seq, self._jpeg

    def reset_session(self):
        self._session = {e: 0.0 for e in EXPRESSIONS}

    def save_snapshot(self):
        frame = self.get_frame()
        if frame is None:
            return None
        os.makedirs(self.snapshot_dir, exist_ok=True)
        path = os.path.join(
            self.snapshot_dir, datetime.now().strftime("face_%Y%m%d_%H%M%S.jpg"))
        cv2.imwrite(path, frame)
        return path

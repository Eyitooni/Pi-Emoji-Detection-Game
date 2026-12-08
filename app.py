import os
import cv2
import time
import threading
import random
import numpy as np
from flask import Flask, Response, jsonify, request, render_template

# Raspberry Pi camera support. If unavailable, CAMERA_SOURCE=0 uses a USB webcam.
USE_PICAMERA2 = os.environ.get("CAMERA_SOURCE", "picamera2") == "picamera2"
try:
    if USE_PICAMERA2:
        from picamera2 import Picamera2
except Exception:
    USE_PICAMERA2 = False

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "face_landmarker.task")

app = Flask(__name__)

EMOJIS = [
    {"emoji": "😄", "name": "Big Smile", "features": {"smile": .95, "mouth_open": .15, "brow_up": .10, "frown": 0, "wide_eyes": .15, "pucker": 0}},
    {"emoji": "😮", "name": "Surprised", "features": {"smile": 0, "mouth_open": .95, "brow_up": .85, "frown": 0, "wide_eyes": .85, "pucker": 0}},
    {"emoji": "😢", "name": "Sad Face", "features": {"smile": 0, "mouth_open": .05, "brow_up": .65, "frown": .85, "wide_eyes": .05, "pucker": 0}},
    {"emoji": "😠", "name": "Angry Face", "features": {"smile": 0, "mouth_open": .15, "brow_up": 0, "frown": .15, "wide_eyes": .05, "pucker": 0}},
    {"emoji": "😗", "name": "Kissy Face", "features": {"smile": 0, "mouth_open": .10, "brow_up": .05, "frown": 0, "wide_eyes": .10, "pucker": .95}},
    {"emoji": "😆", "name": "Laughing", "features": {"smile": .90, "mouth_open": .80, "brow_up": .10, "frown": 0, "wide_eyes": .05, "pucker": 0}},
    {"emoji": "🤨", "name": "Raised Brow", "features": {"smile": .05, "mouth_open": .05, "brow_up": .90, "frown": 0, "wide_eyes": .45, "pucker": 0}},
    {"emoji": "😬", "name": "Grimace", "features": {"smile": .30, "mouth_open": .10, "brow_up": .10, "frown": .10, "wide_eyes": .25, "pucker": 0}},
]

FEATURES = ["smile", "mouth_open", "brow_up", "frown", "wide_eyes", "pucker"]

state_lock = threading.Lock()
camera_lock = threading.Lock()
latest_jpeg = None
latest_state = {
    "camera": "starting", "faces": 0, "players": ["Player 1", "Player 2"],
    "mode": "idle", "round": 0, "total_rounds": 5, "target": None,
    "scores": [0, 0], "round_scores": [0, 0], "best": [0, 0],
    "status": "Ready when you are", "winner": None,
    "phase": "idle", "round_started_at": 0, "countdown_seconds": 5,
    "captured": [0, 0]
}
camera = None
landmarker = None
running = True

def clamp01(x):
    return max(0.0, min(1.0, float(x)))

def blendshape_map(categories):
    return {c.category_name: float(c.score) for c in categories}

def extract_features(categories):
    b = blendshape_map(categories)
    def avg(*names):
        vals = [b.get(n, 0.0) for n in names]
        return sum(vals) / len(vals) if vals else 0.0
    return {
        "smile": avg("mouthSmileLeft", "mouthSmileRight"),
        "mouth_open": clamp01(b.get("jawOpen", 0.0) * .75 + b.get("mouthOpen", 0.0) * .25),
        "brow_up": avg("browInnerUp", "browOuterUpLeft", "browOuterUpRight"),
        "frown": avg("mouthFrownLeft", "mouthFrownRight", "browDownLeft", "browDownRight"),
        "wide_eyes": avg("eyeWideLeft", "eyeWideRight"),
        "pucker": avg("mouthPucker", "mouthFunnel"),
    }

def similarity(actual, target):
    # Feature-distance score: a playful movement match, not an emotion classifier.
    diffs = [abs(actual.get(k, 0) - target.get(k, 0)) for k in FEATURES]
    return round(max(0, 100 * (1 - sum(diffs) / len(FEATURES))))

def init_camera():
    global camera
    if USE_PICAMERA2:
        cam = Picamera2()
        config = cam.create_video_configuration(main={"size": (640, 480), "format": "BGR888"})
        cam.configure(config)
        cam.start()
        camera = cam
        return
    source = os.environ.get("CAMERA_SOURCE", "0")
    try:
        source = int(source)
    except ValueError:
        source = 0
    cam = cv2.VideoCapture(source)
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    camera = cam

def read_frame():
    if camera is None:
        return None
    if USE_PICAMERA2:
        return camera.capture_array()
    ok, frame = camera.read()
    return frame if ok else None

def make_landmarker():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("face_landmarker.task is missing. Run ./setup.sh first.")
    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=2,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=False
    )
    return vision.FaceLandmarker.create_from_options(options)

def camera_worker():
    global latest_jpeg, landmarker
    try:
        init_camera()
        landmarker = make_landmarker()
        with state_lock:
            latest_state["camera"] = "connected"
            latest_state["status"] = "Camera ready — Player 1 left, Player 2 right."
    except Exception as exc:
        with state_lock:
            latest_state["camera"] = "error"
            latest_state["status"] = str(exc)
        return

    last_infer = 0
    while running:
        frame = read_frame()
        if frame is None:
            time.sleep(.05)
            continue

        # Picamera2 RGB888 is laid out in BGR byte order for OpenCV.
        # Keep BGR for display and convert a copy to RGB for MediaPipe.
        bgr = frame.copy()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        now_ms = int(time.monotonic() * 1000)
        faces_data = []

        if now_ms - last_infer >= 90:
            last_infer = now_ms
            try:
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = landmarker.detect_for_video(mp_image, now_ms)
                for i, landmarks in enumerate(result.face_landmarks[:2]):
                    xs = [p.x for p in landmarks]
                    ys = [p.y for p in landmarks]
                    x1, x2 = int(min(xs) * w), int(max(xs) * w)
                    y1, y2 = int(min(ys) * h), int(max(ys) * h)
                    cats = result.face_blendshapes[i] if i < len(result.face_blendshapes) else []
                    feats = extract_features(cats)
                    center_x = (x1 + x2) / 2
                    player_index = 0 if center_x < (w / 2) else 1
                    faces_data.append({
                        "x": x1, "y": y1, "w": x2-x1, "h": y2-y1,
                        "center": center_x, "player": player_index, "features": feats
                    })
                with state_lock:
                    latest_state["faces"] = len(faces_data)
                    if latest_state["mode"] in ("game", "tournament", "practice") and latest_state["target"] and latest_state["phase"] == "countdown":
                        for face in faces_data:
                            idx = face["player"]
                            score = similarity(face["features"], latest_state["target"]["features"])
                            latest_state["round_scores"][idx] = score
                            latest_state["best"][idx] = max(latest_state["best"][idx], score)
            except Exception:
                faces_data = []

        display = bgr.copy()
        divider_x = w // 2
        cv2.line(display, (divider_x, 0), (divider_x, h), (235, 235, 235), 2)
        cv2.putText(display, "PLAYER 1", (18, 30), cv2.FONT_HERSHEY_SIMPLEX, .65, (80, 225, 220), 2)
        cv2.putText(display, "PLAYER 2", (divider_x + 18, 30), cv2.FONT_HERSHEY_SIMPLEX, .65, (220, 130, 235), 2)
        for face in faces_data:
            idx = face["player"]
            color = (80, 225, 220) if idx == 0 else (220, 130, 235)
            cv2.rectangle(display, (face["x"], face["y"]),
                          (face["x"]+face["w"], face["y"]+face["h"]), color, 2)
            cv2.putText(display, f"P{idx+1}", (face["x"], max(52, face["y"]-8)),
                        cv2.FONT_HERSHEY_SIMPLEX, .7, color, 2)
        ok, encoded = cv2.imencode(".jpg", display, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if ok:
            with camera_lock:
                latest_jpeg = encoded.tobytes()

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/video")
def video():
    def stream():
        while True:
            with camera_lock:
                frame = latest_jpeg
            if frame:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
            time.sleep(.06)
    return Response(stream(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/api/state")
def api_state():
    with state_lock:
        snapshot = dict(latest_state)
        if snapshot["phase"] == "countdown":
            elapsed = time.time() - snapshot["round_started_at"]
            snapshot["remaining"] = max(0, snapshot["countdown_seconds"] - elapsed)
        else:
            snapshot["remaining"] = 0
        return jsonify(snapshot)

@app.route("/api/start", methods=["POST"])
def start_game():
    data = request.get_json(silent=True) or {}
    mode = data.get("mode", "game")
    rounds = 7 if mode == "tournament" else 5
    players = [str(data.get("player1", "Player 1"))[:18], str(data.get("player2", "Player 2"))[:18]]
    with state_lock:
        latest_state.update({
            "mode": mode, "round": 1, "total_rounds": rounds, "players": players,
            "scores": [0, 0], "round_scores": [0, 0], "best": [0, 0],
            "target": random.choice(EMOJIS), "winner": None,
            "status": "Get ready — the expression is being measured automatically.",
            "phase": "countdown", "round_started_at": time.time(),
            "countdown_seconds": 5, "captured": [0, 0]
        })
    return jsonify({"ok": True})

@app.route("/api/capture", methods=["POST"])
def capture_round():
    with state_lock:
        if latest_state["phase"] != "countdown":
            return jsonify({"ok": True, "already_captured": True})
        latest_state["phase"] = "captured"
        latest_state["captured"] = list(latest_state["best"])
        mode = latest_state["mode"]
        if mode != "practice":
            if latest_state["best"][0] > latest_state["best"][1]:
                latest_state["scores"][0] += 1
                latest_state["status"] = f'{latest_state["players"][0]} wins this round!'
            elif latest_state["best"][1] > latest_state["best"][0]:
                latest_state["scores"][1] += 1
                latest_state["status"] = f'{latest_state["players"][1]} wins this round!'
            else:
                latest_state["status"] = "Round tied — no point awarded."
        else:
            latest_state["status"] = "Practice expression captured!"
    return jsonify({"ok": True, "captured": True})

@app.route("/api/next", methods=["POST"])
def next_round():
    with state_lock:
        mode = latest_state["mode"]
        if mode not in ("game", "tournament", "practice"):
            return jsonify({"ok": False, "error": "No active game"}), 400
        if mode != "practice" and latest_state["round"] >= latest_state["total_rounds"]:
            a, b = latest_state["scores"]
            latest_state["winner"] = 0 if a > b else (1 if b > a else -1)
            latest_state["mode"] = "finished"
            latest_state["phase"] = "finished"
            latest_state["status"] = "Game complete!"
            return jsonify({"ok": True, "finished": True})
        latest_state["round"] += 1
        latest_state["target"] = random.choice(EMOJIS)
        latest_state["round_scores"] = [0, 0]
        latest_state["best"] = [0, 0]
        latest_state["captured"] = [0, 0]
        latest_state["phase"] = "countdown"
        latest_state["round_started_at"] = time.time()
        latest_state["status"] = "New expression — get ready!"
    return jsonify({"ok": True, "finished": False})

@app.route("/api/practice-next", methods=["POST"])
def practice_next():
    with state_lock:
        latest_state["target"] = random.choice(EMOJIS)
        latest_state["round_scores"] = [0, 0]
        latest_state["best"] = [0, 0]
        latest_state["captured"] = [0, 0]
        latest_state["phase"] = "countdown"
        latest_state["round_started_at"] = time.time()
        latest_state["status"] = "Practice round — no points awarded."
    return jsonify({"ok": True})

@app.route("/api/reset", methods=["POST"])
def reset():
    with state_lock:
        latest_state.update({"mode": "idle", "round": 0, "target": None,
                             "scores": [0, 0], "round_scores": [0, 0],
                             "best": [0, 0], "winner": None,
                             "phase": "idle", "round_started_at": 0,
                             "captured": [0, 0], "status": "Ready when you are"})
    return jsonify({"ok": True})

if __name__ == "__main__":
    worker = threading.Thread(target=camera_worker, daemon=True)
    worker.start()
    app.run(host="0.0.0.0", port=5000, threaded=True, use_reloader=False)

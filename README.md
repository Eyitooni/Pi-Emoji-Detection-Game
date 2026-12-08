# Emoji Face-Off — Raspberry Pi 5

A two-player expression-matching game using Raspberry Pi Camera Module 3, Picamera2, MediaPipe Face Landmarker, Flask and a browser UI.

## What it does
- Detects up to two faces and sorts them left-to-right (Player 1 is on the left).
- Estimates facial movement blendshapes and compares them with a target emoji's feature profile.
- Quick Match (5 rounds), Tournament (7 rounds), and Practice (no points).
- Live match meter, cumulative points, final winner screen, and replay.
- Natural-colour camera preview with a clear left/right split: Player 1 left, Player 2 right.
- Automatic 5-second countdown, best-match capture, point award and automatic round progression.
- Video is processed locally; the app does not save frames or upload them.

**Scoring note:** This is a playful facial-movement similarity score, not a scientifically validated emotion detector. Results depend on lighting, camera position, face visibility and individual facial movement. It should not be used to infer anyone's actual feelings.

## Hardware / OS
- Raspberry Pi 5
- Raspberry Pi Camera Module 3 connected with the correct Pi 5 camera cable
- Current 64-bit Raspberry Pi OS
- Monitor/browser recommended for the game screen

## Install
From this directory:

```bash
chmod +x setup.sh run.sh
./setup.sh
```

Picamera2 is installed through Raspberry Pi OS packages to keep it compatible with the system camera stack. MediaPipe is installed in a virtual environment that can see those system packages.

## Start
```bash
./run.sh
```
Open `http://127.0.0.1:5000` on the Pi. To play from another device on the same trusted local network, open `http://PI_IP_ADDRESS:5000` (the app listens on the LAN). Do not expose port 5000 to the public internet.

## Desktop Python launcher
```bash
source .venv/bin/activate
python desktop_gui.py
```
The Tkinter launcher starts the server and opens the browser game.

## Camera check
Before running the app, check that Raspberry Pi OS sees the camera:

```bash
rpicam-hello
```

If the camera is not detected, power down before reseating the ribbon cable and check the connector orientation. Camera Module 3 is normally auto-detected on current Raspberry Pi OS; do not add a legacy camera overlay unless your setup specifically requires it.

## USB webcam fallback (optional)
If you want to test without the Pi camera:
```bash
CAMERA_SOURCE=0 ./.venv/bin/python app.py
```

## Troubleshooting
- **Model missing:** run `./setup.sh` again; it downloads `face_landmarker.task`.
- **MediaPipe install fails:** verify 64-bit Raspberry Pi OS and a supported Python version. The prebuilt ARM64 wheel is intended for Raspberry Pi 5 or newer.
- **No faces:** increase room lighting, face the camera, move a little farther back, and keep both faces in frame.
- **Only one player detected:** stand side-by-side with some space between faces. Player 1 is always the left-most face.
- **Slow frame rate:** the game limits landmark inference to roughly 11 frames per second and uses a 640×480 camera stream.

## Files
- `app.py` — Flask server, camera capture, landmark analysis and scoring
- `templates/index.html` — web interface
- `static/style.css` — visual design
- `static/game.js` — game controls and live updates
- `desktop_gui.py` — Tkinter desktop launcher
- `setup.sh`, `run.sh` — installation and startup scripts

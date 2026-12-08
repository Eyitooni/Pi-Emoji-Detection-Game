#!/bin/bash
set -e
cd "$(dirname "$0")"
echo "Installing system camera and OpenCV packages..."
sudo apt update
sudo apt install -y python3-venv python3-picamera2 python3-opencv python3-numpy libegl1 libgles2 wget
echo "Creating virtual environment (with system camera packages visible)..."
python3 -m venv --system-site-packages .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install Flask mediapipe
if [ ! -f face_landmarker.task ]; then
  echo "Downloading MediaPipe face landmark model..."
  wget -O face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
fi
echo "Setup complete. Start with: ./run.sh"

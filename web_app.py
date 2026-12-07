"""
web_app.py
Serves the live camera view and expression analysis as a web page.

Run:    python web_app.py              (analysis page only)
        python play.py                 (analysis page + the emoji game)
Open:   http://<pi-address>:5000       (from any device on your network)
"""

import argparse
import os
import socket

from flask import Flask, Response, jsonify, request, send_file, send_from_directory

from expression_engine import ExpressionEngine

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def parse_size(text):
    w, h = text.lower().split("x")
    return int(w), int(h)


def add_engine_args(parser, default_size="960x540"):
    parser.add_argument("--size", default=default_size,
                        help="video size, e.g. 960x540 (default) or 1280x720")
    parser.add_argument("--fps", type=int, default=60, help="camera frame rate (default 60)")


def create_app(engine, game=None):
    app = Flask(__name__, static_folder=os.path.join(BASE_DIR, "static"))

    @app.route("/")
    def index():
        return send_from_directory(app.static_folder, "index.html")

    @app.route("/video")
    def video():
        def stream():
            seq = 0
            engine.jpeg_clients += 1          # tells the engine to encode JPEGs
            try:
                while engine.running:
                    new_seq, jpeg = engine.wait_jpeg(seq, timeout=2.0)
                    if new_seq == seq or jpeg is None:
                        continue
                    seq = new_seq
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
            finally:
                engine.jpeg_clients -= 1

        return Response(stream(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.route("/api/state")
    def state():
        resp = jsonify(engine.get_state())
        resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.route("/api/snapshot")
    def snapshot():
        path = engine.save_snapshot()
        if not path:
            return jsonify(error="No frame yet"), 503
        return send_file(path, as_attachment=True)

    @app.route("/api/reset", methods=["POST"])
    def reset():
        engine.reset_session()
        return jsonify(ok=True)

    @app.route("/api/mirror", methods=["GET", "POST"])
    def mirror():
        if request.method == "POST":
            engine.mirror = not engine.mirror
        return jsonify(mirror=engine.mirror)

    if game is not None:
        @app.route("/game")
        def game_page():
            return send_from_directory(app.static_folder, "game.html")

        @app.route("/api/game/state")
        def game_state():
            resp = jsonify(game.snapshot())
            resp.headers["Cache-Control"] = "no-store"
            return resp

        @app.route("/api/game/command", methods=["POST"])
        def game_command():
            data = request.get_json(silent=True) or {}
            cmd = str(data.pop("cmd", ""))
            game.command(cmd, **data)
            return jsonify(ok=True)

    return app


def local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "localhost"


def serve(engine, host="0.0.0.0", port=5000, game=None):
    app = create_app(engine, game)
    ip = local_ip()
    print("\nAnalysis page:  http://%s:%d" % (ip, port))
    if game is not None:
        print("Emoji game:     http://%s:%d/game" % (ip, port))
    print()
    app.run(host=host, port=port, threaded=True, debug=False, use_reloader=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Expression monitor web interface")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5000)
    add_engine_args(parser)
    args = parser.parse_args()

    engine = ExpressionEngine(size=parse_size(args.size), fps=args.fps)
    engine.start()
    try:
        serve(engine, args.host, args.port)
    finally:
        engine.stop()

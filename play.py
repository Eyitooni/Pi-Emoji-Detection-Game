"""
play.py
Starts the camera, the emoji game and the web server.

Run:    ./venv/bin/python play.py
Open:   http://<pi-address>:5000/game      (any browser on your network,
                                            or Chromium on the Pi itself)
"""

import argparse

from expression_engine import ExpressionEngine
from game import Game
from web_app import add_engine_args, parse_size, serve

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Copy the Emoji: web version")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5000)
    add_engine_args(parser)
    args = parser.parse_args()

    engine = ExpressionEngine(size=parse_size(args.size), fps=args.fps, max_faces=2)
    game = Game(engine)
    engine.start()
    game.start()
    try:
        serve(engine, args.host, args.port, game=game)
    finally:
        game.stop()
        engine.stop()

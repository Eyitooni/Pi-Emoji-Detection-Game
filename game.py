"""
game.py
"Copy the Emoji": a two-player face game (plus a practice mode).

This file holds only the rules. It has no screen code, so the web page
(static/game.html) and the desktop window (play_gui.py) share it.

Modes
  practice    Try emojis with live match meters. No points, no rounds.
              Hold a 85%+ match for one second and it moves to the next emoji.
  tournament  Two players, N rounds. Each round:
                waiting -> intro (see the emoji) -> countdown (3,2,1)
                -> capture (hold the face for 3 s) -> result
              The best match wins the round. After the last round the player
              with more points wins (ties are broken by total match score).

Player 1 is whoever is on the LEFT of the picture, Player 2 on the RIGHT.
"""

import math
import random
import threading
import time

import cv2

# --------------------------------------------------------------------------
# Emoji targets
# Each profile entry is  feature: (level the face should reach, importance).
# Features come from expression_engine.extract_features() and are 0..1.
# Add your own emojis by adding lines here.
# --------------------------------------------------------------------------
EMOJIS = [
    dict(key="grin", char="\U0001F600", name="Big grin",
         profile={"smile": (0.65, 3.0), "jaw": (0.25, 1.0)}),
    dict(key="laugh", char="\U0001F606", name="Laughing",
         profile={"smile": (0.65, 2.0), "squint": (0.45, 2.5), "jaw": (0.35, 1.0)}),
    dict(key="wink", char="\U0001F609", name="Wink",
         profile={"wink": (0.60, 3.0), "smile": (0.35, 1.5)}),
    dict(key="surprised", char="\U0001F62E", name="Surprised",
         profile={"jaw": (0.45, 2.0), "eye_wide": (0.35, 1.5), "brow_up": (0.50, 1.5)}),
    dict(key="angry", char="\U0001F620", name="Angry",
         profile={"brow_down": (0.50, 3.0), "squint": (0.25, 1.0), "press": (0.20, 1.0)}),
    dict(key="sad", char="\U0001F622", name="Sad",
         profile={"frown": (0.35, 2.0), "brow_inner": (0.40, 2.0)}),
    dict(key="disgust", char="\U0001F922", name="Disgusted",
         profile={"sneer": (0.45, 3.0), "frown": (0.20, 0.5)}),
    dict(key="tongue", char="\U0001F61B", name="Tongue out",
         profile={"tongue": (0.50, 3.0), "jaw": (0.20, 0.5)}),
    dict(key="kiss", char="\U0001F617", name="Kissing face",
         profile={"pucker": (0.60, 3.0)}),
    dict(key="brow", char="\U0001F928", name="One raised eyebrow",
         profile={"brow_asym": (0.35, 3.0)}),
    dict(key="puff", char="\U0001F421", name="Puffed cheeks",
         profile={"cheek_puff": (0.50, 3.0)}),
]

# Features that count against you when they are strongly active but the
# emoji does not ask for them (stops "make every face at once" cheating).
OFF_KEYS = ("smile", "frown", "jaw", "brow_down", "sneer", "pucker", "tongue", "cheek_puff")


def match_score(features, emoji):
    """How well a face matches an emoji, 0..100."""
    if not features:
        return 0.0
    prof = emoji["profile"]
    num = den = 0.0
    for k, (target, weight) in prof.items():
        reach = min(1.0, max(0.0, features.get(k, 0.0) / target))
        num += reach * weight
        den += weight
    s = num / den
    extra = sum(max(0.0, features.get(k, 0.0) - 0.4) for k in OFF_KEYS if k not in prof)
    s -= min(0.6, extra * 0.8)
    return max(0.0, s) * 100.0


def emoji_info(e):
    return {"key": e["key"], "char": e["char"], "name": e["name"]} if e else None


# --------------------------------------------------------------------------
# Game
# --------------------------------------------------------------------------
PLAYER_BGR = [(79, 90, 255), (166, 184, 20)]   # coral, teal (OpenCV BGR)
LIVE_PHASES = ("intro", "countdown", "capture", "practice")


class Game:
    INTRO = 2.5          # seconds to look at the emoji
    COUNTDOWN = 3.0      # 3, 2, 1
    CAPTURE = 3.0        # hold the face
    RESULT = 5.0         # show round result
    WAIT_STABLE = 1.0    # both faces must be seen this long to start
    HOLD_SCORE = 85      # practice: match needed to "nail it"
    HOLD_TIME = 1.0      # practice: how long to hold it
    SUCCESS_TIME = 1.8   # practice: celebration time
    TIE_MARGIN = 2       # scores closer than this are a tie

    def __init__(self, engine, hz=30):
        self.engine = engine
        self.hz = hz
        self._lock = threading.RLock()
        self._running = False
        self._thread = None
        self.names = ["Player 1", "Player 2"]
        self._live = [0, 0]
        self._present = [False, False]
        self._reset()
        engine.overlay_fn = self.draw_overlay

    # ---- state -----------------------------------------------------------
    def _reset(self):
        self.mode = None
        self.phase = "menu"
        self.rounds = 5
        self.round_no = 0
        self.deck = []
        self.emoji = None
        self.points = [0, 0]
        self.totals = [0, 0]
        self.round_scores = [None, None]
        self.round_winner = None
        self.winner = None
        self.history = []
        self.samples = [[], []]
        self.phase_start = time.monotonic()
        self._both_since = None
        self._hold_since = [None, None]
        self._success = None          # (player index, until time)
        self.message = "Choose a mode to start."

    def _set_phase(self, phase):
        self.phase = phase
        self.phase_start = time.monotonic()

    # ---- lifecycle -------------------------------------------------------
    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)

    def _loop(self):
        period = 1.0 / self.hz
        while self._running:
            t0 = time.monotonic()
            try:
                self._tick()
            except Exception as exc:       # never let the game thread die
                print("Game error:", exc)
            time.sleep(max(0.0, period - (time.monotonic() - t0)))

    # ---- players ---------------------------------------------------------
    @staticmethod
    def assign(faces):
        """Return [player1_face, player2_face] (None when missing).
        Two largest faces are used, left one is player 1."""
        if not faces:
            return [None, None]
        if len(faces) == 1:
            return [faces[0], None]
        biggest = sorted(faces, key=lambda f: f["box"][2] * f["box"][3], reverse=True)[:2]
        biggest.sort(key=lambda f: f["cx"])
        return biggest

    # ---- commands --------------------------------------------------------
    def command(self, cmd, rounds=None, names=None, **_ignored):
        with self._lock:
            if names:
                self.names = [self._clean_name(names[0], "Player 1"),
                              self._clean_name(names[1] if len(names) > 1 else "", "Player 2")]
            if cmd == "practice":
                self._start_practice()
            elif cmd == "tournament":
                self._start_tournament(int(rounds or self.rounds))
            elif cmd == "again":
                if self.mode == "tournament":
                    self._start_tournament(self.rounds)
                elif self.mode == "practice":
                    self._start_practice()
            elif cmd == "next":
                if self.phase == "practice":
                    self._next_practice_emoji()
                elif self.phase == "result":
                    self.phase_start = time.monotonic() - self.RESULT   # skip the wait
            elif cmd == "menu":
                self._reset()

    @staticmethod
    def _clean_name(name, default):
        name = (name or "").strip()[:14]
        return name or default

    def _start_practice(self):
        self._reset()
        self.mode = "practice"
        self._next_practice_emoji()
        self._set_phase("practice")
        self.message = "Copy the emoji. Hold a strong match to move on."

    def _next_practice_emoji(self):
        choices = [e for e in EMOJIS if e is not self.emoji]
        self.emoji = random.choice(choices)
        self._hold_since = [None, None]
        self._success = None

    def _start_tournament(self, rounds):
        rounds = max(1, min(15, rounds))
        self._reset()
        self.mode = "tournament"
        self.rounds = rounds
        deck = []
        while len(deck) < rounds:
            batch = random.sample(EMOJIS, len(EMOJIS))
            if deck and batch[0] is deck[-1]:
                batch.append(batch.pop(0))
            deck += batch
        self.deck = deck[:rounds]
        self.round_no = 1
        self.emoji = self.deck[0]
        self._begin_round()

    def _begin_round(self):
        self.round_scores = [None, None]
        self.round_winner = None
        self.samples = [[], []]
        self._both_since = None
        if all(self._present):                 # both already in view: no need to wait
            self._set_phase("intro")
            self.message = "Get ready to copy this face."
        else:
            self._set_phase("waiting")
            self.message = "Stand side by side so the camera sees both of you."

    # ---- per-tick logic --------------------------------------------------
    def _tick(self):
        now = time.monotonic()
        players = self.assign(self.engine.get_state()["faces"])
        present = [p is not None for p in players]
        self._present = present
        live = [0, 0]
        if self.emoji:
            for i, p in enumerate(players):
                if p is not None:
                    live[i] = int(round(match_score(p["features"], self.emoji)))
        self._live = live

        with self._lock:
            elapsed = now - self.phase_start
            ph = self.phase

            if ph == "waiting":
                if all(present):
                    self._both_since = self._both_since or now
                    if now - self._both_since >= self.WAIT_STABLE:
                        self._set_phase("intro")
                        self.message = "Get ready to copy this face."
                else:
                    self._both_since = None

            elif ph == "intro" and elapsed >= self.INTRO:
                self._countdown_or_wait(present)

            elif ph == "countdown" and elapsed >= self.COUNTDOWN:
                if all(present):
                    self.samples = [[], []]
                    self._set_phase("capture")
                    self.message = "Hold it!"
                else:
                    self._begin_round()

            elif ph == "capture":
                for i in (0, 1):
                    self.samples[i].append(live[i] if present[i] else 0)
                if elapsed >= self.CAPTURE:
                    self._finish_round()

            elif ph == "result" and elapsed >= self.RESULT:
                if self.round_no >= self.rounds:
                    self._finish_tournament()
                else:
                    self.round_no += 1
                    self.emoji = self.deck[self.round_no - 1]
                    self._begin_round()

            elif ph == "practice":
                self._practice_tick(now, present, live)

    def _countdown_or_wait(self, present):
        if all(present):
            self._set_phase("countdown")
            self.message = "Get set..."
        else:
            self._begin_round()

    def _practice_tick(self, now, present, live):
        if self._success:
            if now >= self._success[1]:
                self._next_practice_emoji()
            return
        for i in (0, 1):
            if present[i] and live[i] >= self.HOLD_SCORE:
                self._hold_since[i] = self._hold_since[i] or now
                if now - self._hold_since[i] >= self.HOLD_TIME:
                    self._success = (i, now + self.SUCCESS_TIME)
                    self.message = "Nailed it, %s!" % self.names[i]
                    return
            else:
                self._hold_since[i] = None

    @staticmethod
    def _best_window(samples, k=12):
        """Best average over about 0.4 s. One lucky frame cannot win a round."""
        if not samples:
            return 0
        if len(samples) < k:
            return int(round(sum(samples) / len(samples)))
        best = max(sum(samples[i:i + k]) for i in range(len(samples) - k + 1)) / k
        return int(round(best))

    def _finish_round(self):
        s = [self._best_window(self.samples[0]), self._best_window(self.samples[1])]
        self.round_scores = s
        self.totals[0] += s[0]
        self.totals[1] += s[1]
        if abs(s[0] - s[1]) < self.TIE_MARGIN:
            self.round_winner = -1
            self.message = "Tie. Nobody scores this round."
        else:
            w = 0 if s[0] > s[1] else 1
            self.round_winner = w
            self.points[w] += 1
            self.message = "%s wins the round!" % self.names[w]
        self.history.append({
            "emoji": self.emoji["char"], "name": self.emoji["name"],
            "scores": s, "winner": self.round_winner,
        })
        self._set_phase("result")

    def _finish_tournament(self):
        p, t = self.points, self.totals
        if p[0] != p[1]:
            self.winner = 0 if p[0] > p[1] else 1
        elif t[0] != t[1]:
            self.winner = 0 if t[0] > t[1] else 1     # tie-break: total match score
        else:
            self.winner = -1
        if self.winner == -1:
            self.message = "It's a draw!"
        else:
            self.message = "%s wins the tournament!" % self.names[self.winner]
        self._set_phase("final")

    # ---- what the screens read -------------------------------------------
    def snapshot(self):
        st = self.engine.get_state()
        players = self.assign(st["faces"])
        with self._lock:
            now = time.monotonic()
            dur = {"intro": self.INTRO, "countdown": self.COUNTDOWN,
                   "capture": self.CAPTURE, "result": self.RESULT}.get(self.phase)
            left = None
            countdown = None
            if dur is not None:
                left = max(0.0, dur - (now - self.phase_start))
                if self.phase == "countdown":
                    countdown = max(1, math.ceil(left))
            show_live = self.phase in LIVE_PHASES
            return {
                "mode": self.mode,
                "phase": self.phase,
                "round": self.round_no,
                "rounds": self.rounds,
                "emoji": emoji_info(self.emoji),
                "countdown": countdown,
                "time_left": left,
                "duration": dur,
                "message": self.message,
                "success": self._success[0] if self._success else None,
                "winner": self.winner,
                "round_winner": self.round_winner,
                "history": list(self.history),
                "fps": st["fps"],
                "analysis_fps": st["analysis_fps"],
                "error": st["error"],
                "players": [{
                    "name": self.names[i],
                    "present": players[i] is not None,
                    "live": self._live[i] if show_live else 0,
                    "score": self.round_scores[i] if self.phase in ("result", "final") else None,
                    "points": self.points[i],
                    "total": self.totals[i],
                } for i in (0, 1)],
            }

    # ---- video overlay (called by the engine for every frame) ------------
    def draw_overlay(self, frame, faces):
        H, W = frame.shape[:2]
        players = self.assign(faces)
        show_live = self.phase in LIVE_PHASES
        font = cv2.FONT_HERSHEY_SIMPLEX
        for i, f in enumerate(players):
            if f is None:
                continue
            x0, y0, x1, y1 = f["nbox"]
            x, y, w, h = int(x0 * W), int(y0 * H), int((x1 - x0) * W), int((y1 - y0) * H)
            color = PLAYER_BGR[i]
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 3)
            label = "P%d" % (i + 1)
            if show_live:
                label += "  %d%%" % self._live[i]
            (tw, th), base = cv2.getTextSize(label, font, 0.8, 2)
            ly = y - 8 if y - th - base - 10 > 0 else y + h + th + 10
            cv2.rectangle(frame, (x, ly - th - 6), (x + tw + 14, ly + base), color, -1)
            cv2.putText(frame, label, (x + 7, ly - 2), font, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

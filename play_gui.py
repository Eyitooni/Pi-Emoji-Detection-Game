"""
play_gui.py
Desktop version of "Copy the Emoji" (pygame, redraws at 60 FPS).

Run:                ./venv/bin/python play_gui.py
Fullscreen:         ./venv/bin/python play_gui.py --fullscreen
Also serve web:     ./venv/bin/python play_gui.py --web      (page at :5000/game)
Player names:       ./venv/bin/python play_gui.py --p1 Ann --p2 Bo

Controls: mouse or touch for the buttons.
          Space = next emoji / next round,  Esc = back to menu (or quit),
          F11 = fullscreen on/off.
"""

import argparse
import os
import threading

import cv2
import pygame
from PIL import Image, ImageDraw, ImageFont

from expression_engine import ExpressionEngine
from game import Game

W, H = 1280, 720
VID = pygame.Rect(30, 86, 800, 450)
SIDE = pygame.Rect(860, 86, 390, 614)

BG = (20, 25, 63)
PANEL = (30, 38, 92)
PANEL2 = (41, 50, 122)
LINE = (56, 66, 140)
INK = (246, 244, 255)
MUTED = (170, 177, 227)
GOLD = (255, 210, 63)
GREEN = (123, 224, 165)
TROUGH = (17, 22, 58)
DARK = (18, 21, 52)
P_COL = [(255, 90, 79), (20, 184, 166)]

EMOJI_FONTS = [
    "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf",
    "/usr/share/fonts/noto/NotoColorEmoji.ttf",
    "/usr/share/fonts/NotoColorEmoji.ttf",
]


class EmojiPictures:
    """Renders emoji to pygame pictures with Pillow (pygame's own text can't do color emoji)."""

    def __init__(self):
        self.font = None
        for path in EMOJI_FONTS:
            if os.path.exists(path):
                try:
                    self.font = ImageFont.truetype(path, 109)   # the only size this font allows
                    break
                except Exception:
                    pass
        self.cache = {}

    def get(self, char, size):
        key = (char, size)
        if key not in self.cache:
            self.cache[key] = self._render(char, size)
        return self.cache[key]

    def _render(self, char, size):
        if not self.font:
            return None
        try:
            img = Image.new("RGBA", (170, 170), (0, 0, 0, 0))
            ImageDraw.Draw(img).text((0, 0), char, font=self.font, embedded_color=True)
            box = img.getbbox()
            if box:
                img = img.crop(box)
            surf = pygame.image.frombuffer(img.tobytes(), img.size, "RGBA").convert_alpha()
            k = size / max(img.size)
            return pygame.transform.smoothscale(surf, (max(1, int(img.width * k)), max(1, int(img.height * k))))
        except Exception:
            return None


class App:
    def __init__(self, engine, game, fullscreen=False):
        self.engine = engine
        self.game = game
        pygame.display.init()      # display + fonts only, so no audio-device warnings
        pygame.font.init()
        flags = pygame.SCALED | (pygame.FULLSCREEN if fullscreen else 0)
        try:
            self.screen = pygame.display.set_mode((W, H), flags, vsync=1)   # vsync locks to the display (60 Hz)
        except pygame.error:
            self.screen = pygame.display.set_mode((W, H), flags)
        pygame.display.set_caption("Copy the Emoji")
        self.emoji = EmojiPictures()
        self._fonts = {}
        self.buttons = []
        self.mouse = (0, 0)
        self.rounds = 5
        self.video_surf = None
        self.last_seq = -1
        self.loop_fps = 0.0
        self.quit = False

    # ---- small drawing helpers ------------------------------------------
    def font(self, size):
        f = self._fonts.get(size)
        if f is None:
            f = pygame.font.SysFont("dejavusans,notosans,liberationsans,arial", size, bold=True)
            self._fonts[size] = f
        return f

    def text(self, s, size, color, pos, anchor="topleft"):
        img = self.font(size).render(str(s), True, color)
        rect = img.get_rect(**{anchor: pos})
        self.screen.blit(img, rect)
        return rect

    def fit(self, s, size, width):
        """Shorten text with '...' so it fits in width pixels."""
        f = self.font(size)
        s = str(s)
        while f.size(s)[0] > width and len(s) > 1:
            s = s[:-2].rstrip() + "..." if not s.endswith("...") else s[:-4] + "..."
        return s

    def wrap(self, s, size, width):
        f, lines, line = self.font(size), [], ""
        for word in str(s).split():
            trial = (line + " " + word).strip()
            if f.size(trial)[0] <= width:
                line = trial
            else:
                lines.append(line)
                line = word
        return lines + ([line] if line else [])

    def alpha_rect(self, rect, color, alpha, radius=16):
        surf = pygame.Surface(rect.size, pygame.SRCALPHA)
        pygame.draw.rect(surf, (*color, alpha), surf.get_rect(), border_radius=radius)
        self.screen.blit(surf, rect.topleft)

    def button(self, rect, label, action, bg=GOLD, fg=DARK, size=26, outline=False, selected=False):
        rect = pygame.Rect(rect)
        hover = rect.collidepoint(self.mouse)
        if outline:
            pygame.draw.rect(self.screen, LINE if not hover else MUTED, rect, width=2, border_radius=14)
            fg = MUTED
        else:
            col = tuple(min(255, c + 22) for c in bg) if hover else bg
            pygame.draw.rect(self.screen, col, rect, border_radius=14)
        if selected:
            pygame.draw.rect(self.screen, INK, rect, width=3, border_radius=14)
        self.text(label, size, fg, rect.center, "center")
        self.buttons.append((rect, action))

    def click(self, pos):
        for rect, action in reversed(self.buttons):
            if rect.collidepoint(pos):
                action()
                return

    # ---- actions ----------------------------------------------------------
    def cmd(self, name, **kw):
        return lambda: self.game.command(name, **kw)

    def set_rounds(self, n):
        def go():
            self.rounds = n
        return go

    def request_quit(self):
        self.quit = True

    # ---- main loop --------------------------------------------------------
    def run(self):
        clock = pygame.time.Clock()
        while not self.quit:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    self.quit = True
                elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                    self.click(ev.pos)
                elif ev.type == pygame.KEYDOWN:
                    if ev.key == pygame.K_ESCAPE:
                        if self.game.phase == "menu":
                            self.quit = True
                        else:
                            self.game.command("menu")
                    elif ev.key == pygame.K_SPACE:
                        self.game.command("next")
                    elif ev.key == pygame.K_F11:
                        pygame.display.toggle_fullscreen()
            self.draw(self.game.snapshot())
            pygame.display.flip()
            clock.tick(60)
            self.loop_fps = clock.get_fps()
        pygame.quit()

    # ---- drawing ------------------------------------------------------------
    def draw(self, s):
        self.mouse = pygame.mouse.get_pos()
        self.buttons = []
        self.screen.fill(BG)
        self.draw_top(s)
        self.draw_video(s)
        self.draw_cards(s)
        self.draw_side(s)
        if s["error"]:
            self.alpha_rect(pygame.Rect(30, 90, 800, 44), (90, 31, 43), 235, 10)
            self.text("Camera problem: " + str(s["error"])[:70], 22, INK, (44, 100))

    def draw_top(self, s):
        self.text("Copy the Emoji", 42, INK, (30, 16))
        if s["mode"] == "tournament":
            self.text("Round %d of %d" % (s["round"], s["rounds"]), 26, MUTED, (380, 28))
            x = 1250
            r = self.text(s["players"][1]["name"], 26, INK, (x, 24), "topright")
            x = r.left - 10
            for i in (1, 0):
                chip = pygame.Rect(x - 54, 14, 54, 46)
                pygame.draw.rect(self.screen, P_COL[i], chip, border_radius=10)
                self.text(s["players"][i]["points"], 34, DARK, chip.center, "center")
                x = chip.left - (10 if i == 0 else 8)
                if i == 0:
                    self.text(s["players"][0]["name"], 26, INK, (x, 24), "topright")
        elif s["mode"] == "practice":
            self.text("Practice mode", 26, MUTED, (380, 28))

    def draw_video(self, s):
        pygame.draw.rect(self.screen, LINE, VID.inflate(8, 8), border_radius=14)
        seq = self.engine.frame_seq
        frame = self.engine.get_frame()
        if frame is not None and seq != self.last_seq:     # convert only when a new frame arrived
            self.last_seq = seq
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            surf = pygame.image.frombuffer(rgb.tobytes(), (w, h), "RGB")
            if (w, h) != VID.size:
                surf = pygame.transform.smoothscale(surf, VID.size)
            self.video_surf = surf
        if self.video_surf:
            self.screen.blit(self.video_surf, VID.topleft)
        else:
            pygame.draw.rect(self.screen, (7, 10, 32), VID)
            self.text("Starting camera...", 28, MUTED, VID.center, "center")

        ph = s["phase"]
        if ph == "countdown" and s["countdown"]:
            self.text(s["countdown"], 300, (0, 0, 0), (VID.centerx + 6, VID.centery + 8), "center")
            self.text(s["countdown"], 300, GOLD, VID.center, "center")
        if ph == "capture":
            tag = pygame.Rect(0, 0, 220, 54)
            tag.midtop = (VID.centerx, VID.y + 12)
            pygame.draw.rect(self.screen, P_COL[0], tag, border_radius=27)
            self.text("HOLD IT!", 34, (255, 255, 255), tag.center, "center")
            frac = 1 - s["time_left"] / s["duration"]
            pygame.draw.rect(self.screen, GOLD, (VID.x, VID.bottom - 6, int(VID.w * frac), 6))
        show_banner = ph in ("result", "final") or (s["mode"] == "practice" and s["success"] is not None)
        if show_banner:
            lines = self.wrap(s["message"], 40, VID.w - 80)
            f = self.font(40)
            bw = max(f.size(l)[0] for l in lines) + 56
            bh = 22 + 46 * len(lines)
            box = pygame.Rect(0, 0, bw, bh)
            box.midbottom = (VID.centerx, VID.bottom - 44)
            self.alpha_rect(box, (10, 13, 40), 225)
            pygame.draw.rect(self.screen, GOLD, box, width=3, border_radius=16)
            for i, l in enumerate(lines):
                self.text(l, 40, INK, (box.centerx, box.y + 12 + 46 * i), "midtop")

        info = "Camera %d fps, detection %d fps, window %d fps" % (
            round(s["fps"]), round(s["analysis_fps"]), round(self.loop_fps))
        r = pygame.Rect(VID.x + 8, VID.bottom - 30, self.font(16).size(info)[0] + 16, 22)
        self.alpha_rect(r, (0, 0, 0), 120, 6)
        self.text(info, 16, (230, 230, 240), (r.x + 8, r.y + 2))

    def draw_cards(self, s):
        live_on = s["phase"] in ("intro", "countdown", "capture", "practice")
        for i, p in enumerate(s["players"]):
            x, y = 30 + i * 408, 552
            card = pygame.Rect(x, y, 392, 148)
            pygame.draw.rect(self.screen, PANEL, card, border_radius=16)
            pygame.draw.rect(self.screen, P_COL[i], (x, y, 8, 148),
                             border_top_left_radius=16, border_bottom_left_radius=16)
            won = (s["phase"] == "result" and s["round_winner"] == i) or \
                  (s["phase"] == "final" and s["winner"] == i) or s["success"] == i
            if won:
                pygame.draw.rect(self.screen, GOLD, card, width=3, border_radius=16)
            self.text(self.fit(p["name"], 30, 230), 30, P_COL[i], (x + 26, y + 12))
            self.text("In view" if p["present"] else "Not in view", 20,
                      GREEN if p["present"] else MUTED, (x + 372, y + 18), "topright")
            if live_on:
                self.text("Match", 18, MUTED, (x + 26, y + 62))
                self.text("%d%%" % p["live"], 18, MUTED, (x + 366, y + 62), "topright")
                bar = pygame.Rect(x + 26, y + 86, 340, 20)
                pygame.draw.rect(self.screen, TROUGH, bar, border_radius=10)
                if p["live"] > 0:
                    pygame.draw.rect(self.screen, P_COL[i],
                                     (bar.x, bar.y, max(20, int(bar.w * p["live"] / 100)), bar.h), border_radius=10)
            elif p["score"] is not None:
                r = self.text(p["score"], 64, INK, (x + 26, y + 46))
                self.text("round score", 20, MUTED, (r.right + 10, y + 82))
            if s["mode"] == "tournament":
                self.text("Points: %d" % p["points"], 24, INK, (x + 26, y + 114))

    # ---- side panel ---------------------------------------------------------
    def draw_side(self, s):
        pygame.draw.rect(self.screen, PANEL, SIDE, border_radius=18)
        ph = s["phase"]
        if ph == "menu":
            self.side_menu()
        elif ph == "waiting":
            self.side_waiting(s)
        elif ph == "final":
            self.side_final(s)
        else:
            self.side_round(s)

    def side_menu(self):
        x, y, w = SIDE.x + 20, SIDE.y, SIDE.w - 40
        self.text("Pick a mode", 32, INK, (x, y + 20))
        self.text("Tournament", 26, INK, (x, y + 76))
        for i, line in enumerate(self.wrap("Two players. Best match wins each round. Most points wins.", 18, w)):
            self.text(line, 18, MUTED, (x, y + 108 + 22 * i))
        self.text("Rounds", 18, MUTED, (x, y + 160))
        for i, n in enumerate((3, 5, 7, 10)):
            self.button((x + i * 88, y + 186, 80, 48), str(n), self.set_rounds(n),
                        bg=GOLD if n == self.rounds else PANEL2, fg=DARK if n == self.rounds else INK, size=24)
        self.button((x, y + 248, w, 58), "Start tournament",
                    lambda: self.game.command("tournament", rounds=self.rounds), size=28)
        self.text("Practice", 26, INK, (x, y + 338))
        for i, line in enumerate(self.wrap("One or two players. No points. Hold a strong match to move on.", 18, w)):
            self.text(line, 18, MUTED, (x, y + 370 + 22 * i))
        self.button((x, y + 424, w, 58), "Start practice", self.cmd("practice"), bg=PANEL2, fg=INK, size=28)
        self.button((x, y + 530, w, 48), "Quit", self.request_quit, outline=True, size=22)

    def side_waiting(self, s):
        x, y, w = SIDE.x + 20, SIDE.y, SIDE.w - 40
        self.text("Waiting for both players", 28, INK, (x, y + 22))
        for i, line in enumerate(self.wrap(s["message"], 20, w)):
            self.text(line, 20, MUTED, (x, y + 66 + 24 * i))
        for i, p in enumerate(s["players"]):
            chip = pygame.Rect(x, y + 170 + i * 66, w, 54)
            pygame.draw.rect(self.screen, PANEL2, chip, border_radius=12)
            pygame.draw.rect(self.screen, P_COL[i], (chip.x, chip.y, 6, chip.h),
                             border_top_left_radius=12, border_bottom_left_radius=12)
            self.text(self.fit(p["name"], 24, 180), 24, INK, (chip.x + 20, chip.y + 13))
            self.text("Ready" if p["present"] else "Step into view", 20,
                      GREEN if p["present"] else MUTED, (chip.right - 14, chip.y + 17), "topright")
        self.button((x, y + 534, w, 48), "Back to menu", self.cmd("menu"), outline=True, size=22)

    def side_round(self, s):
        x, y, w = SIDE.x + 20, SIDE.y, SIDE.w - 40
        cx = SIDE.centerx
        self.text("Copy this face", 26, MUTED, (cx, y + 22), "midtop")
        e = s["emoji"]
        if e:
            img = self.emoji.get(e["char"], 230)
            if img:
                self.screen.blit(img, img.get_rect(center=(cx, y + 175)))
            else:   # emoji font missing: sudo apt install fonts-noto-color-emoji
                pygame.draw.circle(self.screen, GOLD, (cx, y + 175), 100)
                self.text("?", 120, DARK, (cx, y + 175), "center")
            self.text(self.fit(e["name"], 36, w), 36, GOLD, (cx, y + 305), "midtop")
        ph = s["phase"]
        label = {"intro": "Get ready to copy this face", "countdown": "Get set...", "capture": "Hold it!",
                 "result": s["message"], "practice": s["message"] if s["success"] is not None else "Copy the emoji"}[ph]
        for i, line in enumerate(self.wrap(label, 24, w)[:2]):
            self.text(line, 24, INK, (cx, y + 356 + 28 * i), "midtop")
        bar = pygame.Rect(x, y + 424, w, 10)
        pygame.draw.rect(self.screen, TROUGH, bar, border_radius=5)
        if s["duration"] and s["time_left"] is not None:
            fill = int(w * s["time_left"] / s["duration"])
            if fill > 0:
                pygame.draw.rect(self.screen, GOLD, (bar.x, bar.y, fill, bar.h), border_radius=5)
        if s["mode"] == "practice":
            self.button((x, y + 470, w, 52), "Next emoji", self.cmd("next"), size=26)
        elif ph == "result":
            self.button((x, y + 470, w, 52), "Next round", self.cmd("next"), size=26)
        self.button((x, y + 540, w, 46), "Back to menu", self.cmd("menu"), outline=True, size=22)

    def side_final(self, s):
        x, y, w = SIDE.x + 20, SIDE.y, SIDE.w - 40
        for i, line in enumerate(self.wrap(s["message"], 34, w)[:2]):
            self.text(line, 34, INK, (x, y + 18 + 40 * i))
        top = y + 110
        names = [self.fit(p["name"], 18, 70) for p in s["players"]]
        self.text(names[0], 18, P_COL[0], (x + 250, top), "topright")
        self.text(names[1], 18, P_COL[1], (x + w, top), "topright")
        n = len(s["history"])
        rh = max(26, min(38, 370 // (n + 1)))
        ry = top + 28
        for i, h in enumerate(s["history"]):
            pygame.draw.line(self.screen, LINE, (x, ry), (x + w, ry))
            self.text(i + 1, 20, MUTED, (x + 6, ry + rh // 2 - 10))
            img = self.emoji.get(h["emoji"], rh - 8)
            if img:
                self.screen.blit(img, img.get_rect(midleft=(x + 44, ry + rh // 2)))
            for k, rx in ((0, x + 250), (1, x + w)):
                col = GOLD if h["winner"] == k else INK
                self.text(h["scores"][k], 22, col, (rx, ry + rh // 2 - 12), "topright")
            ry += rh
        pygame.draw.line(self.screen, LINE, (x, ry), (x + w, ry))
        self.text("Points", 22, INK, (x + 44, ry + 6))
        self.text(s["players"][0]["points"], 24, GOLD, (x + 250, ry + 5), "topright")
        self.text(s["players"][1]["points"], 24, GOLD, (x + w, ry + 5), "topright")
        self.button((x, y + 500, w, 48), "Play again", self.cmd("again"), size=26)
        self.button((x, y + 556, w, 48), "Main menu", self.cmd("menu"), bg=PANEL2, fg=INK, size=26)


def parse_size(text):
    w, h = text.lower().split("x")
    return int(w), int(h)


def main():
    parser = argparse.ArgumentParser(description="Copy the Emoji: desktop version")
    parser.add_argument("--fullscreen", action="store_true")
    parser.add_argument("--web", action="store_true", help="also serve the web page")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--size", default="800x450", help="camera picture size (default 800x450)")
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--p1", default="Player 1", help="name of the left player")
    parser.add_argument("--p2", default="Player 2", help="name of the right player")
    args = parser.parse_args()

    engine = ExpressionEngine(size=parse_size(args.size), fps=args.fps, max_faces=2)
    game = Game(engine)
    game.names = [args.p1[:14], args.p2[:14]]
    engine.start()
    game.start()

    if args.web:
        from web_app import serve
        threading.Thread(target=serve, args=(engine, "0.0.0.0", args.port, game), daemon=True).start()

    try:
        App(engine, game, args.fullscreen).run()
    finally:
        game.stop()
        engine.stop()


if __name__ == "__main__":
    main()

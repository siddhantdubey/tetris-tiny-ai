"""Videos (1080x1920) from the real game (tetris.py traces).

  render.py play  policy.json [seed]   -> play-smallest-9x16.mp4
  render.py fail  policy.json [seed]   -> fail-9x16.mp4 (picks a seed where it tops out)
"""
import json, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import tetris as T
from policy import load

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
FONT_R = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"


def _font(path, size):
    """DejaVu if installed (Linux), else Pillow's built-in font."""
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default(size)
BG = (11, 17, 29); PANEL = (21, 32, 53); INK = (255, 220, 174); DIM = (188, 198, 218); ACC = (255, 138, 61)
COLORS = [(79, 209, 197), (255, 209, 102), (179, 136, 255), (123, 211, 137), (255, 107, 107), (91, 141, 239), (255, 138, 61)]
OUT_W, OUT_H = 1080, 1920
CELL_PX = 10  # logical block size; same sprite as the web page


def shade(c, k):
    return tuple(max(0, min(255, round(v + (255 - v) * k if k > 0 else v * (1 + k)))) for v in c)


def block(col):
    im = Image.new("RGB", (CELL_PX, CELL_PX), shade(col, -0.55)); d = ImageDraw.Draw(im)
    d.rectangle([1, 1, 8, 8], fill=shade(col, 0))
    d.line([1, 1, 8, 1], fill=shade(col, 0.45)); d.line([1, 1, 1, 8], fill=shade(col, 0.45))
    d.line([1, 8, 8, 8], fill=shade(col, -0.3)); d.line([8, 1, 8, 8], fill=shade(col, -0.3))
    d.line([2, 2, 3, 2], fill=shade(col, 0.7)); d.point((2, 3), fill=shade(col, 0.7))
    return im


BLOCKS = [block(c) for c in COLORS]; FLASH = block((255, 255, 255)); DEAD = block((90, 100, 125))
PIECE_OF = np.zeros(T.NOR, int)
for p in range(7):
    PIECE_OF[T.OR_START[p]:T.OR_START[p] + T.OR_COUNT[p]] = p


def board_image(grid, piece=None, dead=False, flash_rows=()):
    """grid: 20x10 ints (-1 empty, else piece). piece: list of (c, r, p) drawn on top. Returns 108x208 logical image."""
    pad = 4; W, H = 10, 20
    im = Image.new("RGB", (W * CELL_PX + 2 * pad, H * CELL_PX + 2 * pad), (38, 55, 90))
    d = ImageDraw.Draw(im)
    d.rectangle([pad - 1, pad - 1, pad + W * CELL_PX, pad + H * CELL_PX], fill=ACC)
    d.rectangle([pad, pad, pad + W * CELL_PX - 1, pad + H * CELL_PX - 1], fill=(7, 11, 20))
    for y in range(H):
        for x in range(W):
            d.point((pad + x * CELL_PX + 5, pad + y * CELL_PX + 5), fill=(18, 26, 43))
    for r in range(H):
        for c in range(W):
            v = grid[r][c]
            if v < 0:
                continue
            b = DEAD if dead else (FLASH if r in flash_rows else BLOCKS[v])
            im.paste(b, (pad + c * CELL_PX, pad + (H - 1 - r) * CELL_PX))
    for c, r, p in piece or []:
        if 0 <= r < H:
            im.paste(BLOCKS[p], (pad + c * CELL_PX, pad + (H - 1 - r) * CELL_PX))
    return im


class Replay:
    """Replays a trace with piece colours."""
    def __init__(self, tr):
        self.tr = tr; self.i = 0
        self.grid = [[-1] * 10 for _ in range(20)]
        self.lines = 0

    def step(self):
        p, o, x, y, lines, _ = self.tr[self.i]
        cleared = []
        if o >= 0:
            for cx, cy in T.ORIENTS[o]:
                self.grid[y + cy][x + cx] = p
            cleared = [r for r in range(20) if all(v >= 0 for v in self.grid[r])]
            self.grid = [row for r, row in enumerate(self.grid) if r not in cleared]
            self.grid += [[-1] * 10 for _ in range(len(cleared))]
            self.lines = int(lines)
        self.i += 1
        return cleared


def weight_lines(d):
    if d["kind"] == "lin":
        return [f"{f.replace('_', ' '):<18}{w:+g}" for f, w in zip(d["features"], d["weights"])]
    if d["kind"] == "conv":
        W1, b1, w2 = np.array(d["W1"]), np.array(d["b1"]), np.array(d["w2"])
        out = []
        for j in range(len(b1)):
            ws = " ".join(f"{v:+g}" for v in W1[:, j])
            out.append(f"u{j+1} = tanh({ws} | {b1[j]:+g})  x{w2[j]:+g}")
        out.append(f"holes x{w2[-1]:+g}")
        return out
    return [f"{d['nh']} hidden units"]


def count_numbers(v):
    return int(np.count_nonzero(v))


class Frame:
    def __init__(self, title, sub, lines):
        self.f_big = _font(FONT, 120); self.f_mid = _font(FONT, 40)
        self.f_w = _font(FONT, 34); self.f_title = _font(FONT, 34)
        self.f_note = _font(FONT, 46)
        self.sub = sub
        base = Image.new("RGB", (OUT_W, OUT_H), BG)
        d = ImageDraw.Draw(base)
        self.sc = 6; self.top = 230
        yy = self.top + 208 * self.sc + 24
        d.text((40, yy), title, font=self.f_title, fill=INK); yy += 50
        for ln in lines:
            d.text((40, yy), ln, font=self.f_w, fill=(235, 235, 245)); yy += 42
        self.base = base

    def render(self, board, lines, note=None, note_color=(255, 107, 107), speed=None):
        im = self.base.copy()
        bw, bh = board.size
        im.paste(board.resize((bw * self.sc, bh * self.sc), Image.NEAREST), ((OUT_W - bw * self.sc) // 2, self.top))
        d = ImageDraw.Draw(im)
        d.text((40, 28), "LINES", font=self.f_mid, fill=DIM)
        d.text((40, 70), f"{lines:,}", font=self.f_big, fill=(255, 255, 255))
        d.text((OUT_W - 40, 40), self.sub, font=self.f_mid, fill=ACC, anchor="ra")
        if speed:
            d.text((OUT_W - 40, 100), speed, font=self.f_mid, fill=DIM, anchor="ra")
        if note:
            for k, ln in enumerate(note.split("\n")):
                w = d.textlength(ln, font=self.f_note)
                y = self.top + 500 + k * 70
                d.rectangle([OUT_W / 2 - w / 2 - 24, y - 34, OUT_W / 2 + w / 2 + 24, y + 34], fill=BG)
                d.text((OUT_W / 2, y), ln, font=self.f_note, fill=note_color, anchor="mm")
        return im


def encode(frames, path, fps=30):
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                          "-s", f"{OUT_W}x{OUT_H}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium",
                          "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path], stdin=subprocess.PIPE)
    n = 0
    for im in frames:
        p.stdin.write(im.tobytes()); n += 1
    p.stdin.close(); p.wait()
    return n


def animate_piece(rep, F, sub_frames=6, speed="1x"):
    """Yield frames dropping the next piece of the replay over sub_frames frames, then lock it."""
    p, o, x, y, _, _ = rep.tr[rep.i]
    if o >= 0:
        top = 20 - T.OR_H[o]
        for k in range(sub_frames):
            yy = round(top + (y - top) * k / max(1, sub_frames - 1))
            cells = [(x + cx, yy + cy, p) for cx, cy in T.ORIENTS[o]]
            yield F.render(board_image(rep.grid, cells), rep.lines, speed=speed)
    cleared = rep.step()
    if cleared:
        g = [row[:] for row in rep.grid]
        yield F.render(board_image(g), rep.lines, speed=speed)


def play(path, seed=None, n_lines=100000, out="play-smallest-9x16.mp4", fps=30):
    model, v = load(path); d = model.to_json(v)
    seed = 200000 if seed is None else seed
    args = model.args(v)
    tr = T.trace(seed, *args, int(n_lines * 2.5) + 10)
    end = int(np.argmax(tr[:, 4] >= n_lines)) if (tr[:, 4] >= n_lines).any() else len(tr) - 1
    assert tr[end, 1] >= 0, "topped out before the cap"
    n = count_numbers(v)
    F = Frame(f"the whole AI: {n} numbers", f"{n} numbers", weight_lines(d))
    rep = Replay(tr)

    def frames():
        for _ in range(30):  # 1x: ~5 pieces per second
            yield from animate_piece(rep, F, 6, "1x")
        # then accelerate: pieces per frame grows geometrically until the cap is reached at ~28 s
        total = 27 * fps - 30 * 6
        remaining = end + 1 - rep.i
        ks = np.geomspace(1, 1, 1)
        r = (remaining) ** (1 / total)
        acc = 1.0; done = 0
        for f in range(total):
            want = int(round(r ** (f + 1))) - done if f < total - 1 else remaining - done
            want = max(1, want)
            for _ in range(want):
                if rep.i > end:
                    break
                rep.step(); done += 1
            sp = f"{max(1, want) * 5 // 1:,}x" if want > 1 else "1x"
            yield F.render(board_image(rep.grid), rep.lines, speed=sp)
            if rep.i > end:
                break
        last = F.render(board_image(rep.grid), rep.lines, note=f"{rep.lines:,} lines.\nStill going.", note_color=ACC)
        for _ in range(3 * fps):
            yield last
    k = encode(frames(), out, fps)
    print(f"{out}: {k} frames, seed {seed}, lines {rep.lines}")


def fail(path, seed=None, out="fail-9x16.mp4", fps=30, max_lines=100000):
    model, v = load(path); d = model.to_json(v)
    args = model.args(v)
    if seed is None:  # first test-block seed where it tops out within max_lines
        for s in range(200000, 200100):
            L, P, Tp = T.play(s, *args, max_lines, 10**9, False, 20)
            if Tp:
                seed = s; break
    L, P, Tp = T.play(seed, *args, max_lines, 10**9, False, 20)
    tr = T.trace(seed, *args, int(P) + 1)
    n = count_numbers(v)
    F = Frame(f"the whole AI: {n} numbers", f"{n} numbers", weight_lines(d))
    rep = Replay(tr)
    end = int(P)  # index of the piece that could not be placed
    slow = 40

    def frames():
        fast_until = max(0, end - slow)
        total = 7 * fps
        r = max(1.0001, fast_until) ** (1 / total) if fast_until > 0 else 1
        done = 0
        for f in range(total):
            if rep.i >= fast_until:
                break
            want = max(1, int(round(r ** (f + 1))) - done)
            for _ in range(want):
                if rep.i >= fast_until:
                    break
                rep.step(); done += 1
            yield F.render(board_image(rep.grid), rep.lines, speed=f"{want * 5:,}x" if want > 1 else "1x")
        while rep.i < end:
            yield from animate_piece(rep, F, 5, "1x")
        dead = F.render(board_image(rep.grid, dead=True), rep.lines,
                        note=f"Topped out\nat {rep.lines:,} lines")
        for _ in range(3 * fps):
            yield dead
    k = encode(frames(), out, fps)
    print(f"{out}: {k} frames, seed {seed}, topped out at {rep.lines} lines")


if __name__ == "__main__":
    cmd, path = sys.argv[1], sys.argv[2]
    if cmd == "play":
        play(path, int(sys.argv[3]) if len(sys.argv) > 3 else None)
    elif cmd == "fail":
        fail(path, int(sys.argv[3]) if len(sys.argv) > 3 else None)

"""Deterministic placement-level Tetris (10x20, 7 pieces, seeded 7-bag, no preview) in numba.

The AI picks a final orientation and column for each piece; the piece drops straight down from above the
board. A placement is legal if every cell lands inside the 20 visible rows. No legal placement = top out.
Line clears are standard. Everything here is mirrored line by line in the JS port (web/sim.js).
"""
import numpy as np
from numba import njit, prange

W, H = 10, 20
FULL = (1 << W) - 1
NAMES = "IOTSZJL"

# Spawn orientation of each piece as (x, y) cells, y up. Other orientations: rotate clockwise
# (x, y) -> (y, -x), normalise to min x = min y = 0, drop duplicates.
BASE = {
    "I": [(0, 0), (1, 0), (2, 0), (3, 0)],
    "O": [(0, 0), (1, 0), (0, 1), (1, 1)],
    "T": [(1, 1), (0, 0), (1, 0), (2, 0)],
    "S": [(0, 0), (1, 0), (1, 1), (2, 1)],
    "Z": [(1, 0), (2, 0), (0, 1), (1, 1)],
    "J": [(0, 1), (0, 0), (1, 0), (2, 0)],
    "L": [(2, 1), (0, 0), (1, 0), (2, 0)],
}


def _norm(cells):
    mx = min(x for x, _ in cells); my = min(y for _, y in cells)
    return tuple(sorted((x - mx, y - my) for x, y in cells))


def orientations(name):
    out, c = [], _norm(BASE[name])
    for _ in range(4):
        if c not in out:
            out.append(c)
        c = _norm([(y, -x) for x, y in c])
    return out


ORIENTS = []          # list of cell tuples
OR_START = np.zeros(7, np.int64)
OR_COUNT = np.zeros(7, np.int64)
for p, name in enumerate(NAMES):
    os_ = orientations(name)
    OR_START[p] = len(ORIENTS); OR_COUNT[p] = len(os_)
    ORIENTS += os_
NOR = len(ORIENTS)
OR_W = np.zeros(NOR, np.int64); OR_H = np.zeros(NOR, np.int64)
OR_BOT = np.zeros((NOR, 4), np.int64)   # lowest cell y in each column of the piece
OR_ROWS = np.zeros((NOR, 4), np.int64)  # bit mask of each piece row (bit c = column c, before shifting)
for o, cells in enumerate(ORIENTS):
    OR_W[o] = max(x for x, _ in cells) + 1; OR_H[o] = max(y for _, y in cells) + 1
    for c in range(OR_W[o]):
        OR_BOT[o, c] = min(y for x, y in cells if x == c)
    for x, y in cells:
        OR_ROWS[o, y] |= 1 << x

NF = 11  # hand features (track A)
FEATURES = ["landing_height", "eroded_cells", "row_transitions", "col_transitions", "holes", "wells",
            "aggregate_height", "bumpiness", "lines", "max_height", "rows_with_holes"]
NX = 11  # raw inputs (track B): 10 column heights + hole count


@njit(cache=True)
def u32(st):
    """mulberry32. st is a 1-element uint64 array holding the 32-bit state."""
    s = (st[0] + np.uint64(0x6D2B79F5)) & np.uint64(0xFFFFFFFF)
    st[0] = s
    z = s
    z = ((z ^ (z >> np.uint64(15))) * (z | np.uint64(1))) & np.uint64(0xFFFFFFFF)
    z = z ^ ((z + (((z ^ (z >> np.uint64(7))) * (z | np.uint64(61))) & np.uint64(0xFFFFFFFF))) & np.uint64(0xFFFFFFFF))
    return (z ^ (z >> np.uint64(14))) & np.uint64(0xFFFFFFFF)


@njit(cache=True)
def next_piece(st, bag, bagpos, uniform):
    """7-bag: shuffle [I,O,T,S,Z,J,L] with Fisher-Yates (j = u32 % (i+1), i = 6..1), deal in order."""
    if uniform:
        return np.int64(u32(st) % np.uint64(7))
    if bagpos[0] >= 7:
        for i in range(7):
            bag[i] = i
        for i in range(6, 0, -1):
            j = np.int64(u32(st) % np.uint64(i + 1))
            t = bag[i]; bag[i] = bag[j]; bag[j] = t
        bagpos[0] = 0
    p = bag[bagpos[0]]
    bagpos[0] += 1
    return p


@njit(cache=True)
def popcount(x):
    c = 0
    while x:
        x &= x - 1
        c += 1
    return c


@njit(cache=True)
def heights_of(rows, hts):
    for c in range(W):
        hts[c] = 0
    for r in range(H - 1, -1, -1):
        m = rows[r]
        if m:
            for c in range(W):
                if hts[c] == 0 and (m >> c) & 1:
                    hts[c] = r + 1


@njit(cache=True)
def drop_y(hts, o, x):
    y = 0
    for c in range(OR_W[o]):
        v = hts[x + c] - OR_BOT[o, c]
        if v > y:
            y = v
    return y


@njit(cache=True)
def place(rows, o, x, y, out):
    """Copy rows into out with the piece added and full lines cleared. Returns (lines, eroded piece cells)."""
    for r in range(H):
        out[r] = rows[r]
    for k in range(OR_H[o]):
        out[y + k] |= OR_ROWS[o, k] << x
    lines = 0; pc = 0; w = 0
    for r in range(H):
        if out[r] == FULL:
            lines += 1
            if r >= y and r < y + OR_H[o]:
                pc += popcount(OR_ROWS[o, r - y])
        else:
            out[w] = out[r]; w += 1
    for r in range(w, H):
        out[r] = 0
    return lines, lines * pc


@njit(cache=True)
def features(rows, o, y, lines, eroded, hts, f):
    """f[0..10] hand features of the board after placement and clearing (see FEATURES); hts = heights."""
    heights_of(rows, hts)
    f[0] = y + (OR_H[o] - 1) / 2.0
    f[1] = eroded
    rt = 0; ct = 0; holes = 0; rwh = 0
    above = 0
    for r in range(H - 1, -1, -1):
        m = rows[r]
        hm = (~m) & above & FULL
        if hm:
            holes += popcount(hm); rwh += 1
        above |= m
        wm = 1 | (m << 1) | (1 << (W + 1))
        rt += popcount((wm ^ (wm >> 1)) & ((1 << (W + 1)) - 1))
        if r < H - 1:
            ct += popcount(m ^ rows[r + 1])
    ct += popcount((~rows[0]) & FULL) + popcount(rows[H - 1])
    wells = 0
    for c in range(W):
        run = 0
        for r in range(H - 1, -1, -1):
            m = rows[r]
            left = 1 if c == 0 else (m >> (c - 1)) & 1
            right = 1 if c == W - 1 else (m >> (c + 1)) & 1
            if ((m >> c) & 1) == 0 and left and right:
                run += 1; wells += run
            else:
                run = 0
    agg = 0; bump = 0; mx = 0
    for c in range(W):
        agg += hts[c]
        if hts[c] > mx:
            mx = hts[c]
        if c < W - 1:
            bump += abs(hts[c] - hts[c + 1])
    f[2] = rt; f[3] = ct; f[4] = holes; f[5] = wells; f[6] = agg; f[7] = bump
    f[8] = lines; f[9] = mx; f[10] = rwh


@njit(cache=True)
def score(ptype, f, hts, w, W1, b1, w2, nh):
    """ptype 0: linear over hand features, sum w[i] f[i].
    ptype 1: net over raw inputs x = (heights / 10, holes / 10), tanh hidden layer, linear output (no bias:
    it cannot change the argmax). nh = 1 is equivalent to a linear scorer on x."""
    if ptype == 0:
        s = 0.0
        for i in range(NF):
            if w[i] != 0.0:
                s += w[i] * f[i]
        return s
    s = 0.0
    if ptype == 2:
        # shared ("convolutional") net: the same nh units slide over every window of K adjacent heights;
        # holes enter the output linearly (w2[nh]).
        K = W1.shape[0]
        for j in range(nh):
            acc = 0.0
            for p in range(W - K + 1):
                a = b1[j]
                for k in range(K):
                    a += W1[k, j] * hts[p + k] * 0.1
                acc += np.tanh(a)
            s += w2[j] * acc
        s += w2[nh] * f[4] * 0.1
        return s
    for j in range(nh):
        a = b1[j]
        for i in range(W):
            a += W1[i, j] * hts[i] * 0.1
        a += W1[W, j] * f[4] * 0.1
        s += w2[j] * np.tanh(a)
    return s


@njit(cache=True)
def choose(rows, piece, hts, tmp, f, ptype, w, W1, b1, w2, nh):
    """Best legal placement (first max in order: orientation index, then column). Returns (o, x, y) or o=-1."""
    heights_of(rows, hts)
    best = -1e300; bo = -1; bx = -1; by = -1
    h2 = np.zeros(W, np.int64)
    for k in range(OR_COUNT[piece]):
        o = OR_START[piece] + k
        for x in range(W - OR_W[o] + 1):
            y = drop_y(hts, o, x)
            if y + OR_H[o] > H:
                continue
            lines, er = place(rows, o, x, y, tmp)
            features(tmp, o, y, lines, er, h2, f)
            s = score(ptype, f, h2, w, W1, b1, w2, nh)
            if s > best:
                best = s; bo = o; bx = x; by = y
    return bo, bx, by


@njit(cache=True)
def play(seed, ptype, w, W1, b1, w2, nh, cap_lines, max_pieces, uniform, height):
    """Returns (lines, pieces, topped_out). height < 20 plays on a shorter board (training only)."""
    st = np.zeros(1, np.uint64); st[0] = np.uint64(seed & 0xFFFFFFFF)
    bag = np.zeros(7, np.int64); bagpos = np.full(1, 7, np.int64)
    rows = np.zeros(H, np.int64); tmp = np.zeros(H, np.int64)
    hts = np.zeros(W, np.int64); f = np.zeros(NF)
    lines = 0; pieces = 0
    while lines < cap_lines and pieces < max_pieces:
        p = next_piece(st, bag, bagpos, uniform)
        heights_of(rows, hts)
        best = -1e300; bo = -1; bx = -1; by = -1
        h2 = np.zeros(W, np.int64)
        for k in range(OR_COUNT[p]):
            o = OR_START[p] + k
            for x in range(W - OR_W[o] + 1):
                y = drop_y(hts, o, x)
                if y + OR_H[o] > height:
                    continue
                ln, er = place(rows, o, x, y, tmp)
                features(tmp, o, y, ln, er, h2, f)
                s = score(ptype, f, h2, w, W1, b1, w2, nh)
                if s > best:
                    best = s; bo = o; bx = x; by = y
        if bo < 0:
            return lines, pieces, True
        ln, er = place(rows, bo, bx, by, tmp)
        for r in range(H):
            rows[r] = tmp[r]
        lines += ln; pieces += 1
    return lines, pieces, False


@njit(cache=True, parallel=True)
def play_many(seeds, ptype, w, W1, b1, w2, nh, cap_lines, max_pieces, uniform, height):
    n = len(seeds)
    L = np.zeros(n, np.int64); P = np.zeros(n, np.int64); T = np.zeros(n, np.bool_)
    for i in prange(n):
        a, b, c = play(seeds[i], ptype, w, W1, b1, w2, nh, cap_lines, max_pieces, uniform, height)
        L[i] = a; P[i] = b; T[i] = c
    return L, P, T


@njit(cache=True)
def trace(seed, ptype, w, W1, b1, w2, nh, n_pieces):
    """Placement log for cross-checks and rendering: rows of (piece, o, x, y, lines_after, board_hash)."""
    st = np.zeros(1, np.uint64); st[0] = np.uint64(seed & 0xFFFFFFFF)
    bag = np.zeros(7, np.int64); bagpos = np.full(1, 7, np.int64)
    rows = np.zeros(H, np.int64); tmp = np.zeros(H, np.int64)
    hts = np.zeros(W, np.int64); f = np.zeros(NF)
    out = np.full((n_pieces, 6), -1, np.int64)
    lines = 0
    for i in range(n_pieces):
        p = next_piece(st, bag, bagpos, False)
        o, x, y = choose(rows, p, hts, tmp, f, ptype, w, W1, b1, w2, nh)
        out[i, 0] = p
        if o < 0:
            break
        ln, er = place(rows, o, x, y, tmp)
        for r in range(H):
            rows[r] = tmp[r]
        lines += ln
        hsh = 0
        for r in range(H):
            hsh = (hsh * 1031 + rows[r]) % 1000000007
        out[i, 1] = o; out[i, 2] = x; out[i, 3] = y; out[i, 4] = lines; out[i, 5] = hsh
    return out


# ---------- Python-side helpers ----------
EMPTY_W = np.zeros(NF)
EMPTY_W1 = np.zeros((NX, 1)); EMPTY_B1 = np.zeros(1); EMPTY_W2 = np.zeros(1)


def linear_args(weights):
    w = np.zeros(NF)
    for k, v in weights.items():
        w[FEATURES.index(k)] = v
    return (0, w, EMPTY_W1, EMPTY_B1, EMPTY_W2, 1)


def net_args(W1, b1, w2):
    W1 = np.ascontiguousarray(W1, dtype=np.float64)
    return (1, EMPTY_W, W1, np.asarray(b1, np.float64), np.asarray(w2, np.float64), W1.shape[1])


def conv_args(W1, b1, w2):
    W1 = np.ascontiguousarray(W1, dtype=np.float64)
    return (2, EMPTY_W, W1, np.asarray(b1, np.float64), np.asarray(w2, np.float64), W1.shape[1])


def run(policy, seeds, cap_lines=100000, max_pieces=10**9, uniform=False, height=H):
    seeds = np.asarray(seeds, np.int64)
    return play_many(seeds, *policy, cap_lines, max_pieces, uniform, height)

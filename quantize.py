"""Size ladder for one policy: float32, int8, and the smallest fixed-point format that plays identically.

"Identically" = the same placement for every piece on the check seeds (dev block 90000+, full board,
first --pieces pieces or until top-out), compared with the float64 original.

Linear scorers (track A) and the output layer of nets: the argmax doesn't change if all weights are scaled,
so b-bit integers need no scale at all (symmetric, max |w| -> 2^(b-1) - 1).
Conv/dense nets: input weights and biases share one power-of-two scale 2^-f (fixed point with f fraction
bits; the integer range must fit b bits), the output layer is scale-free integers.
"""
import argparse, json
import numpy as np
import tetris as T
from policy import load

ap = argparse.ArgumentParser()
ap.add_argument("policy")
ap.add_argument("--seeds", type=int, default=10)
ap.add_argument("--pieces", type=int, default=20000)
ap.add_argument("--out", default="")
a = ap.parse_args()

model, v = load(a.policy)
seeds = range(90000, 90000 + a.seeds)


def traces(vv):
    args = model.args(vv)
    return [T.trace(s, *args, a.pieces)[:, :4] for s in seeds]


ref = traces(v)


def same(vv):
    for r, q in zip(ref, traces(vv)):
        if not np.array_equal(r, q):
            return False
    return True


def int_sym(x, b):
    m = np.max(np.abs(x))
    if m == 0:
        return x.copy(), 1.0
    s = (2 ** (b - 1) - 1) / m
    return np.round(x * s), s


nz = int(np.count_nonzero(v))
res = {"policy": a.policy, "nonzero": nz, "bytes_float32": 4 * nz, "check": f"{a.seeds} seeds x {a.pieces} pieces"}
if model.kind == "lin":
    def q(b):
        w, s = int_sym(v, b)
        return w
    res["int8_identical"] = bool(same(q(8)))
    res["bytes_int8"] = nz
    best = None
    for b in range(16, 1, -1):
        if same(q(b)):
            best = (b, q(b))
        else:
            break
    if best:
        res["smallest_identical_bits"] = best[0]
        res["smallest_identical_weights"] = [int(x) for x in best[1]]
        res["bytes_smallest"] = int(np.ceil(nz * best[0] / 8))
else:
    nin = len(v) - (model.nh + 1 if model.kind == "conv" else model.nh)

    def q(b, f):
        w = v.copy()
        lim = 2 ** (b - 1) - 1
        w[:nin] = np.clip(np.round(v[:nin] * 2 ** f), -lim, lim) / 2 ** f
        w[nin:], _ = int_sym(v[nin:], b)
        return w

    def best_f(b):
        for f in range(0, 12):
            if same(q(b, f)):
                return f
        return None

    f8 = best_f(8)
    res["int8_identical"] = f8 is not None
    res["int8_fraction_bits"] = f8
    res["bytes_int8"] = nz
    best = None
    for b in range(16, 1, -1):
        f = best_f(b)
        if f is None:
            break
        best = (b, f)
    if best:
        b, f = best
        w = q(b, f)
        res["smallest_identical_bits"] = b
        res["fraction_bits"] = f
        res["smallest_identical_weights_int"] = [int(round(x * 2 ** f)) for x in w[:nin]] + [int(x) for x in w[nin:]]
        res["bytes_smallest"] = int(np.ceil(nz * b / 8))
print(json.dumps(res))
if a.out:
    json.dump(res, open(a.out, "w"), indent=1)

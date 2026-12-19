"""CMA-ES neuroevolution for Tetris placement policies.

Fitness: mean log(1 + lines) on a short board (default 8 rows), fresh train seeds every generation,
common seeds within a generation. Every --dev-every generations the CMA mean and the generation's best
are scored on the fixed dev seeds; the best dev score is saved.
"""
import argparse, json, os, time
import numpy as np
import cma
import tetris as T
from policy import Lin, Net, Conv, load, fitness, DEV_SEEDS

ap = argparse.ArgumentParser()
ap.add_argument("--feats", default="", help="track A: comma-separated features, or 'all' for all 11")
ap.add_argument("--nh", type=int, default=0, help="track B: hidden units")
ap.add_argument("--conv", type=int, default=0, help="track B shared net: window width K (0 = dense net)")
ap.add_argument("--init", default="", help="json to warm-start from (same model shape)")
ap.add_argument("--mask-from-init", action="store_true", help="keep zero weights of --init at zero")
ap.add_argument("--only-out", action="store_true", help="track B: evolve only output weights (hidden layer frozen)")
ap.add_argument("--rand-hidden", type=float, default=0, help="track B: random hidden init scale (std of W1, b1)")
ap.add_argument("--sigma", type=float, default=0.5)
ap.add_argument("--pop", type=int, default=0)
ap.add_argument("--seeds", type=int, default=24)
ap.add_argument("--height", type=int, default=8)
ap.add_argument("--cap", type=int, default=20000)
ap.add_argument("--minutes", type=float, default=30)
ap.add_argument("--auto-height", type=int, default=0, help="lower the board height by 1 (down to this) whenever the dev median reaches half the cap")
ap.add_argument("--dev-every", type=int, default=5)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
a = ap.parse_args()

if a.feats:
    model = Lin(T.FEATURES if a.feats == "all" else a.feats.split(","))
elif a.conv:
    model = Conv(a.nh, a.conv)
else:
    model = Net(a.nh)
rng = np.random.default_rng(a.seed)
if a.init:
    m0, v0 = load(a.init)
    assert m0.n == model.n, "init shape mismatch"
else:
    v0 = rng.normal(0, 0.5, model.n)
    if a.rand_hidden:
        v0[:T.NX * a.nh + a.nh] = rng.normal(0, a.rand_hidden, T.NX * a.nh + a.nh)
mask = np.ones(model.n, bool)
if a.mask_from_init:
    mask = v0 != 0
if a.only_out:
    mask[:T.NX * a.nh + a.nh] = False
free = np.flatnonzero(mask)


def full(x):
    v = v0.copy() if a.only_out else np.zeros(model.n)
    v[free] = x
    return v


def norm(v):
    # argmax is invariant to scaling a linear scorer or the net's output layer; keep the vector bounded
    if model.kind == "lin":
        n = np.linalg.norm(v)
        return v / n if n > 0 else v
    return v


opts = {"seed": a.seed + 1, "verbose": -9, "maxiter": 10**9, "tolfun": 0, "tolfunhist": 0, "tolflatfitness": 10**9,
        "tolx": 0, "tolstagnation": 10**9}
if a.pop:
    opts["popsize"] = a.pop
es = cma.CMAEvolutionStrategy(v0[free], a.sigma, opts)
t0 = time.time(); gen = 0
best = {"dev": -1, "v": None}
log = open(a.out + ".log", "a")
print(f"model {model.kind} n={model.n} free={len(free)} pop={es.popsize}", file=log, flush=True)
while time.time() - t0 < a.minutes * 60:
    xs = es.ask()
    seeds = rng.integers(0, 90000, a.seeds)
    fits = []
    for x in xs:
        f, _ = fitness(model, norm(full(x)), seeds, a.height, a.cap)
        fits.append(-f)
    es.tell(xs, fits)
    gen += 1
    if gen % a.dev_every == 0:
        for tag, x in (("mean", es.mean), ("best", xs[int(np.argmin(fits))])):
            v = norm(full(x))
            d, L = fitness(model, v, DEV_SEEDS, a.height, a.cap)
            if d > best["dev"]:
                best = {"dev": d, "v": v, "gen": gen, "tag": tag, "dev_median": float(np.median(L))}
                out = {"policy": model.to_json(v), "dev_meanlog": d, "dev_median_lines": float(np.median(L)),
                       "gen": gen, "height": a.height, "cap": a.cap, "args": vars(a), "minutes": (time.time() - t0) / 60}
                with open(a.out, "w") as fh:
                    json.dump(out, fh, indent=1)
        if a.auto_height and a.height > a.auto_height and best.get("dev_median", 0) >= a.cap / 2:
            a.height -= 1
            best = {"dev": -1, "v": None}
            print(f"gen {gen}: dev median reached half the cap, board height -> {a.height}", file=log, flush=True)
        print(f"gen {gen} t {(time.time()-t0)/60:.1f}m trainbest {-min(fits):.3f} sigma {es.sigma:.3f} "
              f"bestdev {best['dev']:.3f} (median {best.get('dev_median', 0):.0f} lines, gen {best.get('gen')})",
              file=log, flush=True)
print("done", file=log, flush=True)

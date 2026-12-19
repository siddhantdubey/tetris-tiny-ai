"""Greedy pruning: zero one weight at a time, keeping whichever removal hurts dev fitness least, then fine-tune
the survivors with CMA-ES. Writes every step to <out>_nzK.json. Track A: weights are features.
For nets, a hidden unit whose output weight or all input weights are zero is folded away (fold_dead)."""
import argparse, json, time
import numpy as np
import cma
import tetris as T
from policy import load, fitness, Net, Lin

ap = argparse.ArgumentParser()
ap.add_argument("init")
ap.add_argument("--out", required=True)
ap.add_argument("--height", type=int, default=8)
ap.add_argument("--cap", type=int, default=20000)
ap.add_argument("--dev", type=int, default=48, help="dev seeds used for pruning decisions")
ap.add_argument("--tune-gens", type=int, default=30)
ap.add_argument("--tune-seeds", type=int, default=24)
ap.add_argument("--min-nz", type=int, default=1)
ap.add_argument("--max-loss", type=float, default=99.0, help="stop when dev drops this far below the start")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

model, v = load(a.init)
dev = np.arange(90000, 90000 + a.dev)
rng = np.random.default_rng(a.seed)
log = open(a.out + ".log", "a")


def dev_fit(v):
    return fitness(model, v, dev, a.height, a.cap)[0]


def tune(v, gens):
    free = np.flatnonzero(v != 0)
    if gens <= 0 or len(free) < 2:
        return v
    es = cma.CMAEvolutionStrategy(v[free], 0.15 * np.linalg.norm(v[free]) / np.sqrt(len(free)),
                                  {"verbose": -9, "seed": int(rng.integers(1 << 30)), "tolfun": 0, "tolx": 0,
                                   "tolflatfitness": 10**9, "tolstagnation": 10**9})
    bestv, bestd = v, dev_fit(v)
    for g in range(gens):
        xs = es.ask(); seeds = rng.integers(0, 90000, a.tune_seeds)
        fs = []
        for x in xs:
            w = v.copy(); w[free] = x
            fs.append(-fitness(model, w, seeds, a.height, a.cap)[0])
        es.tell(xs, fs)
        if (g + 1) % 10 == 0 or g == gens - 1:
            w = v.copy(); w[free] = es.mean
            d = dev_fit(w)
            if d > bestd:
                bestv, bestd = w, d
    return bestv


def save(v, d, tag):
    nz = int(np.count_nonzero(v))
    out = {"policy": model.to_json(v), "dev_meanlog": d, "nonzero": nz, "height": a.height, "cap": a.cap,
           "dev_seeds": a.dev, "from": a.init, "tag": tag}
    with open(f"{a.out}_nz{nz}.json", "w") as f:
        json.dump(out, f, indent=1)


d0 = dev_fit(v)
print(f"start nz={np.count_nonzero(v)} dev={d0:.3f}", file=log, flush=True)
save(v, d0, "start")
while np.count_nonzero(v) > a.min_nz:
    t = time.time()
    cands = []
    for i in np.flatnonzero(v != 0):
        w = v.copy(); w[i] = 0
        cands.append((dev_fit(w), i))
    cands.sort(reverse=True)
    d, i = cands[0]
    v = v.copy(); v[i] = 0
    print(f"zero {i} -> dev {d:.3f} (next best {[f'{c[0]:.2f}' for c in cands[1:4]]})", file=log, flush=True)
    v = tune(v, a.tune_gens)
    d = dev_fit(v)
    print(f"  tuned nz={np.count_nonzero(v)} dev={d:.3f}  {time.time()-t:.0f}s", file=log, flush=True)
    save(v, d, "pruned+tuned")
    if d < d0 - a.max_loss:
        break
print("done", file=log, flush=True)

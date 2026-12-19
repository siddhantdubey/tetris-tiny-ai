"""Direct CMA-ES on small feature subsets (track A): base features + one extra, for every extra.
Fitness: mean log lines on a 10-row board, fresh train seeds each generation. The best of each subset
is then scored on 32 dev seeds on the full board (100,000 cap).

  search_k.py bumpiness,rows_with_holes [--gens 40]
"""
import argparse, json
import numpy as np
import cma
import tetris as T
from scan_small import lin

ap = argparse.ArgumentParser()
ap.add_argument("base")
ap.add_argument("--extras", default="")
ap.add_argument("--gens", type=int, default=40)
ap.add_argument("--height", type=int, default=10)
ap.add_argument("--out", default="")
a = ap.parse_args()
base = a.base.split(",")
extras = a.extras.split(",") if a.extras else [f for f in T.FEATURES if f not in base]
rng = np.random.default_rng(0)
dev = np.arange(90000, 90032)
res = []
for x in extras:
    feats = base + [x]
    es = cma.CMAEvolutionStrategy(rng.normal(0, 0.5, len(feats)) - 0.5, 0.5,
                                  {"verbose": -9, "seed": 1, "tolfun": 0, "tolx": 0, "tolflatfitness": 10**9})
    best = (-1, None)
    for g in range(a.gens):
        xs = es.ask(); seeds = rng.integers(0, 90000, 24)
        fs = []
        for w in xs:
            w = w / np.linalg.norm(w)
            L, _, _ = T.play_many(seeds, *lin(feats, w), 20000, 10**9, False, a.height)
            fs.append(-float(np.mean(np.log1p(L))))
        es.tell(xs, fs)
    w = es.mean / np.linalg.norm(es.mean)
    Ls, _, _ = T.play_many(dev, *lin(feats, w), 20000, 10**9, False, a.height)
    L, _, _ = T.play_many(dev, *lin(feats, w), 100000, 10**9, False, 20)
    r = {"features": feats, "weights": [float(v) for v in w], "short_median": float(np.median(Ls)),
         "full_median": float(np.median(L)), "full_at_cap": int((L >= 100000).sum()), "full_min": int(L.min()), "n": 32}
    res.append(r); print(json.dumps(r), flush=True)
res.sort(key=lambda r: (-r["full_at_cap"], -r["full_median"]))
json.dump(res, open(a.out or f"results/search_{'+'.join(base)}.json", "w"), indent=1)

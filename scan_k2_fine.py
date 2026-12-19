"""Finer pass for the best feature pairs from scan_small.py: 1-degree steps on a 10-row board
(32 dev seeds), then the best angle of each pair on the full board (32 dev seeds, 100,000 cap)."""
import json, sys
import numpy as np
import tetris as T
from scan_small import lin  # noqa (re-import is cheap; scan_small's main guarded below)

top = json.load(open("results/scan_k2.json"))[:int(sys.argv[1]) if len(sys.argv) > 1 else 8]
dev = np.arange(90000, 90032)
out = []
for r in top:
    a, b = r["features"]; d0 = r["deg"]
    best = None
    for deg in np.arange(d0 - 30, d0 + 30.01, 1.0):
        th = np.radians(deg); w = [float(np.cos(th)), float(np.sin(th))]
        L, _, _ = T.play_many(dev, *lin([a, b], w), 20000, 10**9, False, 10)
        m = float(np.mean(np.log1p(L)))
        if best is None or m > best[0]:
            best = (m, float(np.median(L)), w, float(deg))
    L, _, _ = T.play_many(dev, *lin([a, b], best[2]), 100000, 10**9, False, 20)
    rec = {"features": [a, b], "weights": best[2], "deg": best[3], "h10_median": best[1],
           "full_median": float(np.median(L)), "full_at_cap": int((L >= 100000).sum()), "full_min": int(L.min()), "n": len(dev)}
    out.append(rec); print(rec, flush=True)
json.dump(out, open("results/scan_k2_fine.json", "w"), indent=1)

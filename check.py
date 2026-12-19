"""Play a Tetris policy on unseen games and count how many reach the line cap without topping out.

  python check.py                          # the 3-number AI: 10 games to 10,000 lines (about a minute)
  python check.py --games 100 --cap 100000 # the full headline check on the test games (much longer)
  python check.py runs/<your run>.json     # any policy written by evolve.py / prune.py

Games are seeds 200,000+ (never used for training or selection). Read-only: unlike evaluate.py it
does not write to the test ledger.
"""
import argparse, time
import numpy as np
import tetris as T
from policy import load

ap = argparse.ArgumentParser()
ap.add_argument("policy", nargs="?", default="smallest.json")
ap.add_argument("--games", type=int, default=10)
ap.add_argument("--cap", type=int, default=10000)
ap.add_argument("--start", type=int, default=200000)
a = ap.parse_args()

model, v = load(a.policy)
d = model.to_json(v)
if d["kind"] == "lin":
    terms = " ".join(f"{w:+g}·{f}" for f, w in zip(d["features"], d["weights"]) if w != 0)
    print(f"{a.policy}: {int(np.count_nonzero(v))} numbers\n  score = {terms}")
else:
    print(f"{a.policy}: {d['kind']} net, {int(np.count_nonzero(v))} numbers")
seeds = np.arange(a.start, a.start + a.games)
t0 = time.time()
L, P, Tp = T.run(model.args(v), seeds, cap_lines=a.cap)
print(f"games {seeds[0]:,}-{seeds[-1]:,}: {int((L >= a.cap).sum())}/{len(L)} reached {a.cap:,} lines "
      f"without topping out (median {np.median(L):,.0f}, worst {int(L.min()):,})  [{time.time() - t0:.0f}s]")

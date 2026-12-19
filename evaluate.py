"""Full-board evaluation: lines before top-out (capped) on a seed block. Every run is appended to
results/evals.jsonl. The test block refuses a policy that has already been tested (test-once rule)
or that has not hit the cap on all 100 selection seeds.

  evaluate.py policy.json --block sel|test|stress [--n 100] [--start S] [--cap 100000]
"""
import argparse, hashlib, json, os, time
import numpy as np
import tetris as T
from policy import load

BLOCKS = {"sel": 100000, "test": 200000, "stress": 300000, "train": 0}
ap = argparse.ArgumentParser()
ap.add_argument("policy")
ap.add_argument("--block", required=True, choices=list(BLOCKS))
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--start", type=int, default=None)
ap.add_argument("--cap", type=int, default=100000)
ap.add_argument("--name", default="")
ap.add_argument("--force", action="store_true", help="hand rules only: no trained weights, test-once does not apply")
a = ap.parse_args()

model, v = load(a.policy)
pj = model.to_json(v)
key = hashlib.sha1(json.dumps(pj, sort_keys=True).encode()).hexdigest()[:12]
os.makedirs("results", exist_ok=True)
ledger = "results/evals.jsonl"
prev = [json.loads(l) for l in open(ledger)] if os.path.exists(ledger) else []
if a.block == "test" and not a.force:
    if any(p["key"] == key and p["block"] == "test" for p in prev):
        raise SystemExit(f"REFUSED: {key} already scored on test")
    ok = [p for p in prev if p["key"] == key and p["block"] == "sel" and p["n"] >= 100 and p["at_cap"] == p["n"]
          and p["cap"] >= 100000]
    if not ok:
        raise SystemExit(f"REFUSED: {key} has not hit the cap on all 100 selection seeds")
start = BLOCKS[a.block] if a.start is None else a.start
seeds = np.arange(start, start + a.n)
t = time.time()
L, P, Tp = T.run(model.args(v), seeds, cap_lines=a.cap)
rec = {"time": time.strftime("%Y-%m-%d %H:%M"), "key": key, "name": a.name or os.path.basename(a.policy),
       "policy_file": a.policy, "nonzero": int(np.count_nonzero(v)), "block": a.block, "start": int(start), "n": a.n,
       "cap": a.cap, "at_cap": int((L >= a.cap).sum()), "topped_out": int(Tp.sum()), "median": float(np.median(L)),
       "min": int(L.min()), "mean": float(L.mean()), "seconds": round(time.time() - t, 1),
       "lines": L.tolist() if a.n <= 2000 else None,
       "failed_seeds": seeds[L < a.cap].tolist()[:200]}
with open(ledger, "a") as f:
    f.write(json.dumps(rec) + "\n")
print(json.dumps({k: rec[k] for k in rec if k != "lines"}))

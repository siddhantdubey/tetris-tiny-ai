"""Quick full-board check on dev seeds (not selection, not test): fullcheck.py policy.json [n] [cap]"""
import sys, json, numpy as np, tetris as T
from policy import load
m, v = load(sys.argv[1]); n = int(sys.argv[2]) if len(sys.argv) > 2 else 32; cap = int(sys.argv[3]) if len(sys.argv) > 3 else 100000
L, P, Tp = T.run(m.args(v), np.arange(90000, 90000 + n), cap_lines=cap)
print(json.dumps({"policy": sys.argv[1], "nz": int(np.count_nonzero(v)), "n": n, "cap": cap, "at_cap": int((L >= cap).sum()),
                  "median": float(np.median(L)), "min": int(L.min())}), flush=True)

"""Exhaustive search over tiny linear scorers (track A).
k=1: every feature, both signs. k=2: every pair, weight direction on a 5-degree circle (only the ratio
matters for an argmax). Scored on dev seeds on the short board; the best of each pair is then
re-scored on the full board. Output: results/scan_k1.json, results/scan_k2.json."""
import itertools, json, sys, time
import numpy as np
import tetris as T

H = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 8
dev = np.arange(90000, 90024)
full_seeds = np.arange(90000, 90016)


def lin(feats, w):
    v = np.zeros(T.NF)
    for f, x in zip(feats, w):
        v[T.FEATURES.index(f)] = x
    return (0, v, T.EMPTY_W1, T.EMPTY_B1, T.EMPTY_W2, 1)


def fit(feats, w, h, seeds, cap):
    L, _, _ = T.play_many(seeds, *lin(feats, w), cap, 10**9, False, h)
    return float(np.mean(np.log1p(L))), float(np.median(L))


if __name__ == "__main__":
    out1 = []
    for f in T.FEATURES:
        for s in (1.0, -1.0):
            m, med = fit([f], [s], 20, full_seeds, 100000)
            out1.append({"features": [f], "weights": [s], "full_meanlog": m, "full_median": med})
    out1.sort(key=lambda r: -r["full_meanlog"])
    json.dump(out1, open("results/scan_k1.json", "w"), indent=1)
    print("k1 best", out1[:3], flush=True)

    out2 = []
    t = time.time()
    for a, b in itertools.combinations(T.FEATURES, 2):
        best = None
        for deg in range(0, 360, 5):
            th = np.radians(deg)
            w = [float(np.cos(th)), float(np.sin(th))]
            m, med = fit([a, b], w, H, dev, 20000)
            if best is None or m > best[0]:
                best = (m, med, w, deg)
        m2, med2 = fit([a, b], best[2], 20, full_seeds, 100000)
        out2.append({"features": [a, b], "weights": best[2], "deg": best[3], "short_meanlog": best[0],
                     "short_median": best[1], "full_meanlog": m2, "full_median": med2})
        print(a, b, best[3], f"short med {best[1]:.0f}", f"full med {med2:.0f}", f"{time.time()-t:.0f}s", flush=True)
    out2.sort(key=lambda r: -r["full_meanlog"])
    json.dump(out2, open("results/scan_k2.json", "w"), indent=1)
    print("k2 best", out2[:3])

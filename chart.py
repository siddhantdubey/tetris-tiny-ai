"""ladder-chart.png: games (of 100 held-out) that reach 100,000 lines against the number of learned
numbers. Test result where tested, otherwise selection (hollow marker). Hand rules (0 learned numbers)
are listed in a side panel."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C_A, C_Q, C_B, C_HAND = "#2a78d6", "#8fb8ea", "#1baf7a", "#eb6834"
rows = list(csv.DictReader(open("LADDER.csv")))

fig, (ax, side) = plt.subplots(1, 2, figsize=(11.5, 6.2), dpi=160, facecolor=SURF,
                               gridspec_kw={"width_ratios": [3.2, 1.25]})
for a in (ax, side):
    a.set_facecolor(SURF)
labels = []
for r in rows:
    if r["track"] == "hand rule":
        continue
    n = int(r["params"])
    tested = r["test_at_cap"] != ""
    y = int(r["test_at_cap"]) if tested else int(r["selection"].split("/")[0]) if r["selection"] else None
    if y is None or (not tested and y == 100):
        continue   # untested rungs that passed selection (the 9-feature one) are left off
    quant = "integers" in r["policy"]
    c = C_B if r["track"].startswith("B") else (C_Q if quant else C_A)
    passed = r["passes"] == "yes"
    mk = "D" if quant else "o"
    ax.scatter([n], [y], s=120 if not quant else 80, marker=mk, facecolor=c if passed else SURF, edgecolor=c,
               linewidth=2.2, zorder=4)
    labels.append((n, y, r, tested))
SPOT = {"HEADLINE": ("3 numbers as 10-bit integers −440 −511 −195:\n100/100 on test  ✓  (float version also 100/100)", (5.2, 84)),
        "4-bit": ("same 3 rounded to 4-bit −6 −7 −3: 99/100 on test", (5.2, 70)),
        "3-bit": ("rounded to 3-bit −3 −3 −1: 99/100 on selection", (5.2, 61))}
for n, y, r, tested in labels:
    p = r["policy"].replace("linear, ", "")
    hit = [k for k in SPOT if k in p]
    if hit:
        txt, xy = SPOT[hit[0]]
        ax.annotate(txt, (n, y), xytext=xy, textcoords="data", fontsize=8.6, color=INK2,
                    arrowprops={"arrowstyle": "-", "color": GRID, "lw": 1})
        continue
    if "(float)" in p:
        continue
    if "best 2" in p:
        txt, off = "best 2 numbers: 42/100 (selection)", (12, -4)
    elif r["track"].startswith("B"):
        ax.annotate("raw heights, no hand features:\n17-number shared net, " + f"{y}/100" + ("" if tested else " on selection"),
                    (n, y), xytext=(8.2, 45), textcoords="data", fontsize=8.6, color=INK2,
                    arrowprops={"arrowstyle": "-", "color": GRID, "lw": 1})
        continue
    else:
        txt, off = p, (-22, 12)
    ax.annotate(txt, (n, y), xytext=off, textcoords="offset points", fontsize=8.6, color=INK2)
ax.set_xscale("log")
ax.set_xticks([1, 2, 3, 4, 7, 11, 17, 30, 60])
ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlim(1.6, 26 if any(r["track"].startswith("B") for _, _, r, _ in labels) else 14)
ax.set_ylim(-5, 112)
ax.set_xlabel("learned numbers (log scale)", color=INK2)
ax.set_ylabel("held-out games reaching 100,000 lines (of 100)", color=INK2)
ax.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set_title("Tetris: smallest AI that clears 100,000 lines on every held-out game", loc="left", color=INK, fontsize=12.5)
ax.text(0.01, 0.02, "filled = passed test (100/100) · hollow = failed test or selection · diamond = integer rounding of the 3-feature weights\n"
        "blue = weights over hand-written features · green = network over raw column heights",
        transform=ax.transAxes, fontsize=7.6, color=INK2)
side.axis("off")
side.set_title("hand-written rules (0 learned numbers)\ntest games reaching 100,000 · median lines", loc="left", fontsize=9.5, color=INK)
hand = [r for r in rows if r["track"] == "hand rule"]
hand.sort(key=lambda r: -float(r["test_median"] or 0))
for i, r in enumerate(hand):
    side.text(0.0, 0.88 - i * 0.13, r["policy"], fontsize=8.6, color=C_HAND, transform=side.transAxes)
    side.text(0.0, 0.83 - i * 0.13, f"{r['test_at_cap']}/100 · median {float(r['test_median']):,.0f}", fontsize=8.6, color=INK2,
              transform=side.transAxes)
fig.tight_layout()
fig.savefig("ladder-chart.png", facecolor=SURF)
print("ladder-chart.png")

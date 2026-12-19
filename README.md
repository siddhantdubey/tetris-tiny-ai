# tetris-tiny-ai: an AI that plays Tetris "forever" with 3 numbers

<img src="media/play.gif" width="280" align="right" alt="The 3-number AI playing Tetris">

How small can an AI be and still play Tetris forever? **3 numbers.** For each piece it tries every rotation and
column, scores the board each one would leave, and takes the best:

```
score = −440 × landing height  − 511 × column transitions  − 195 × wells
```

It cleared **100,000 lines without topping out in 100 out of 100 unseen games**. The 3 numbers were found with
neuroevolution (CMA-ES) and pruning, on a CPU, in a 10×20 Tetris written for this project (`tetris.py`, 7-bag
randomizer, no preview; rules and feature definitions in [GAME.md](GAME.md)).

The fine print: the three board measurements are hand-written code, so "the AI is 3 numbers" means the learned part
is 3 numbers. It also isn't literally unbeatable: on 2,000 more games it topped out 13 times, about once every
15 million lines.

## Run it

```bash
pip install -r requirements.txt
python check.py                                                  # the 3-number AI on 10 unseen games (seconds)
python evolve.py --feats all --height 8 --minutes 10 --out runs/all11.json   # train your own (11 weights)
```

`python check.py --games 100 --cap 100000` reproduces the headline: 100/100 games to 100,000 lines (32 s on an 8-core laptop). To shrink your 11-weight AI the way the
3-number one was found, prune it one weight at a time, re-tuning after each removal (roughly 5 minutes per step):

```bash
python prune.py runs/all11.json --height 7 --out runs/prune     # writes runs/prune_nz10.json ... runs/prune_nz1.json
python check.py runs/prune_nz3.json
```

Training scores a policy by mean log(lines) on a **short** board (7–8 rows): on the full 20-row board every decent
policy reaches any cap you can afford, so there is nothing to learn from. On the 8-row board the 11-weight AI beat
the published El-Tetris weights within 3 minutes (median 4,338 lines vs 2,656).

## Results

| policy | numbers | unseen games reaching 100,000 lines (of 100) |
|---|---|---|
| "place where the stack stays lowest" | 0 | 0 (median 11 lines) |
| "fewest holes, then flattest" (best hand rule) | 0 | 0 (median 8,372 lines) |
| best pair of features (every pair scanned) | 2 | 42 (selection games) |
| **landing height, column transitions, wells** | **3** | **100** |
| same, as 10-bit integers (4 bytes) | 3 | 100 |
| same, as 4-bit integers | 3 | 99 |
| + row transitions | 4 | 100, and 1,000 / 1,000 stress |
| all 11 features | 11 | 100 |

- **3 is the smallest found; 2 is clearly not enough.** The 4-number version is the one I'd call reliable: no
  top-outs in 1,000 stress games, where the 3-number one had 5.
- **Without hand-written features it's harder.** Networks reading only the raw column heights and hole count never
  passed: the best, a 17-number weight-shared net, reached 100,000 lines in 98 of 100 selection games.

Full results, test-set discipline and caveats: [FINDINGS.md](FINDINGS.md). Every rung: [LADDER.csv](LADDER.csv).

![The size ladder](ladder-chart.png)

## Files

| file | what it does |
|---|---|
| `tetris.py` | the game and the 11 board features (numba); `T.run` plays many games in parallel |
| `policy.py` | linear scorers and the small raw-heights networks |
| `evolve.py`, `prune.py` | CMA-ES training on a short board; greedy pruning with re-tuning |
| `check.py`, `fullcheck.py`, `evaluate.py` | scoring (`evaluate.py` enforces test-once and logs to `results/evals.jsonl`) |
| `quantize.py`, `scan_small.py`, `scan_k2_fine.py`, `search_k.py` | integer versions; the 1- and 2-feature scans |
| `runs/` | the original 11-weight runs, every pruning step (`PA_nz*.json`), integer versions, El-Tetris weights |
| `hand/` | the hand-written rules |
| `render.py` | renders a replay video (`python render.py play smallest.json`, needs ffmpeg) |

MIT license. Tetris is a trademark of The Tetris Company; this is an independent clone with no affiliation.

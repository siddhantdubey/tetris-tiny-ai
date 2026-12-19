# Findings: how small can an AI be and still play Tetris forever?

**"Plays forever"** means clearing 100,000 lines without topping out, on each of 100 held-out games. The game is our own 10×20 Tetris with a 7-bag randomizer, no preview and placement-level control (`GAME.md`).

**Seeds:**
- training: 0–89,999
- dev: 90,000+
- selection: 100,000–100,099
- **test: 200,000–200,099**
- stress: 300,000+

Every test evaluation is in `results/evals.jsonl`, which refuses a second test of the same weights. Every rung is in `LADDER.csv`.

## Headline: this AI is 3 numbers. It cleared 100,000 lines on 100 out of 100 unseen games without topping out once.

For each piece the AI tries every rotation and column, scores the board each one would leave, and takes the highest score:

```
score = −440 × landing height  − 511 × column transitions  − 195 × wells
```

| check | result |
|---|---|
| Test, seeds 200,000–200,099, 100,000-line cap | **100 / 100** at the cap (scored once) |
| Selection, seeds 100,000–100,099 | 100 / 100 |
| Stress, 2,000 fresh games (300,000–301,999) | **1,987 / 2,000** at the cap. 13 topped out, between 9,329 and 87,966 lines |
| Size | **3 numbers**, 10-bit integers = 30 bits (4 bytes). 12 B as float32. |

**Caveats:**
- **The three measurements are hand-written code.** Landing height, column transitions and wells are defined in `GAME.md`. "The AI is 3 numbers" means the learned part is 3 numbers; the measurements and the "try every placement" loop are fixed code around it. Track B (below) is the attempt without hand features.
- **Only the ratios matter.** Multiplying all three by any positive number gives the same moves, so there are really 2 free numbers.
- **The integers are a rounding of the float weights** found by pruning (−0.660, −0.768, −0.293). On the check (10 dev games × 20,000 pieces) they play every placement identically to the float version. Both versions passed selection and test 100/100.
- **It does top out sometimes, and the 100/100 test was partly luck.**
  - In the stress games it topped out 13 times in about 199 M lines, roughly once every 15 M lines, or 1 game in 150 before 100,000.
  - The failures are spread fairly evenly between 9,000 and 88,000 lines, as you'd expect from a small, steady risk per piece.
  - With P(reach 100,000) ≈ 0.9935 per game, passing 100 of 100 happens only about 52% of the time (0.9935^100). The same lesson as flappy-tiny's 2×32: a 100-game test can't tell 99.4% from 100%.
- **"Forever" is a cap.** 100,000 lines is about 250,000 pieces, about 16 minutes at the page's 100× speed (27 hours at 1×).

---

### 1. The ladder (track A: weights over hand-written features)

| policy | numbers | selection (of 100) | test (of 100) |
|---|---|---|---|
| linear over all 11 features | 11 | 100 | **100** |
| pruned to 9 | 9 | 100 | not tested |
| pruned to 7 | 7 | 100 | **100** |
| pruned to 4 (landing, row transitions, column transitions, wells) | 4 | 100 | **100** |
| **pruned to 3 (landing, column transitions, wells)** | **3** | 100 | **100** |
| 3, as 10-bit integers −440, −511, −195 (headline) | 3 | 100 | **100** |
| 3, as 4-bit integers −6, −7, −3 | 3 | 100 | **99** (topped out at 90,614 lines) |
| 3, as 3-bit integers −3, −3, −1 | 3 | 99 (topped out at 5,977) | not tested |
| best 2 (bumpiness : rows with holes, exhaustive angle scan) | 2 | **42** (58 top-outs, min 2,069) | not tested |
| best 1 (lowest landing height) | 1 | — | median 24.5 lines on 16 dev games |

- **3 is the smallest found; 2 is clearly not enough.** For two features, the angle between the two weights is the only free parameter. I scanned it at 5° for all 55 feature pairs, then at 1° around the best six. The best pair reaches the cap in 42 of 100 selection games.
- **The fourth number buys reliability.** Stress on the same fresh games 300,000–300,999:
  - 3 numbers: 5 top-outs (13 in 2,000 overall)
  - 4 numbers: **1,000/1,000**, no top-outs
  - 11 numbers: **1,000/1,000**, no top-outs

  The 3-number AI is the smallest that meets the bar. The 4-number one (adding row transitions) is the one I'd call reliable.
- **Rounding hurts before size does.** The 4-bit integers lose 1 game in 100 on test, and the 3-bit ones lose 1 in 100 on selection. The float or 10-bit weights lost none.

### 2. You do need the AI: no hand-written rule comes close

All hand rules have zero tuned constants and were scored on the same 100 test games. Lexicographic rules like "fewest holes, then flattest" are written as weights that differ by 1,000×, and ties go to the first placement in enumeration order.

| rule | games reaching 100,000 | median lines | min |
|---|---|---|---|
| "place where the stack stays lowest" (the obvious greedy rule) | 0 | 11 | 3 |
| "place the piece as low as possible" | 0 | 19 | 3 |
| "fewest holes, then lowest stack" | 0 | 30 | 4 |
| "fewest holes, then lowest, then flattest" | 0 | 145 | 20 |
| "fewest holes, then flattest, then lowest" | 0 | 2,160 | 62 |
| **"fewest holes, then flattest"** | **0** | **8,372** | 5 |

- The greedy "keep the stack low" rule dies in about 11 lines: it happily buries holes.
- "Fewest holes, then flattest" is surprisingly good (median 8,372, mean 12,688) but never reaches 100,000.
- The 3-number AI uses neither holes nor flatness directly. Column transitions count every filled↔empty switch up a column, so they charge for holes and for overhangs.

### 3. Pruning vs. evolving small directly

The 3-number AI came from pruning, the same pipeline as flappy-tiny:

1. **Evolve big.** CMA-ES over all 11 features, scored by mean log(lines) on a short board (8 rows, then 7). On the full board the training signal saturates: everything decent clears 100,000. Within 3 minutes it beat the published El-Tetris weights on the short board.
2. **Prune.** Zero one weight at a time, keeping whichever removal hurts the short-board score least, then re-tune the survivors with 30 CMA-ES generations (`prune.py`). Order removed:
   1. rows with holes
   2. max height
   3. eroded cells
   4. bumpiness
   5. lines
   6. holes
   7. aggregate height
   8. row transitions

   That left landing height, column transitions and wells. Pruning further (wells, then column transitions) collapses.
3. **Check on the full board.** The 6-, 5-, 4- and 3-weight rungs all reached the cap on 32/32 dev games. Then selection, then test, once each.

Direct search of 3-feature subsets (CMA-ES on a 10-row board, partial run cut short when the machine overloaded): landing + column transitions + eroded cells 0/32 at the cap; bumpiness + rows with holes + eroded cells 20/32. Picking the right 3 matters more than tuning them, and pruning found the right 3.

### 4. Quantization

| policy | float32 | int8 | smallest identical fixed point |
|---|---|---|---|
| 11 features | 44 B | 11 B, not identical | 15-bit (21 B) |
| 7 | 28 B | 7 B, not identical | 13-bit (12 B) |
| 4 | 16 B | 4 B, not identical | 12-bit (6 B) |
| **3** | 12 B | 3 B, not identical | **10-bit (4 B)** |

"Identical" = the same placement for every piece on 10 dev games × 20,000 pieces. A linear argmax needs no scale factor, so the formats are plain signed integers. Not identical isn't the same as not passing: the 4-bit version still cleared the cap in 99/100 test games. The smallest version that **passed** everything is the 10-bit one.

### 5. Which inputs matter

- **Column transitions** carries the most weight in every rung from 11 down to 3. Holes, rows with holes and bumpiness all go once it is there.
- **Landing height** is the last feature standing. Alone it is the greedy "place low" rule (median 24.5 lines).
- **Wells** (one-wide gaps, penalised by depth) is the third. Removing it drops the 7-row dev score from 4.83 to 3.12 mean log lines. For comparison, going from 4 features to 3 cost 6.18 → 4.83 on 7 rows, yet both still clear 100,000 on 20 rows.
- The pruning order is in §3, and `runs/PA.log` has the score after every step.

### 6. Track B: no hand features (raw column heights + hole count)

Inputs: the 10 column heights and the hole count of the board after each candidate placement, nothing else. **No raw-heights network passed within the night.** The closest is a 17-number weight-shared net: 4 tanh units, each reading two neighbouring column heights, slid across the board, plus a holes weight. It reached 100,000 lines on **98 of 100** selection games (2 top-outs, min 41,143), so by the pre-registered rule it was never tested. Later fine-tunes of it scored 96 and 95.

| network | numbers | how it was trained | full-board dev games reaching 100,000 (of 32) |
|---|---|---|---|
| dense, 4 tanh units | 52 | CMA-ES from scratch, 8 rows | stuck at ~19 lines (median) |
| dense, 8 / 12 / 3 units | 104 / 156 / 39 | from scratch, 20 rows, σ up to 2 | 15–22 lines |
| dense, 48 frozen random units, output only | 48 evolved | from scratch | 7 lines |
| shared, 2 units over neighbouring pairs | 9 | from scratch, then 10 rows / full board | 0 (median 2,065), later 1 (median 22,552) |
| shared, 4 units over pairs | 17 | from scratch, full board, then 17 → 13 → 10 rows | 7 → 16 → **29** (min 35,455), then 9 after over-training on 10 rows |
| same, restarted from the 29/32 snapshot on a fixed 13-row board | 17 | | **32** → selection **98/100** (2 top-outs, min 41,143): fails |
| fine-tunes of that net (12 rows; 13 rows at a 40,000 cap; 24 games/gen) | 17 | | 31, 31, 31 → selection 96/100 and 95/100 |
| shared, 8 units, fine-tuned on 13 rows | 33 | | 26 |
| shared, 4 units over 3-column windows | 21 | warm start from the 17 | **27** (min 55,337) |
| shared, 8 units over pairs | 33 | from scratch, full board, then 16 → 11 rows | 17 → **28** (min 48,875) |

- **Dense nets on raw heights never got off the ground.** Every run converged to "fewest holes, then lowest", which can't see bumpiness, and died in ~20 lines.
- **Is it the inputs or the search? The search.** A hand-built dense net over the same inputs is 19 tanh units: two per neighbouring column pair computing a saturating |h_i − h_{i+1}| penalty, plus holes. It gets a median of 38,646 lines (16 dev games). The same pair unit shared across all 9 pairs (9 hand-set numbers) reached 100,000 on 16/16 dev games.
- **Weight sharing is what made evolution work.** A "convolutional" net that slides the same few units across neighbouring column heights is an architectural prior (translation invariance), not a hand feature, but it is a design choice and is reported as such. From scratch it reached a 3,000-line cap on the full board in 2 minutes.
- **The last 10% is the hard part.** Short-board fitness (10–13 rows) gets these nets to ~85–90% of full-board games reaching 100,000. Past that it overfits the short board: one net fell from 29/32 to 9/32 with more training. A full-board fitness at a 100,000 cap costs ~10 CPU-minutes per candidate, far beyond the night's budget.
- **Per game it's about 95–98%, against 99.35% for the 3-number linear scorer.** So the honest Track B answer is "not found within the night": the smallest raw-heights net found wins ~49 of 50 games of 100,000 lines.
- **Bigger evolves faster here too.** The 33-number shared net went from random to 17/32 in 15 minutes. The 9-number one never got past 1/32.

---

## Methods and caveats

- **Game:** `tetris.py` (numba), about 15 µs of CPU per piece for a linear policy. The browser port matches it placement for placement: a cross-check covered about 1.0 M placements across 5 policies with 0 mismatches.
- **Training signal:** mean log(1 + lines) on a short board (7–12 rows), because on 20 rows every decent policy reaches any cap you can afford. Weights are normalised to unit length (only the direction matters for an argmax).
- **Test discipline:** the rule (selection 100/100 → test once) was written down before any test, and `evaluate.py` enforces it. Four variants of the 3-feature lineage reached test (float, 10-bit, 4-bit) or were stopped at selection (3-bit). Each was scored once, but they are related tries, not independent ones. The 4-bit failure is reported as a failure.
- **Hand rules** were evaluated directly on test: they have no trained weights.
- **Limits:**
  - One shared 6-core machine.
  - Pruning was one lineage, one seed.
  - Direct 3-feature search was partial.
  - "Not found" means not found within the night.

**In one line:** this AI is 3 numbers and cleared 100,000 lines in 100 out of 100 unseen games of Tetris. Fine print: on 2,000 more games it topped out 13 times, about once every 15 million lines. The three board measurements it weighs are hand-written code.

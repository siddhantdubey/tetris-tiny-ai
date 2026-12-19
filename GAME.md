# The game

Our own deterministic Tetris, written for this project (`tetris.py`, numba).

| | |
|---|---|
| Board | 10 columns × 20 rows. Row 0 is the bottom. |
| Pieces | The 7 tetrominoes I, O, T, S, Z, J, L. |
| Orientations | Spawn shape plus clockwise rotations, duplicates removed: I 2, O 1, T 4, S 2, Z 2, J 4, L 4 (19 total). Table in `tetris.py` (`ORIENTS`). |
| Randomizer | 7-bag. Each bag is [I, O, T, S, Z, J, L] shuffled by Fisher–Yates (`j = u32() % (i+1)` for `i = 6…1`) and dealt in order. `u32` is mulberry32 with the seed as the initial 32-bit state, so a seed means the same piece sequence in Python and JS. |
| Preview | None. The player sees only the current piece. |
| Control | Placement level: choose an orientation and a column (the piece's leftmost cell). The piece drops straight down from above the board and stops on the first collision. No sliding under overhangs, no spins, no gravity timer. This is the standard setup in Tetris AI research. |
| Legal placement | Every cell of the landed piece is inside the 20 rows (checked before line clears). |
| Top out | The current piece has no legal placement. |
| Line clears | Any full row is removed and the rows above move down. Lines are counted, nothing else (no score multipliers). |
| "Plays forever" | 100,000 lines without topping out. |

## Features (track A only)

All computed on the board after the piece lands and lines clear, except where noted. Heights are the row above the highest filled cell in each column (0 for an empty column).

| feature | definition |
|---|---|
| landing_height | row of the piece's lowest cell + (piece height − 1) / 2, before clearing |
| eroded_cells | lines cleared × cells of this piece that were in those lines |
| row_transitions | filled/empty changes along each of the 20 rows, with both walls counted as filled |
| col_transitions | filled/empty changes up each column, with the floor counted as filled and above the top as empty |
| holes | empty cells with a filled cell somewhere above them in the same column |
| wells | per column, scanning down from the top: each empty cell whose left and right neighbours are filled (walls count) extends a run; a run of depth d adds 1 + 2 + … + d |
| aggregate_height | sum of the 10 column heights |
| bumpiness | sum of \|height difference\| between neighbouring columns |
| lines | lines cleared by this placement |
| max_height | tallest column |
| rows_with_holes | rows containing at least one hole |

## Raw inputs (track B)

The 10 column heights and the hole count of the board after placement, each divided by 10.

## Policies

A policy scores every legal placement and takes the highest. Ties go to the first in enumeration order: orientation index (as in `ORIENTS`), then leftmost column first.

# Nonogram solver — make.fun bounty entry

Entry for make.fun's **"Build the best nonogram solver, 2 December 2026"**
(competition `nonogram-solver-01-run-20261202`, $150 in USDC).

## What it does

`main.ts` answers all 10 instances of a set in one run (`node /bot/main.ts`):
it reads `/input/<id>/puzzle.txt` and writes `/output/<id>/solution.txt`
(`MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` override the paths for local runs).

## Method

Exact solving, no guessing from data, no network, no dependencies:

1. **Line solving** — forward/backward dynamic programming over each
   row/column's block placements, iterated to a fixed point. Every cell all
   placements agree on is fixed; a line with no placement is a contradiction.
   A complete line is also checked against its clue, so a line completed by
   branching or decimation can never slip through unchecked.
2. **Small/medium puzzles (≤2500 cells): probing + DFS** — every unknown
   cell is tried filled and empty (with line solving); a value that
   contradicts is ruled out, and cells both trials agree on are kept. Then
   depth-first search with propagation at every node, branching on the first
   unknown cell of the line with the fewest unknown cells.
3. **Large puzzles (>2500 cells): belief propagation + decimation + DFS** —
   the generator's large puzzles are probe-resistant (a full probe pass
   settles almost nothing), so they use loopy belief propagation instead:
   weighted forward/backward DP gives per-cell beliefs (proper cavity
   messages, so no self-feedback), and the most confident cells
   (belief ≥ 0.9999) are fixed in batches of up to 300, with rollback to
   the single most confident cell when a batch contradicts. Once no cell is
   confident, a placement-branching DFS finishes the remaining core, with
   placements ordered by the BP beliefs. Beliefs above 0.99 are right
   ~99–100% of the time on held-out generated puzzles, so the 0.9999
   threshold keeps wrong fixes rare.

All budgets are counted in work (line solves and fixed BP rounds), never
wall clock, so two executions write identical bytes. Budget per puzzle by
size (cells): small (≤1000) 20k, medium (≤2500) 150k, large (>2500) 100k
line solves, with a 900k global cap across the set. An unsolved puzzle is
answered with its propagated partial grid (unknown cells empty) — always a
valid answer in the stated format.

## Results (practice set, kit `grade-local --driver process --worktree`)

- **Score: 1,000,000 / 1,000,000** (10 of 10 puzzles solved: i001–i010)
- House baseline line-guess 1.0.0 scores 200,000 on the same set
- Runtime ≈ 17 s per run locally (limit 60 s); two runs byte-identical
  (L1 regrade reproduced byte for byte)

## Local check

```sh
mkdir -p out && MAKEFUN_INPUT_DIR=<kit>/practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

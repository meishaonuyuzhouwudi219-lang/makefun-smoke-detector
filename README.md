# Sliding 15-Puzzle Blitz: Fastest Solver

[![make.fun](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012.svg)](https://make.fun/bounty/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)
[![rank](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/meishaonuyuzhouwudi219-lang/makefun-smoke-detector/rank.svg)](https://make.fun/bounty/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)
[![reward](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/meishaonuyuzhouwudi219-lang/makefun-smoke-detector/reward.svg)](https://make.fun/bounty/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/reward?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)

Fast exact Python 3.13 solver (standard library only) for the 4x4 sliding 15-puzzle. Given one or more solvable 4x4 boards (goal `1..15, 0` in row-major order), it computes the exact minimum number of single-tile slides for each board using IDA* with precomputed Manhattan distance tables, incremental linear conflicts, lazy Walking Distance (WD) tables, immediate reversal pruning, move ordering, and a transposition table.

## How to Run

### Standard Input / Output

When `/input` does not contain an input file, `main.py` reads back-to-back 4x4 boards from standard input and prints one optimal slide count per line:

```bash
python3 main.py <<'EOF'
2 3 7 4
1 5 0 8
9 6 10 12
13 14 11 15
EOF
```

Expected output:

```text
9
```

### Container / Directory Mode

When an input file `/input/<id>.in` is present, `main.py` reads it automatically and writes the answers to `/output/<id>.out` (creating `/output` if needed):

```bash
python3 main.py
```

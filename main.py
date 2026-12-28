#!/usr/bin/env python3
"""Exact solver for the 4x4 Sliding 15-Puzzle.

Uses IDA* with:
- Precomputed tile goal positions and Manhattan distance tables
- Incremental Manhattan distance and row/column linear conflict updates
  via precomputed 12-bit line-conflict lookup tables
- Lazy Walking Distance (WD) pattern database (24,964 states) combined
  admissibly per axis: max(WD_v, MD_v + LC_r) + max(WD_h, MD_h + LC_c)
- Immediate reversal pruning, two-bucket move ordering (improving moves
  before detour moves), and an exact 64-bit board-state transposition table
"""

from pathlib import Path
import sys

# Precomputed goal positions for tiles 1..15 (index 0 is the blank tile).
GOAL_POS: tuple[int, ...] = (-1,) + tuple(range(15))
GOAL_ROW: tuple[int, ...] = (-1,) + tuple((t - 1) >> 2 for t in range(1, 16))
GOAL_COL: tuple[int, ...] = (-1,) + tuple((t - 1) & 3 for t in range(1, 16))

# Precomputed Manhattan distance tables:
# MD_TABLE[tile][pos], MD_ROW[tile][row], MD_COL[tile][col]
MD_ROW: tuple[tuple[int, ...], ...] = ((0, 0, 0, 0),) + tuple(
    tuple(abs(r - GOAL_ROW[t]) for r in range(4)) for t in range(1, 16)
)
MD_COL: tuple[tuple[int, ...], ...] = ((0, 0, 0, 0),) + tuple(
    tuple(abs(c - GOAL_COL[t]) for c in range(4)) for t in range(1, 16)
)
MD_TABLE: tuple[tuple[int, ...], ...] = (tuple(0 for _ in range(16)),) + tuple(
    tuple(MD_ROW[t][pos >> 2] + MD_COL[t][pos & 3] for pos in range(16))
    for t in range(1, 16)
)

# Exact 64-bit packed board key contribution: tile t at cell pos occupies 4 bits.
SHIFT_TILE: tuple[tuple[int, ...], ...] = tuple(
    tuple(t << (pos << 2) for t in range(16)) for pos in range(16)
)

# 12-bit line encoding (3 bits per cell) for O(1) linear conflict lookup.
SHIFT3: tuple[int, ...] = (9, 6, 3, 0)
CLEAR_MASK: tuple[int, ...] = (
    0xFFF ^ (7 << 9),
    0xFFF ^ (7 << 6),
    0xFFF ^ (7 << 3),
    0xFFF ^ 7,
)

# ROW_CODE[r][t] = goal_col[t] + 1 (1..4) if tile t belongs in row r, else 0.
ROW_CODE: tuple[tuple[int, ...], ...] = tuple(
    tuple(
        (GOAL_COL[t] + 1) if (t != 0 and GOAL_ROW[t] == r) else 0
        for t in range(16)
    )
    for r in range(4)
)

# COL_CODE[c][t] = goal_row[t] + 1 (1..4) if tile t belongs in col c, else 0.
COL_CODE: tuple[tuple[int, ...], ...] = tuple(
    tuple(
        (GOAL_ROW[t] + 1) if (t != 0 and GOAL_COL[t] == c) else 0
        for t in range(16)
    )
    for c in range(4)
)


def _build_lc_table() -> tuple[int, ...]:
    """Precompute exact admissible linear conflict cost for every 4-cell line.

    For the sequence S of tiles in a line that belong to that goal line,
    at most LIS(S) tiles can remain in the line without leaving, so at least
    len(S) - LIS(S) tiles must leave and return (+2 moves each).
    """
    table = [0] * 4096
    for mask in range(4096):
        a = (mask >> 9) & 7
        b = (mask >> 6) & 7
        c = (mask >> 3) & 7
        d = mask & 7
        seq = [x for x in (a, b, c, d) if x]
        m = len(seq)
        if m <= 1:
            continue
        dp = [1] * m
        best = 1
        for i in range(1, m):
            si = seq[i]
            di = 1
            for j in range(i):
                if seq[j] < si and dp[j] + 1 > di:
                    di = dp[j] + 1
            dp[i] = di
            if di > best:
                best = di
        table[mask] = (m - best) << 1
    return tuple(table)


LC_TABLE: tuple[int, ...] = _build_lc_table()

# Per-cell metadata and separated vertical/horizontal move tables.
CELL_INFO: tuple[tuple[object, ...], ...] = tuple(
    (
        pos >> 2,
        pos & 3,
        (pos >> 2) << 2,
        CLEAR_MASK[pos & 3],
        SHIFT3[pos & 3],
        CLEAR_MASK[pos >> 2],
        SHIFT3[pos >> 2],
        ROW_CODE[pos >> 2],
        COL_CODE[pos & 3],
    )
    for pos in range(16)
)


def _build_neighbors() -> tuple[
    tuple[tuple[tuple[int, int, int, int, tuple[int, ...], tuple[int, ...], tuple[int, ...]], ...], ...],
    tuple[tuple[tuple[int, int, int, tuple[int, ...], tuple[int, ...], tuple[int, ...]], ...], ...],
]:
    v_all = []
    h_all = []
    for b in range(16):
        r_b = b >> 2
        c_b = b & 3
        v_list = []
        if r_b > 0:
            nxt = b - 4
            rn = r_b - 1
            md_d = tuple(MD_ROW[t][r_b] - MD_ROW[t][rn] for t in range(16))
            key_xor = tuple(SHIFT_TILE[nxt][t] ^ SHIFT_TILE[b][t] for t in range(16))
            v_list.append((nxt, 0, rn, rn << 2, ROW_CODE[rn], md_d, key_xor))
        if r_b < 3:
            nxt = b + 4
            rn = r_b + 1
            md_d = tuple(MD_ROW[t][r_b] - MD_ROW[t][rn] for t in range(16))
            key_xor = tuple(SHIFT_TILE[nxt][t] ^ SHIFT_TILE[b][t] for t in range(16))
            v_list.append((nxt, 4, rn, rn << 2, ROW_CODE[rn], md_d, key_xor))
        h_list = []
        if c_b > 0:
            nxt = b - 1
            cn = c_b - 1
            md_d = tuple(MD_COL[t][c_b] - MD_COL[t][cn] for t in range(16))
            key_xor = tuple(SHIFT_TILE[nxt][t] ^ SHIFT_TILE[b][t] for t in range(16))
            h_list.append((nxt, 0, cn, COL_CODE[cn], md_d, key_xor))
        if c_b < 3:
            nxt = b + 1
            cn = c_b + 1
            md_d = tuple(MD_COL[t][c_b] - MD_COL[t][cn] for t in range(16))
            key_xor = tuple(SHIFT_TILE[nxt][t] ^ SHIFT_TILE[b][t] for t in range(16))
            h_list.append((nxt, 4, cn, COL_CODE[cn], md_d, key_xor))
        v_all.append(tuple(v_list))
        h_all.append(tuple(h_list))
    return tuple(v_all), tuple(h_all)


V_NEIGHBORS, H_NEIGHBORS = _build_neighbors()

# Bit constants for Walking Distance state encoding (16 counts * 3 bits = 48 bits).
_WD_SHIFT: tuple[int, ...] = tuple(i * 3 for i in range(16))
_WD_BIT: tuple[int, ...] = tuple(1 << (i * 3) for i in range(16))

# Lazily built Walking Distance tables (24,964 states) and solved-board cache.
_WD_DIST: list[int] | None = None
_WD_LINK: list[int] | None = None
_WD_TABLE: dict[int, int] | None = None
_SOLVED_CACHE: dict[int, int] = {}

_TT_MIN_REM = 6
_TT_MAX_SIZE = 400_000
_STAGE1_NODE_LIMIT = 4_000


def _ensure_wd() -> tuple[list[int], list[int], dict[int, int]]:
    """Build the 24,964-state Walking Distance BFS table once on demand."""
    global _WD_DIST, _WD_LINK, _WD_TABLE
    if _WD_DIST is not None and _WD_LINK is not None and _WD_TABLE is not None:
        return _WD_DIST, _WD_LINK, _WD_TABLE

    shift = _WD_SHIFT
    bit = _WD_BIT
    goal_code = (4 << shift[0]) | (4 << shift[5]) | (4 << shift[10]) | (3 << shift[15])

    table: dict[int, int] = {goal_code: 0}
    dist: list[int] = [0]
    link: list[int] = [0] * 8
    queue: list[tuple[int, int]] = [(goal_code, 3)]
    head = 0
    zeros8 = (0, 0, 0, 0, 0, 0, 0, 0)

    while head < len(queue):
        code, br = queue[head]
        d1 = dist[head] + 1
        base_link = head << 3
        head += 1

        if br > 0:
            src_row = (br - 1) << 2
            dst_row = br << 2
            new_br = br - 1
            for g in range(4):
                s_idx = src_row | g
                if (code >> shift[s_idx]) & 7:
                    v_code = code - bit[s_idx] + bit[dst_row | g]
                    vid = table.get(v_code)
                    if vid is None:
                        vid = len(dist)
                        table[v_code] = vid
                        dist.append(d1)
                        link.extend(zeros8)
                        queue.append((v_code, new_br))
                    link[base_link | g] = vid

        if br < 3:
            src_row = (br + 1) << 2
            dst_row = br << 2
            new_br = br + 1
            for g in range(4):
                s_idx = src_row | g
                if (code >> shift[s_idx]) & 7:
                    v_code = code - bit[s_idx] + bit[dst_row | g]
                    vid = table.get(v_code)
                    if vid is None:
                        vid = len(dist)
                        table[v_code] = vid
                        dist.append(d1)
                        link.extend(zeros8)
                        queue.append((v_code, new_br))
                    link[base_link | 4 | g] = vid

    _WD_DIST = dist
    _WD_LINK = link
    _WD_TABLE = table
    return dist, link, table


def _initial_metrics(board: list[int]) -> tuple[int, int, int, int, int, int]:
    """Return (blank_pos, key, md_v, md_h, lc_r, lc_c) for a board."""
    blank = 0
    key = 0
    md_v = 0
    md_h = 0
    for pos in range(16):
        t = board[pos]
        if t == 0:
            blank = pos
        else:
            key |= SHIFT_TILE[pos][t]
            md_v += MD_ROW[t][pos >> 2]
            md_h += MD_COL[t][pos & 3]

    lc_r = 0
    for r in range(4):
        rc = ROW_CODE[r]
        base = r << 2
        m = (
            (rc[board[base]] << 9)
            | (rc[board[base + 1]] << 6)
            | (rc[board[base + 2]] << 3)
            | rc[board[base + 3]]
        )
        lc_r += LC_TABLE[m]

    lc_c = 0
    for c in range(4):
        cc = COL_CODE[c]
        m = (
            (cc[board[c]] << 9)
            | (cc[board[c + 4]] << 6)
            | (cc[board[c + 8]] << 3)
            | cc[board[c + 12]]
        )
        lc_c += LC_TABLE[m]

    return blank, key, md_v, md_h, lc_r, lc_c


def _solve_md_lc(
    board: list[int],
    blank0: int,
    key0: int,
    md0: int,
    lc0: int,
    node_limit: int,
) -> tuple[int | None, int]:
    """Fast IDA* using incremental Manhattan + Linear Conflicts up to node_limit.

    Returns (solution_depth, last_bound). If node_limit is hit, solution_depth
    is None and last_bound is a proven lower bound on the optimal depth.
    """
    goal_row = GOAL_ROW
    goal_col = GOAL_COL
    lc_table = LC_TABLE
    cell_info = CELL_INFO
    v_neighbors = V_NEIGHBORS
    h_neighbors = H_NEIGHBORS
    tt_min_rem = _TT_MIN_REM
    tt_max_size = _TT_MAX_SIZE

    tt: dict[int, int] = {}
    bound = md0 + lc0
    nodes = 0

    def dfs(b: int, prev_b: int, g: int, key: int, md: int, lc: int) -> int:
        nonlocal nodes
        nodes += 1
        if nodes > node_limit:
            return -1

        cur_h = md + lc
        rem = bound - g
        if rem >= tt_min_rem:
            lb = tt.get(key)
            if lb is not None and lb > rem:
                return 0

        g1 = g + 1
        r_b, c_b, r_b_base, c_b_clear, c_b_shift, r_b_clear, r_b_shift, rc_b, cc_b = cell_info[b]
        deferred = None

        for nxt, _dir_off, r_n, r_n_base, rc_n, md_d, key_xor in v_neighbors[b]:
            if nxt == prev_b:
                continue
            t = board[nxt]
            gr = goal_row[t]
            new_md = md + md_d[t]

            if gr == r_n:
                m = (
                    (rc_n[board[r_n_base]] << 9)
                    | (rc_n[board[r_n_base + 1]] << 6)
                    | (rc_n[board[r_n_base + 2]] << 3)
                    | rc_n[board[r_n_base + 3]]
                )
                new_lc = lc + lc_table[m & c_b_clear] - lc_table[m]
            else:
                if g1 + new_md + lc > bound:
                    continue
                if gr == r_b:
                    m = (
                        (rc_b[board[r_b_base]] << 9)
                        | (rc_b[board[r_b_base + 1]] << 6)
                        | (rc_b[board[r_b_base + 2]] << 3)
                        | rc_b[board[r_b_base + 3]]
                    )
                    new_lc = lc + lc_table[m | (rc_b[t] << c_b_shift)] - lc_table[m]
                else:
                    new_lc = lc

            new_h = new_md + new_lc
            if g1 + new_h > bound:
                continue
            if new_h == 0:
                return 1

            new_key = key ^ key_xor[t]
            if new_h < cur_h:
                board[b] = t
                board[nxt] = 0
                res = dfs(nxt, b, g1, new_key, new_md, new_lc)
                if res != 0:
                    return res
                board[nxt] = t
                board[b] = 0
            else:
                item = (nxt, new_key, new_md, new_lc)
                if deferred is None:
                    deferred = [item]
                else:
                    deferred.append(item)

        for nxt, _dir_off, c_n, cc_n, md_d, key_xor in h_neighbors[b]:
            if nxt == prev_b:
                continue
            t = board[nxt]
            gc = goal_col[t]
            new_md = md + md_d[t]

            if gc == c_n:
                m = (
                    (cc_n[board[c_n]] << 9)
                    | (cc_n[board[c_n + 4]] << 6)
                    | (cc_n[board[c_n + 8]] << 3)
                    | cc_n[board[c_n + 12]]
                )
                new_lc = lc + lc_table[m & r_b_clear] - lc_table[m]
            else:
                if g1 + new_md + lc > bound:
                    continue
                if gc == c_b:
                    m = (
                        (cc_b[board[c_b]] << 9)
                        | (cc_b[board[c_b + 4]] << 6)
                        | (cc_b[board[c_b + 8]] << 3)
                        | cc_b[board[c_b + 12]]
                    )
                    new_lc = lc + lc_table[m | (cc_b[t] << r_b_shift)] - lc_table[m]
                else:
                    new_lc = lc

            new_h = new_md + new_lc
            if g1 + new_h > bound:
                continue
            if new_h == 0:
                return 1

            new_key = key ^ key_xor[t]
            if new_h < cur_h:
                board[b] = t
                board[nxt] = 0
                res = dfs(nxt, b, g1, new_key, new_md, new_lc)
                if res != 0:
                    return res
                board[nxt] = t
                board[b] = 0
            else:
                item = (nxt, new_key, new_md, new_lc)
                if deferred is None:
                    deferred = [item]
                else:
                    deferred.append(item)

        if deferred is not None:
            for nxt, new_key, n_md, n_lc in deferred:
                t = board[nxt]
                board[b] = t
                board[nxt] = 0
                res = dfs(nxt, b, g1, new_key, n_md, n_lc)
                if res != 0:
                    return res
                board[nxt] = t
                board[b] = 0

        if rem >= tt_min_rem:
            new_lb = rem + 2
            old_lb = tt.get(key)
            if old_lb is None:
                if len(tt) < tt_max_size:
                    tt[key] = new_lb
            elif new_lb > old_lb:
                tt[key] = new_lb
        return 0

    while True:
        res = dfs(blank0, -1, 0, key0, md0, lc0)
        if res == 1:
            return bound, bound
        if res == -1:
            return None, bound
        bound += 2


def _solve_wd(
    board: list[int],
    blank0: int,
    key0: int,
    md_v0: int,
    md_h0: int,
    lc_r0: int,
    lc_c0: int,
    start_bound: int,
) -> int:
    """Exact IDA* combining Walking Distance with Manhattan + Linear Conflicts."""
    wd_dist, wd_link, wd_table = _ensure_wd()
    wd_bit = _WD_BIT

    v_code = 0
    h_code = 0
    for pos in range(16):
        t = board[pos]
        if t != 0:
            v_code += wd_bit[((pos >> 2) << 2) | GOAL_ROW[t]]
            h_code += wd_bit[((pos & 3) << 2) | GOAL_COL[t]]

    wd_v0 = wd_table[v_code]
    wd_h0 = wd_table[h_code]

    md_lc_v0 = md_v0 + lc_r0
    md_lc_h0 = md_h0 + lc_c0
    wd_vd0 = wd_dist[wd_v0]
    wd_hd0 = wd_dist[wd_h0]
    h_v0 = wd_vd0 if wd_vd0 >= md_lc_v0 else md_lc_v0
    h_h0 = wd_hd0 if wd_hd0 >= md_lc_h0 else md_lc_h0
    h0 = h_v0 + h_h0

    bound = start_bound if start_bound >= h0 else h0

    goal_row = GOAL_ROW
    goal_col = GOAL_COL
    lc_table = LC_TABLE
    cell_info = CELL_INFO
    v_neighbors = V_NEIGHBORS
    h_neighbors = H_NEIGHBORS
    tt_min_rem = _TT_MIN_REM
    tt_max_size = _TT_MAX_SIZE

    tt: dict[int, int] = {}

    def dfs(
        b: int,
        prev_b: int,
        g: int,
        key: int,
        md_v: int,
        md_h: int,
        lc_r: int,
        lc_c: int,
        wd_v: int,
        wd_h: int,
        h_v: int,
        h_h: int,
    ) -> bool:
        cur_h = h_v + h_h
        rem = bound - g
        if rem >= tt_min_rem:
            lb = tt.get(key)
            if lb is not None and lb > rem:
                return False

        g1 = g + 1
        r_b, c_b, r_b_base, c_b_clear, c_b_shift, r_b_clear, r_b_shift, rc_b, cc_b = cell_info[b]
        deferred = None

        for nxt, dir_off, r_n, r_n_base, rc_n, md_d, key_xor in v_neighbors[b]:
            if nxt == prev_b:
                continue
            t = board[nxt]
            gr = goal_row[t]
            new_wd_v = wd_link[(wd_v << 3) | dir_off | gr]
            wd_v_d = wd_dist[new_wd_v]
            if g1 + wd_v_d + h_h > bound:
                continue

            new_md_v = md_v + md_d[t]
            if gr == r_n:
                m = (
                    (rc_n[board[r_n_base]] << 9)
                    | (rc_n[board[r_n_base + 1]] << 6)
                    | (rc_n[board[r_n_base + 2]] << 3)
                    | rc_n[board[r_n_base + 3]]
                )
                new_lc_r = lc_r + lc_table[m & c_b_clear] - lc_table[m]
            elif gr == r_b:
                m = (
                    (rc_b[board[r_b_base]] << 9)
                    | (rc_b[board[r_b_base + 1]] << 6)
                    | (rc_b[board[r_b_base + 2]] << 3)
                    | rc_b[board[r_b_base + 3]]
                )
                new_lc_r = lc_r + lc_table[m | (rc_b[t] << c_b_shift)] - lc_table[m]
            else:
                new_lc_r = lc_r

            md_lc_v = new_md_v + new_lc_r
            new_h_v = wd_v_d if wd_v_d >= md_lc_v else md_lc_v
            new_h = new_h_v + h_h
            if g1 + new_h > bound:
                continue
            if new_h == 0:
                return True

            new_key = key ^ key_xor[t]
            if new_h < cur_h:
                board[b] = t
                board[nxt] = 0
                if dfs(
                    nxt, b, g1, new_key,
                    new_md_v, md_h, new_lc_r, lc_c,
                    new_wd_v, wd_h, new_h_v, h_h,
                ):
                    return True
                board[nxt] = t
                board[b] = 0
            else:
                item = (
                    nxt, new_key,
                    new_md_v, md_h, new_lc_r, lc_c,
                    new_wd_v, wd_h, new_h_v, h_h,
                )
                if deferred is None:
                    deferred = [item]
                else:
                    deferred.append(item)

        for nxt, dir_off, c_n, cc_n, md_d, key_xor in h_neighbors[b]:
            if nxt == prev_b:
                continue
            t = board[nxt]
            gc = goal_col[t]
            new_wd_h = wd_link[(wd_h << 3) | dir_off | gc]
            wd_h_d = wd_dist[new_wd_h]
            if g1 + h_v + wd_h_d > bound:
                continue

            new_md_h = md_h + md_d[t]
            if gc == c_n:
                m = (
                    (cc_n[board[c_n]] << 9)
                    | (cc_n[board[c_n + 4]] << 6)
                    | (cc_n[board[c_n + 8]] << 3)
                    | cc_n[board[c_n + 12]]
                )
                new_lc_c = lc_c + lc_table[m & r_b_clear] - lc_table[m]
            elif gc == c_b:
                m = (
                    (cc_b[board[c_b]] << 9)
                    | (cc_b[board[c_b + 4]] << 6)
                    | (cc_b[board[c_b + 8]] << 3)
                    | cc_b[board[c_b + 12]]
                )
                new_lc_c = lc_c + lc_table[m | (cc_b[t] << r_b_shift)] - lc_table[m]
            else:
                new_lc_c = lc_c

            md_lc_h = new_md_h + new_lc_c
            new_h_h = wd_h_d if wd_h_d >= md_lc_h else md_lc_h
            new_h = h_v + new_h_h
            if g1 + new_h > bound:
                continue
            if new_h == 0:
                return True

            new_key = key ^ key_xor[t]
            if new_h < cur_h:
                board[b] = t
                board[nxt] = 0
                if dfs(
                    nxt, b, g1, new_key,
                    md_v, new_md_h, lc_r, new_lc_c,
                    wd_v, new_wd_h, h_v, new_h_h,
                ):
                    return True
                board[nxt] = t
                board[b] = 0
            else:
                item = (
                    nxt, new_key,
                    md_v, new_md_h, lc_r, new_lc_c,
                    wd_v, new_wd_h, h_v, new_h_h,
                )
                if deferred is None:
                    deferred = [item]
                else:
                    deferred.append(item)

        if deferred is not None:
            for (
                nxt, new_key,
                n_md_v, n_md_h, n_lc_r, n_lc_c,
                n_wd_v, n_wd_h, n_hv, n_hh,
            ) in deferred:
                t = board[nxt]
                board[b] = t
                board[nxt] = 0
                if dfs(
                    nxt, b, g1, new_key,
                    n_md_v, n_md_h, n_lc_r, n_lc_c,
                    n_wd_v, n_wd_h, n_hv, n_hh,
                ):
                    return True
                board[nxt] = t
                board[b] = 0

        if rem >= tt_min_rem:
            new_lb = rem + 2
            old_lb = tt.get(key)
            if old_lb is None:
                if len(tt) < tt_max_size:
                    tt[key] = new_lb
            elif new_lb > old_lb:
                tt[key] = new_lb
        return False

    while True:
        if len(tt) >= tt_max_size:
            tt = {k: v for k, v in tt.items() if v >= 12}
            if len(tt) >= tt_max_size:
                tt.clear()
        if dfs(
            blank0, -1, 0, key0,
            md_v0, md_h0, lc_r0, lc_c0,
            wd_v0, wd_h0, h_v0, h_h0,
        ):
            return bound
        bound += 2


def solve_board(raw_board: list[int]) -> int:
    """Return the exact minimum number of single-tile slides to solve a 4x4 board."""
    board = list(raw_board)
    blank0, key0, md_v0, md_h0, lc_r0, lc_c0 = _initial_metrics(board)
    cached = _SOLVED_CACHE.get(key0)
    if cached is not None:
        return cached

    md0 = md_v0 + md_h0
    if md0 == 0:
        _SOLVED_CACHE[key0] = 0
        return 0

    lc0 = lc_r0 + lc_c0
    start_bound = md0 + lc0

    # If WD is not yet built, try fast MD+LC IDA* within a small node budget first.
    if _WD_DIST is None:
        ans, last_bound = _solve_md_lc(board, blank0, key0, md0, lc0, _STAGE1_NODE_LIMIT)
        if ans is not None:
            _SOLVED_CACHE[key0] = ans
            return ans
        start_bound = last_bound
        board = list(raw_board)

    ans = _solve_wd(board, blank0, key0, md_v0, md_h0, lc_r0, lc_c0, start_bound)
    _SOLVED_CACHE[key0] = ans
    return ans


def parse_boards(text: str) -> list[list[int]]:
    """Parse back-to-back 4x4 boards (16 integers each) from input text."""
    nums = [int(tok) for tok in text.split()]
    return [nums[i : i + 16] for i in range(0, len(nums) - 15, 16)]


def main() -> None:
    input_dir = Path("/input")
    input_file: Path | None = None

    if input_dir.is_dir():
        visible_files = sorted(
            p for p in input_dir.iterdir()
            if p.is_file() and not p.name.startswith(".")
        )
        in_files = [p for p in visible_files if p.suffix == ".in"]
        if in_files:
            input_file = in_files[0]
        elif visible_files:
            input_file = visible_files[0]

    if input_file is not None:
        boards = parse_boards(input_file.read_text(encoding="utf-8"))
        answers = [str(solve_board(b)) for b in boards]
        output_dir = Path("/output")
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / f"{input_file.stem}.out"
        out_path.write_text(
            "\n".join(answers) + ("\n" if answers else ""),
            encoding="utf-8",
        )
    else:
        boards = parse_boards(sys.stdin.read())
        answers = [str(solve_board(b)) for b in boards]
        if answers:
            sys.stdout.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()

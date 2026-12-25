"""
exact_and_bound.py
理论验证标尺：
1. 小规模精确递推算法（Held-Karp 动态规划，n <= 15），提供绝对全局最优真值；
2. 大规模图论下界（Prim 最小生成树 MST 与 1-Tree 紧致下界），提供多项式时间理论下界。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional
import math
import time
import numpy as np

from graph_model import INF


@dataclass
class ExactResult:
    """精确求解结果。"""

    feasible: bool
    length: float
    tour: Optional[List[int]]
    elapsed_ms: float
    skipped: bool = False
    note: str = ""


@dataclass
class BoundResult:
    """理论下界结果。"""

    mst_weight: float
    one_tree_bound: float
    elapsed_ms: float
    valid: bool


def solve_exact_held_karp(dist_matrix: np.ndarray, max_n: int = 15) -> ExactResult:
    """
    Held-Karp 状态压缩动态规划精确求解 TSP。
    时间复杂度 O(n^2 * 2^n)，空间复杂度 O(n * 2^n)。
    """
    t0 = time.perf_counter()
    n = dist_matrix.shape[0]
    if n > max_n:
        return ExactResult(
            feasible=False,
            length=INF,
            tour=None,
            elapsed_ms=0.0,
            skipped=True,
            note=f"n={n} 超过精确求解上限 {max_n}",
        )
    if n <= 1:
        return ExactResult(True, 0.0, [0] if n == 1 else [], 0.0, False, "平凡解")

    mat = dist_matrix.tolist()
    full_mask = (1 << n) - 1
    # 使用扁平字典或分层数组：按 mask 逐层更新以控制内存和提速
    dp: List[List[float]] = [[INF] * n for _ in range(1 << n)]
    parent: List[List[int]] = [[-1] * n for _ in range(1 << n)]
    dp[1][0] = 0.0

    for mask in range(1, 1 << n, 2):  # 必须包含起点 0（最低位为 1）
        row = dp[mask]
        for u in range(n):
            cur = row[u]
            if cur == INF:
                continue
            mat_u = mat[u]
            rem = full_mask ^ mask
            while rem:
                bit = rem & -rem
                v = bit.bit_length() - 1
                rem ^= bit
                w = mat_u[v]
                if w < INF:
                    nxt_mask = mask | bit
                    cand = cur + w
                    if cand < dp[nxt_mask][v]:
                        dp[nxt_mask][v] = cand
                        parent[nxt_mask][v] = u

    best_len = INF
    last_node = -1
    full_row = dp[full_mask]
    for u in range(1, n):
        if full_row[u] < INF and mat[u][0] < INF:
            cand = full_row[u] + mat[u][0]
            if cand < best_len:
                best_len = cand
                last_node = u

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if last_node == -1:
        return ExactResult(False, INF, None, elapsed_ms, False, "精确搜索确认无哈密顿回路")

    # 回溯构造最优路径
    tour = [0] * n
    cur_mask = full_mask
    cur_node = last_node
    for pos in range(n - 1, 0, -1):
        tour[pos] = cur_node
        prev = parent[cur_mask][cur_node]
        cur_mask ^= 1 << cur_node
        cur_node = prev
    tour[0] = 0

    return ExactResult(True, best_len, tour, elapsed_ms, False, "全局精确最优解")


def _prim_mst(mat: List[List[float]], nodes: List[int]) -> float:
    """在指定顶点子集上运行 Prim 算法计算最小生成树总权值。"""
    m = len(nodes)
    if m <= 1:
        return 0.0
    in_tree = [False] * m
    min_edge = [INF] * m
    min_edge[0] = 0.0
    total = 0.0

    for _ in range(m):
        u_idx = -1
        best = INF
        for i in range(m):
            if not in_tree[i] and min_edge[i] < best:
                best = min_edge[i]
                u_idx = i
        if u_idx == -1:
            return INF
        in_tree[u_idx] = True
        total += best
        u = nodes[u_idx]
        row_u = mat[u]
        for i in range(m):
            if not in_tree[i]:
                w = row_u[nodes[i]]
                if w < min_edge[i]:
                    min_edge[i] = w
    return total


def compute_lower_bound(dist_matrix: np.ndarray) -> BoundResult:
    """
    计算多项式时间理论下界（适用于对称带权图）：
    - MST 下界：整图最小生成树权值（任意哈密顿回路删去一条边即为生成树，故 MST <= OPT）
    - 1-Tree 紧致下界：任选顶点 r，求 V\\{r} 的 MST 再加上与 r 相连的两条最短边；
      任意哈密顿回路必为 1-Tree，因此 max_r(1-Tree(r)) <= OPT，通常远紧于 MST。
    """
    t0 = time.perf_counter()
    n = dist_matrix.shape[0]
    if n <= 2:
        elapsed = (time.perf_counter() - t0) * 1000.0
        val = 0.0 if n <= 1 else (
            float(dist_matrix[0, 1] + dist_matrix[1, 0])
            if math.isfinite(float(dist_matrix[0, 1]))
            else INF
        )
        return BoundResult(val, val, elapsed, math.isfinite(val))

    mat = dist_matrix.tolist()
    mst_w = _prim_mst(mat, list(range(n)))
    if not math.isfinite(mst_w):
        return BoundResult(INF, INF, (time.perf_counter() - t0) * 1000.0, False)

    # 在前 min(n, 8) 个候选根中取最大的 1-Tree 下界，兼顾紧致度与速度
    sample_roots = list(range(min(n, 8)))
    best_one_tree = mst_w
    for root in sample_roots:
        others = [i for i in range(n) if i != root]
        sub_mst = _prim_mst(mat, others)
        if not math.isfinite(sub_mst):
            continue
        incident = sorted(w for j, w in enumerate(mat[root]) if j != root and w < INF)
        if len(incident) >= 2:
            one_tree = sub_mst + incident[0] + incident[1]
            if one_tree > best_one_tree:
                best_one_tree = one_tree

    elapsed = (time.perf_counter() - t0) * 1000.0
    return BoundResult(mst_w, best_one_tree, elapsed, True)

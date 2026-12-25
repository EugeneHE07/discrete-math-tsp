"""
heuristics.py
三种递进式启发式求解算法实现：
1. 速度优先型：最近邻法（NN）
2. 质量优先型：模拟退火法（SA，随机起点 + 节点交换/插入邻域）
3. 融合优化型：最近邻热启动 + 模拟退火 + 2-opt 局部消交叉（NN-SA-2opt）

所有算法均原生支持含 +∞ 断边的非完全图（采用动态大罚分引导与合法性校验）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple
import math
import random
import time
import numpy as np

from graph_model import INF, validate_tour


@dataclass
class SolveResult:
    """单次算法求解结果。"""

    algo_key: str                           # 'nn' | 'sa' | 'hybrid'
    algo_name: str                          # 中文展示名
    tour: List[int]                         # 闭合访问序列（不含末尾重复起点）
    length: float                           # 真实路径总长（若不合法则为 +inf）
    feasible: bool                          # 是否为合法哈密顿回路（无 +∞ 断边）
    elapsed_ms: float                       # 运行耗时（毫秒）
    history: List[Tuple[float, float]]      # 收敛轨迹 [(进度百分比 0~100, 当前最优长度), ...]
    iterations: int                         # 有效迭代步数
    note: str = ""


def _build_penalized_matrix(dist_matrix: np.ndarray) -> Tuple[List[List[float]], float, float]:
    """
    构造无 inf 的罚分矩阵，避免搜索过程中出现 inf - inf = NaN。
    返回：(罚分二维列表, 罚分阈值 M, 有限边平均权值)。
    """
    n = dist_matrix.shape[0]
    finite_vals = dist_matrix[np.isfinite(dist_matrix)]
    if finite_vals.size == 0:
        avg_w = 1.0
        penalty = 1e6
    else:
        avg_w = float(np.mean(finite_vals))
        max_w = float(np.max(finite_vals))
        # 确保单条断边罚分严格大于任何合法哈密顿回路总长
        penalty = max(1e5, max_w * max(n, 2) * 2.5)

    pmat: List[List[float]] = []
    for i in range(n):
        row = []
        for j in range(n):
            v = float(dist_matrix[i, j])
            row.append(v if math.isfinite(v) else penalty)
        pmat.append(row)
    return pmat, penalty, max(avg_w, 1e-6)


def _tour_cost(tour: List[int], pmat: List[List[float]]) -> float:
    """计算路径在罚分矩阵下的总代价。"""
    n = len(tour)
    total = 0.0
    for i in range(n):
        total += pmat[tour[i]][tour[(i + 1) % n]]
    return total


def _greedy_nn_from_start(start: int, pmat: List[List[float]], n: int) -> Tuple[List[int], float]:
    """从单个起点出发执行贪心最近邻构造，O(n^2)。"""
    visited = [False] * n
    tour = [0] * n
    tour[0] = start
    visited[start] = True
    cur = start
    total = 0.0

    for step in range(1, n):
        row = pmat[cur]
        best_v = -1
        best_w = INF
        for v in range(n):
            if not visited[v]:
                w = row[v]
                if w < best_w:
                    best_w = w
                    best_v = v
        tour[step] = best_v
        visited[best_v] = True
        total += best_w
        cur = best_v

    total += pmat[cur][start]
    return tour, total


def solve_nearest_neighbor(
    dist_matrix: np.ndarray,
    seed: int = 42,
    max_fallback_starts: int = 8,
) -> SolveResult:
    """
    ① 速度优先型：最近邻法（NN）。
    - 在完全图上单起点 O(n^2) 极速构造；
    - 若在稀疏图上单起点触及 +∞ 断边，自动尝试若干备选起点以提高可行率。
    """
    t0 = time.perf_counter()
    n = dist_matrix.shape[0]
    if n <= 1:
        return SolveResult("nn", "最近邻法（速度优先）", list(range(n)), 0.0, True, 0.0, [(0.0, 0.0), (100.0, 0.0)], 1)

    pmat, penalty, _ = _build_penalized_matrix(dist_matrix)
    best_tour, best_cost = _greedy_nn_from_start(0, pmat, n)

    # 若首起点陷入断边，尝试少量其余起点挽救可行性
    if best_cost >= penalty and n > 1:
        rng = random.Random(seed)
        candidates = list(range(1, n))
        rng.shuffle(candidates)
        for s in candidates[: min(len(candidates), max_fallback_starts - 1)]:
            cand_tour, cand_cost = _greedy_nn_from_start(s, pmat, n)
            if cand_cost < best_cost:
                best_tour, best_cost = cand_tour, cand_cost
                if best_cost < penalty:
                    break

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    val = validate_tour(best_tour, dist_matrix)
    plot_val = val.length if val.valid else best_cost
    history = [(0.0, plot_val), (100.0, plot_val)]
    return SolveResult(
        algo_key="nn",
        algo_name="最近邻法（速度优先）",
        tour=best_tour,
        length=val.length if val.valid else INF,
        feasible=val.valid,
        elapsed_ms=elapsed_ms,
        history=history,
        iterations=n,
        note="单次贪心构造" if val.valid else val.reason,
    )


def _swap_delta(tour: List[int], i: int, j: int, pmat: List[List[float]], n: int) -> float:
    """计算交换 tour[i] 与 tour[j] (i < j) 的 O(1) 代价增量（对称与非对称通用）。"""
    u = tour[i]
    v = tour[j]
    prev_i = tour[(i - 1) % n]
    next_i = tour[(i + 1) % n]
    prev_j = tour[(j - 1) % n]
    next_j = tour[(j + 1) % n]

    if j == i + 1:
        old_c = pmat[prev_i][u] + pmat[u][v] + pmat[v][next_j]
        new_c = pmat[prev_i][v] + pmat[v][u] + pmat[u][next_j]
        return new_c - old_c
    if i == 0 and j == n - 1:
        old_c = pmat[prev_j][v] + pmat[v][u] + pmat[u][next_i]
        new_c = pmat[prev_j][u] + pmat[u][v] + pmat[v][next_i]
        return new_c - old_c

    old_c = pmat[prev_i][u] + pmat[u][next_i] + pmat[prev_j][v] + pmat[v][next_j]
    new_c = pmat[prev_i][v] + pmat[v][next_i] + pmat[prev_j][u] + pmat[u][next_j]
    return new_c - old_c


def solve_simulated_annealing(
    dist_matrix: np.ndarray,
    seed: int = 42,
    symmetric: bool = True,
    steps: Optional[int] = None,
) -> SolveResult:
    """
    ② 质量优先型：标准模拟退火法（SA，随机起点）。
    - 从完全随机排列出发，采用标准 TSP 区间翻转与节点交换混合邻域配合几何降温全局寻优；
    - 相比贪心构造，以更高的计算时间为代价获得显著更优的解质量；
    - 对 +∞ 断边施加动态罚分以引导搜索走向可行域。
    """
    t0 = time.perf_counter()
    n = dist_matrix.shape[0]
    if n <= 2:
        tour = list(range(n))
        val = validate_tour(tour, dist_matrix)
        return SolveResult("sa", "模拟退火法（质量优先）", tour, val.length, val.valid, 0.0, [(0.0, val.length), (100.0, val.length)], 1)

    pmat, penalty, avg_w = _build_penalized_matrix(dist_matrix)
    rng = random.Random(seed)

    cur_tour = list(range(n))
    rng.shuffle(cur_tour)
    cur_cost = _tour_cost(cur_tour, pmat)
    best_tour = cur_tour[:]
    best_cost = cur_cost

    # 从随机乱序出发需要较充分的降温预算以保证大中规模下的解质量
    total_steps = steps if steps is not None else max(10000, min(140000, n * 900))
    t_start = max(avg_w * 3.0, 1.0)
    t_end = max(avg_w * 5e-4, 1e-4)
    cool_rate = (t_end / t_start) ** (1.0 / total_steps)
    temp = t_start

    record_interval = max(1, total_steps // 60)
    history: List[Tuple[float, float]] = [(0.0, best_cost)]

    for step in range(1, total_steps + 1):
        i = rng.randrange(n)
        j = rng.randrange(n - 1)
        if j >= i:
            j += 1
        if i > j:
            i, j = j, i

        # 对称图以 75% 概率使用区间翻转、25% 使用节点交换；非对称图使用节点交换
        use_rev = symmetric and n >= 4 and not (i == 0 and j == n - 1) and (rng.random() < 0.75)
        if use_rev:
            a = cur_tour[i]
            b = cur_tour[(i + 1) % n]
            c = cur_tour[j]
            d = cur_tour[(j + 1) % n]
            delta = (pmat[a][c] + pmat[b][d]) - (pmat[a][b] + pmat[c][d])
            if delta < 0.0 or rng.random() < math.exp(-delta / temp):
                cur_tour[i + 1 : j + 1] = cur_tour[i + 1 : j + 1][::-1]
                cur_cost += delta
                if cur_cost < best_cost:
                    best_cost = cur_cost
                    best_tour = cur_tour[:]
        else:
            delta = _swap_delta(cur_tour, i, j, pmat, n)
            if delta < 0.0 or rng.random() < math.exp(-delta / temp):
                cur_tour[i], cur_tour[j] = cur_tour[j], cur_tour[i]
                cur_cost += delta
                if cur_cost < best_cost:
                    best_cost = cur_cost
                    best_tour = cur_tour[:]

        temp *= cool_rate
        if step % record_interval == 0 or step == total_steps:
            history.append((step * 100.0 / total_steps, best_cost))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    val = validate_tour(best_tour, dist_matrix)
    return SolveResult(
        algo_key="sa",
        algo_name="模拟退火法（质量优先）",
        tour=best_tour,
        length=val.length if val.valid else INF,
        feasible=val.valid,
        elapsed_ms=elapsed_ms,
        history=history,
        iterations=total_steps,
        note="随机起点全局降温寻优" if val.valid else val.reason,
    )


def _two_opt_polish(
    tour: List[int],
    pmat: List[List[float]],
    symmetric: bool = True,
    max_passes: int = 35,
) -> Tuple[List[int], float, int]:
    """
    2-opt 局部消交叉精修：
    反复翻转使路径严格变短的区间 [i..j]，直到达到 2-opt 局部最优。
    返回：(优化后路径, 总代价, 实际翻转次数)。
    """
    n = len(tour)
    if n < 4:
        return tour, _tour_cost(tour, pmat), 0

    best_tour = tour[:]
    cur_cost = _tour_cost(best_tour, pmat)
    swaps = 0
    eps = 1e-9

    for _ in range(max_passes):
        improved = False
        for i in range(n - 2):
            a = best_tour[i]
            b = best_tour[i + 1]
            ab = pmat[a][b]
            end_j = n - 1 if i == 0 else n
            for j in range(i + 2, end_j):
                c = best_tour[j]
                d = best_tour[(j + 1) % n]
                if symmetric:
                    delta = (pmat[a][c] + pmat[b][d]) - (ab + pmat[c][d])
                else:
                    # 非对称图下需计算翻转区间内部反向权值变化
                    old_seg = ab + pmat[c][d]
                    new_seg = pmat[a][c] + pmat[b][d]
                    for k in range(i + 1, j):
                        old_seg += pmat[best_tour[k]][best_tour[k + 1]]
                        new_seg += pmat[best_tour[k + 1]][best_tour[k]]
                    delta = new_seg - old_seg

                if delta < -eps:
                    best_tour[i + 1 : j + 1] = best_tour[i + 1 : j + 1][::-1]
                    cur_cost += delta
                    b = best_tour[i + 1]
                    ab = pmat[a][b]
                    swaps += 1
                    improved = True
        if not improved:
            break

    return best_tour, cur_cost, swaps


def solve_hybrid_nn_sa_2opt(
    dist_matrix: np.ndarray,
    seed: int = 42,
    symmetric: bool = True,
    sa_steps: Optional[int] = None,
) -> SolveResult:
    """
    ③ 融合优化型：最近邻热启动 + 中低温模拟退火 + 2-opt 局部消交叉（NN-SA-2opt）。
    三阶段协同：
    - 阶段 1（借①之快）：多起点最近邻构造优质骨架，跳过随机乱麻阶段；
    - 阶段 2（借②之准）：以 2-opt 翻折为邻域进行中低温模拟退火，跳出最近邻局部极值；
    - 阶段 3（局部精修）：确定性 2-opt 扫尾消除一切残余路径交叉。
    """
    t0 = time.perf_counter()
    n = dist_matrix.shape[0]
    if n <= 2:
        tour = list(range(n))
        val = validate_tour(tour, dist_matrix)
        return SolveResult("hybrid", "融合优化法（NN+SA+2-opt）", tour, val.length, val.valid, 0.0, [(0.0, val.length), (100.0, val.length)], 1)

    pmat, penalty, avg_w = _build_penalized_matrix(dist_matrix)
    rng = random.Random(seed)

    # 阶段 1：多起点最近邻热启动（至多抽样 min(n, 10) 个起点）
    sample_k = min(n, 10)
    starts = list(range(n))
    if n > sample_k:
        rng.shuffle(starts)
        starts = starts[:sample_k]

    cur_tour: List[int] = []
    cur_cost = INF
    for s in starts:
        cand_tour, cand_cost = _greedy_nn_from_start(s, pmat, n)
        if cand_cost < cur_cost:
            cur_tour, cur_cost = cand_tour, cand_cost

    best_tour = cur_tour[:]
    best_cost = cur_cost
    history: List[Tuple[float, float]] = [(0.0, best_cost)]

    # 阶段 2：2-opt 邻域中低温模拟退火（步数显著少于纯随机 SA，兼顾速度与破局）
    total_steps = sa_steps if sa_steps is not None else max(4000, min(42000, n * 320))
    t_start = max(avg_w * 1.15, 0.5)
    t_end = max(avg_w * 5e-4, 1e-4)
    cool_rate = (t_end / t_start) ** (1.0 / total_steps)
    temp = t_start
    record_interval = max(1, total_steps // 50)

    if n >= 4:
        for step in range(1, total_steps + 1):
            i = rng.randrange(n)
            j = rng.randrange(n - 1)
            if j >= i:
                j += 1
            if i > j:
                i, j = j, i
            # 避免整环无意义翻转
            if i == 0 and j == n - 1:
                continue

            if symmetric:
                a = cur_tour[i]
                b = cur_tour[(i + 1) % n]
                c = cur_tour[j]
                d = cur_tour[(j + 1) % n]
                delta = (pmat[a][c] + pmat[b][d]) - (pmat[a][b] + pmat[c][d])
            else:
                delta = _swap_delta(cur_tour, i, j, pmat, n)

            if delta < 0.0 or rng.random() < math.exp(-delta / temp):
                if symmetric:
                    cur_tour[i + 1 : j + 1] = cur_tour[i + 1 : j + 1][::-1]
                else:
                    cur_tour[i], cur_tour[j] = cur_tour[j], cur_tour[i]
                cur_cost += delta
                if cur_cost < best_cost:
                    best_cost = cur_cost
                    best_tour = cur_tour[:]

            temp *= cool_rate
            if step % record_interval == 0 or step == total_steps:
                # 阶段 2 占进度条 0% ~ 92%
                history.append((step * 92.0 / total_steps, best_cost))

    # 阶段 3：确定性 2-opt 扫尾精修
    polished_tour, polished_cost, swaps = _two_opt_polish(best_tour, pmat, symmetric=symmetric)
    if polished_cost < best_cost:
        best_tour = polished_tour
        best_cost = polished_cost
    history.append((100.0, best_cost))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    val = validate_tour(best_tour, dist_matrix)
    return SolveResult(
        algo_key="hybrid",
        algo_name="融合优化法（NN+SA+2-opt）",
        tour=best_tour,
        length=val.length if val.valid else INF,
        feasible=val.valid,
        elapsed_ms=elapsed_ms,
        history=history,
        iterations=total_steps + swaps,
        note=f"热启动+退火+2-opt精修({swaps}次消交叉)" if val.valid else val.reason,
    )


def solve_by_key(
    algo_key: str,
    dist_matrix: np.ndarray,
    seed: int = 42,
    symmetric: bool = True,
) -> SolveResult:
    """按标识统一分发求解。"""
    if algo_key == "nn":
        return solve_nearest_neighbor(dist_matrix, seed=seed)
    if algo_key == "sa":
        return solve_simulated_annealing(dist_matrix, seed=seed, symmetric=symmetric)
    if algo_key == "hybrid":
        return solve_hybrid_nn_sa_2opt(dist_matrix, seed=seed, symmetric=symmetric)
    raise ValueError(f"未知算法标识: {algo_key}")

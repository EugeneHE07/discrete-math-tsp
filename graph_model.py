"""
graph_model.py
离散数学图模型构建、多场景算例生成、图论必要条件体检与路径合法性校验。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math
import numpy as np


INF = float("inf")


@dataclass
class TSPInstance:
    """TSP 算例数据结构。"""

    name: str
    n: int
    dist_matrix: np.ndarray          # (n, n) 距离矩阵，不可达边为 np.inf
    coords: Optional[np.ndarray]     # (n, 2) 节点二维坐标，用于可视化（非欧氏图可为 None）
    symmetric: bool = True
    known_optimum: Optional[float] = None  # 若存在解析已知最优解（如圆周图），记录于此
    scenario: str = "euclidean"
    missing_ratio: float = 0.0


@dataclass
class FeasibilityReport:
    """图论前置体检结果。"""

    possibly_feasible: bool
    is_connected: bool
    min_degree: int
    cut_vertices: List[int]
    finite_edge_count: int
    reason: str


@dataclass
class ValidationResult:
    """路径合法性校验结果。"""

    valid: bool
    length: float
    inf_edges: int
    reason: str


def _euclidean_matrix(coords: np.ndarray) -> np.ndarray:
    """由二维坐标计算欧氏距离矩阵，对角线置为 +inf。"""
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.hypot(diff[:, :, 0], diff[:, :, 1])
    np.fill_diagonal(dist, INF)
    return dist


def generate_euclidean_instance(
    n: int,
    seed: int = 42,
    clustered: bool = False,
    scale: float = 100.0,
) -> TSPInstance:
    """生成平面欧氏完全图（支持均匀分布或聚集分布）。"""
    rng = np.random.default_rng(seed)
    if clustered and n >= 6:
        k = max(2, min(5, n // 5))
        centers = rng.uniform(scale * 0.15, scale * 0.85, size=(k, 2))
        coords = np.zeros((n, 2), dtype=float)
        for i in range(n):
            c = centers[i % k]
            coords[i] = np.clip(c + rng.normal(0.0, scale * 0.08, size=2), 2.0, scale - 2.0)
        label = f"聚集欧氏图(n={n})"
        scenario = "clustered"
    else:
        coords = rng.uniform(5.0, scale - 5.0, size=(n, 2))
        label = f"随机欧氏图(n={n})"
        scenario = "euclidean"

    dist = _euclidean_matrix(coords)
    return TSPInstance(
        name=label,
        n=n,
        dist_matrix=dist,
        coords=coords,
        symmetric=True,
        known_optimum=None,
        scenario=scenario,
        missing_ratio=0.0,
    )


def generate_circle_instance(n: int, radius: float = 42.0, seed: int = 42) -> TSPInstance:
    """
    生成凸椭圆周解析最优图（节点按打乱顺序编号，沿 2.6:1 椭圆边界非均匀分布）。
    离散几何定理：严格凸位置点集的唯一全局最优欧氏哈密顿回路必为凸包边界顺序，
    因此可在任意大规模 n 下精确给出全局最优真值；同时椭圆窄腰会诱导贪心策略跨腰误跳，
    能有效区分不同启发式算法的全局寻优能力。
    """
    rng = np.random.default_rng(seed)
    # 沿 [0, 2π) 生成严格递增但疏密不均的角度
    base = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    step = (2.0 * math.pi) / max(n, 1)
    jitter = rng.uniform(-0.32 * step, 0.32 * step, size=n)
    ordered_angles = np.sort((base + jitter) % (2.0 * math.pi))

    rx, ry = radius, radius * 0.38
    ordered_coords = np.column_stack([50.0 + rx * np.cos(ordered_angles), 50.0 + ry * np.sin(ordered_angles)])
    # 解析全局最优真值：凸包边界严格周长
    diffs = np.roll(ordered_coords, -1, axis=0) - ordered_coords
    exact_perimeter = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1]))) if n >= 2 else 0.0

    # 打乱节点索引作为实际输入
    perm = rng.permutation(n)
    coords = ordered_coords[perm]
    dist = _euclidean_matrix(coords)
    return TSPInstance(
        name=f"凸椭圆解析图(n={n})",
        n=n,
        dist_matrix=dist,
        coords=coords,
        symmetric=True,
        known_optimum=exact_perimeter,
        scenario="circle",
        missing_ratio=0.0,
    )


def generate_sparse_instance(
    n: int,
    missing_ratio: float = 0.3,
    seed: int = 42,
    guarantee_hamiltonian: bool = False,
    scale: float = 100.0,
) -> TSPInstance:
    """
    生成含 +∞ 断边的稀疏网络图。
    - missing_ratio: 目标断边比例，范围 [0.0, 0.85]
    - guarantee_hamiltonian: 若为 True，先保留一条随机隐藏哈密顿回路再随机删边（用于可控压力测试）
    """
    rng = np.random.default_rng(seed)
    coords = rng.uniform(5.0, scale - 5.0, size=(n, 2))
    dist = _euclidean_matrix(coords)
    ratio = float(np.clip(missing_ratio, 0.0, 0.85))

    if n >= 3 and ratio > 0.0:
        protected = set()
        if guarantee_hamiltonian:
            cycle = rng.permutation(n).tolist()
            for idx in range(n):
                u, v = cycle[idx], cycle[(idx + 1) % n]
                protected.add((min(u, v), max(u, v)))

        all_edges = [(i, j) for i in range(n) for j in range(i + 1, n)]
        removable = [e for e in all_edges if e not in protected]
        target_remove = min(len(removable), int(round(len(all_edges) * ratio)))
        if target_remove > 0:
            chosen_idx = rng.choice(len(removable), size=target_remove, replace=False)
            for idx in chosen_idx:
                u, v = removable[idx]
                dist[u, v] = INF
                dist[v, u] = INF

    actual_total = n * (n - 1) // 2
    actual_finite = int(np.sum(np.isfinite(dist))) // 2 if n >= 2 else 0
    actual_missing = 1.0 - (actual_finite / actual_total) if actual_total > 0 else 0.0

    return TSPInstance(
        name=f"稀疏断边图(n={n}, 断边{actual_missing * 100:.0f}%)",
        n=n,
        dist_matrix=dist,
        coords=coords,
        symmetric=True,
        known_optimum=None,
        scenario="sparse",
        missing_ratio=actual_missing,
    )


def generate_unsolvable_instance(
    n: int = 12,
    mode: str = "cut_vertex",
    seed: int = 42,
) -> TSPInstance:
    """
    生成明确无哈密顿回路的边界测试图，用于验证图论前置体检的拦截能力。
    mode:
      - 'cut_vertex': 两个子团仅通过一个割点（独木桥）相连
      - 'degree_one': 存在度为 1 的死胡同节点
      - 'disconnected': 两个完全分离的连通分量
    """
    n = max(5, n)
    rng = np.random.default_rng(seed)
    dist = np.full((n, n), INF, dtype=float)

    if mode == "disconnected":
        mid = n // 2
        left = rng.uniform([8, 15], [40, 85], size=(mid, 2))
        right = rng.uniform([60, 15], [92, 85], size=(n - mid, 2))
        coords = np.vstack([left, right])
        full = _euclidean_matrix(coords)
        dist[:mid, :mid] = full[:mid, :mid]
        dist[mid:, mid:] = full[mid:, mid:]
        label = f"无解图-非连通(n={n})"
    elif mode == "degree_one":
        coords = rng.uniform(10.0, 90.0, size=(n, 2))
        coords[-1] = np.array([92.0, 50.0])
        full = _euclidean_matrix(coords)
        dist[: n - 1, : n - 1] = full[: n - 1, : n - 1]
        # 最后一个点仅连向最近的一个点，度为 1
        nearest = int(np.argmin(full[-1, : n - 1]))
        dist[n - 1, nearest] = full[n - 1, nearest]
        dist[nearest, n - 1] = full[nearest, n - 1]
        label = f"无解图-度1死胡同(n={n})"
    else:
        # 两个团共享索引 0 作为唯一割点
        mid = (n + 1) // 2
        coords = np.zeros((n, 2), dtype=float)
        coords[0] = np.array([50.0, 50.0])
        coords[1:mid] = rng.uniform([8, 18], [38, 82], size=(mid - 1, 2))
        coords[mid:] = rng.uniform([62, 18], [92, 82], size=(n - mid, 2))
        full = _euclidean_matrix(coords)
        group_a = list(range(0, mid))
        group_b = [0] + list(range(mid, n))
        for group in (group_a, group_b):
            for i in group:
                for j in group:
                    if i != j:
                        dist[i, j] = full[i, j]
        label = f"无解图-含割点(n={n})"

    np.fill_diagonal(dist, INF)
    actual_total = n * (n - 1) // 2
    actual_finite = int(np.sum(np.isfinite(dist))) // 2
    return TSPInstance(
        name=label,
        n=n,
        dist_matrix=dist,
        coords=coords,
        symmetric=True,
        known_optimum=None,
        scenario="unsolvable",
        missing_ratio=1.0 - actual_finite / actual_total,
    )


def generate_instance(
    scenario: str,
    n: int,
    missing_ratio: float = 0.0,
    seed: int = 42,
) -> TSPInstance:
    """统一算例生成入口。"""
    if scenario == "circle":
        inst = generate_circle_instance(n=n, seed=seed)
        if missing_ratio > 0.0 and n >= 3:
            # 在圆周图上若用户拉动了断边比例，保护圆周最优环的同时删除非圆周弦边
            rng = np.random.default_rng(seed + 1000)
            dist = inst.dist_matrix.copy()
            # 恢复圆周相邻顺序
            angles = np.arctan2(inst.coords[:, 1] - 50.0, inst.coords[:, 0] - 50.0)
            order = np.argsort(angles).tolist()
            protected = {
                (min(order[i], order[(i + 1) % n]), max(order[i], order[(i + 1) % n]))
                for i in range(n)
            }
            all_edges = [(i, j) for i in range(n) for j in range(i + 1, n)]
            removable = [e for e in all_edges if e not in protected]
            target_remove = min(len(removable), int(round(len(all_edges) * min(missing_ratio, 0.85))))
            if target_remove > 0:
                chosen = rng.choice(len(removable), size=target_remove, replace=False)
                for idx in chosen:
                    u, v = removable[idx]
                    dist[u, v] = INF
                    dist[v, u] = INF
            inst.dist_matrix = dist
            inst.missing_ratio = target_remove / len(all_edges)
        return inst
    if scenario == "clustered":
        inst = generate_euclidean_instance(n=n, seed=seed, clustered=True)
        if missing_ratio > 0.0:
            sparse = generate_sparse_instance(n=n, missing_ratio=missing_ratio, seed=seed)
            # 沿用聚集坐标但施加断边掩码
            mask = np.isinf(sparse.dist_matrix)
            inst.dist_matrix[mask] = INF
            inst.missing_ratio = sparse.missing_ratio
        return inst
    if scenario == "sparse":
        return generate_sparse_instance(n=n, missing_ratio=missing_ratio, seed=seed, guarantee_hamiltonian=False)
    if scenario == "unsolvable":
        modes = ["cut_vertex", "degree_one", "disconnected"]
        return generate_unsolvable_instance(n=n, mode=modes[seed % len(modes)], seed=seed)
    # 默认 euclidean（若用户指定了断边比例则同步施加）
    if missing_ratio > 0.0:
        return generate_sparse_instance(n=n, missing_ratio=missing_ratio, seed=seed, guarantee_hamiltonian=False)
    return generate_euclidean_instance(n=n, seed=seed, clustered=False)


def check_graph_feasibility(dist_matrix: np.ndarray) -> FeasibilityReport:
    """
    基于图论必要条件对网络进行多项式时间前置体检：
    1. 连通性检查（BFS）
    2. 最小度数检查（n >= 3 时需所有顶点度 >= 2）
    3. 割点检查（Tarjan 点双连通检测，存在割点必无哈密顿回路）
    """
    n = dist_matrix.shape[0]
    if n <= 1:
        return FeasibilityReport(True, True, 0, [], 0, "单节点平凡解")

    adj: List[List[int]] = [[] for _ in range(n)]
    finite_edges = 0
    for i in range(n):
        for j in range(n):
            if i != j and math.isfinite(float(dist_matrix[i, j])):
                adj[i].append(j)
                finite_edges += 1

    if n == 2:
        ok = math.isfinite(float(dist_matrix[0, 1])) and math.isfinite(float(dist_matrix[1, 0]))
        return FeasibilityReport(
            possibly_feasible=ok,
            is_connected=ok,
            min_degree=1 if ok else 0,
            cut_vertices=[],
            finite_edge_count=finite_edges // 2,
            reason="通过" if ok else "两节点间存在不可达边",
        )

    # 1. BFS 连通性检查
    visited = [False] * n
    queue = [0]
    visited[0] = True
    head = 0
    while head < len(queue):
        u = queue[head]
        head += 1
        for v in adj[u]:
            if not visited[v]:
                visited[v] = True
                queue.append(v)
    is_connected = all(visited)

    degrees = [len(adj[i]) for i in range(n)]
    min_deg = min(degrees) if degrees else 0

    if not is_connected:
        return FeasibilityReport(
            possibly_feasible=False,
            is_connected=False,
            min_degree=min_deg,
            cut_vertices=[],
            finite_edge_count=finite_edges // 2,
            reason="图不连通，不存在哈密顿回路",
        )

    if min_deg < 2:
        bad_nodes = [i for i, d in enumerate(degrees) if d < 2]
        return FeasibilityReport(
            possibly_feasible=False,
            is_connected=True,
            min_degree=min_deg,
            cut_vertices=[],
            finite_edge_count=finite_edges // 2,
            reason=f"存在度数小于 2 的节点（如 V{bad_nodes[0]}），不存在哈密顿回路",
        )

    # 3. Tarjan 割点检测（无向图点双连通判定）
    disc = [-1] * n
    low = [0] * n
    parent = [-1] * n
    cut_set = set()
    timer = 0

    # 使用显式栈避免大图递归超限
    for start in range(n):
        if disc[start] != -1:
            continue
        stack: List[Tuple[int, int]] = [(start, 0)]
        disc[start] = low[start] = timer
        timer += 1
        root_children = 0

        while stack:
            u, idx = stack[-1]
            if idx < len(adj[u]):
                stack[-1] = (u, idx + 1)
                v = adj[u][idx]
                if disc[v] == -1:
                    parent[v] = u
                    if u == start:
                        root_children += 1
                    disc[v] = low[v] = timer
                    timer += 1
                    stack.append((v, 0))
                elif v != parent[u]:
                    if disc[v] < low[u]:
                        low[u] = disc[v]
            else:
                stack.pop()
                p = parent[u]
                if p != -1:
                    if low[u] < low[p]:
                        low[p] = low[u]
                    if p != start and low[u] >= disc[p]:
                        cut_set.add(p)
        if root_children > 1:
            cut_set.add(start)

    cut_vertices = sorted(cut_set)
    if cut_vertices:
        return FeasibilityReport(
            possibly_feasible=False,
            is_connected=True,
            min_degree=min_deg,
            cut_vertices=cut_vertices,
            finite_edge_count=finite_edges // 2,
            reason=f"存在割点（如 V{cut_vertices[0]}），图非双连通，不存在哈密顿回路",
        )

    return FeasibilityReport(
        possibly_feasible=True,
        is_connected=True,
        min_degree=min_deg,
        cut_vertices=[],
        finite_edge_count=finite_edges // 2,
        reason="通过图论必要条件检验",
    )


def validate_tour(tour: Optional[List[int]], dist_matrix: np.ndarray) -> ValidationResult:
    """
    严格校验一条回路的合法性：
    1. 包含全部 n 个城市，不重复、不遗漏；
    2. 回路中每条边（含末点回起点）均为有限值（不含 +∞）。
    """
    n = dist_matrix.shape[0]
    if tour is None or len(tour) != n:
        return ValidationResult(False, INF, n, "路径长度不等于城市数 n")

    if len(set(tour)) != n or min(tour) < 0 or max(tour) >= n:
        return ValidationResult(False, INF, n, "存在重复访问或非法节点编号")

    total = 0.0
    inf_edges = 0
    for i in range(n):
        u = tour[i]
        v = tour[(i + 1) % n]
        w = float(dist_matrix[u, v])
        if not math.isfinite(w):
            inf_edges += 1
        else:
            total += w

    if inf_edges > 0:
        return ValidationResult(False, INF, inf_edges, f"路径包含 {inf_edges} 条不可达断边(+∞)")

    return ValidationResult(True, total, 0, "合法哈密顿回路")

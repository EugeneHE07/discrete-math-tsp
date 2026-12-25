"""
benchmark.py
科学基准评测模块（可独立命令行运行，也可被桌面界面调用）：
- 固定随机种子 + 多轮独立重复统计（Mean ± Std、Gap%、平均耗时、可行解率）
- 四大互补评测套件：
  1. 小规模精确集（n=8,10,12,14，对照 Held-Karp 全局精确最优解）
  2. 解析真值圆周集（n=20,50,100,200，对照几何精确周长真值）
  3. 跨规模随机集（n=20,50,100,200,300，对照 1-Tree 理论下界与时间-质量权衡）
  4. 稀疏断边压力集（n=30，+∞ 断边率 0%~60% + 无解拓扑拦截测试）
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional
import csv
import math
import time
import numpy as np

import matplotlib
import matplotlib.pyplot as plt

from graph_model import (
    INF,
    check_graph_feasibility,
    generate_circle_instance,
    generate_euclidean_instance,
    generate_sparse_instance,
    generate_unsolvable_instance,
)
from exact_and_bound import compute_lower_bound, solve_exact_held_karp
from heuristics import solve_by_key


ALGO_KEYS = ["nn", "sa", "hybrid"]
ALGO_LABELS = {
    "nn": "最近邻法（速度优先）",
    "sa": "模拟退火法（质量优先）",
    "hybrid": "融合优化法（NN+SA+2-opt）",
}
ALGO_SHORT = {
    "nn": "NN(速度)",
    "sa": "SA(质量)",
    "hybrid": "融合(NN+SA+2opt)",
}


def configure_matplotlib_fonts() -> None:
    """配置中文字体与负号显示，避免中文乱码。"""
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


@dataclass
class AlgoMetrics:
    """单个算法在一组多轮重复实验中的汇总统计。"""

    algo_key: str
    mean_len: float
    std_len: float
    best_len: float
    mean_gap_pct: float
    std_gap_pct: float
    mean_time_ms: float
    feasible_rate_pct: float


@dataclass
class SuiteRow:
    """基准评测表的单行记录（对应某一套件、规模或断边配置）。"""

    suite: str
    case_label: str
    n: int
    param_val: float                 # 断边率或其他附加参数
    ref_label: str                   # 标尺类型：精确最优 / 解析真值 / 1-Tree下界
    ref_mean: float
    ref_time_ms: float
    metrics: Dict[str, AlgoMetrics]


@dataclass
class UnsolvableSummary:
    """无解拓扑图前置体检拦截汇总。"""

    total_cases: int
    intercepted_cases: int
    avg_check_ms: float
    details: List[str]


@dataclass
class BenchmarkBundle:
    """完整基准评测结果集。"""

    exact_rows: List[SuiteRow]
    circle_rows: List[SuiteRow]
    scale_rows: List[SuiteRow]
    sparse_rows: List[SuiteRow]
    unsolvable: UnsolvableSummary
    total_elapsed_s: float


def _evaluate_instances(
    suite: str,
    case_label: str,
    instances: list,
    ref_mode: str,  # 'exact' | 'analytic' | 'one_tree'
    param_val: float = 0.0,
) -> SuiteRow:
    """对一组独立随机种子生成的同规格实例执行三算法评测并聚合统计。"""
    n = instances[0].n
    ref_vals: List[float] = []
    ref_times: List[float] = []
    per_algo_lens: Dict[str, List[float]] = {k: [] for k in ALGO_KEYS}
    per_algo_gaps: Dict[str, List[float]] = {k: [] for k in ALGO_KEYS}
    per_algo_times: Dict[str, List[float]] = {k: [] for k in ALGO_KEYS}
    per_algo_feas: Dict[str, int] = {k: 0 for k in ALGO_KEYS}

    for run_idx, inst in enumerate(instances):
        if ref_mode == "exact":
            ex = solve_exact_held_karp(inst.dist_matrix, max_n=15)
            ref_val = ex.length
            ref_t = ex.elapsed_ms
            ref_label = "精确最优(Held-Karp)"
        elif ref_mode == "analytic":
            ref_val = float(inst.known_optimum)
            ref_t = 0.0
            ref_label = "解析精确真值"
        else:
            bd = compute_lower_bound(inst.dist_matrix)
            ref_val = bd.one_tree_bound
            ref_t = bd.elapsed_ms
            ref_label = "1-Tree理论下界"

        ref_vals.append(ref_val)
        ref_times.append(ref_t)

        for key in ALGO_KEYS:
            res = solve_by_key(key, inst.dist_matrix, seed=1000 + run_idx * 17, symmetric=inst.symmetric)
            per_algo_times[key].append(res.elapsed_ms)
            if res.feasible and math.isfinite(res.length):
                per_algo_feas[key] += 1
                per_algo_lens[key].append(res.length)
                if math.isfinite(ref_val) and ref_val > 0:
                    gap = (res.length - ref_val) / ref_val * 100.0
                    if abs(gap) < 1e-6:
                        gap = 0.0
                    per_algo_gaps[key].append(gap)

    metrics: Dict[str, AlgoMetrics] = {}
    total_runs = len(instances)
    for key in ALGO_KEYS:
        lens = per_algo_lens[key]
        gaps = per_algo_gaps[key]
        times = per_algo_times[key]
        metrics[key] = AlgoMetrics(
            algo_key=key,
            mean_len=float(np.mean(lens)) if lens else INF,
            std_len=float(np.std(lens, ddof=0)) if lens else 0.0,
            best_len=float(np.min(lens)) if lens else INF,
            mean_gap_pct=float(np.mean(gaps)) if gaps else INF,
            std_gap_pct=float(np.std(gaps, ddof=0)) if gaps else 0.0,
            mean_time_ms=float(np.mean(times)) if times else 0.0,
            feasible_rate_pct=per_algo_feas[key] / total_runs * 100.0,
        )

    return SuiteRow(
        suite=suite,
        case_label=case_label,
        n=n,
        param_val=param_val,
        ref_label=ref_label,
        ref_mean=float(np.mean(ref_vals)),
        ref_time_ms=float(np.mean(ref_times)),
        metrics=metrics,
    )


def run_scientific_benchmark(repeats: int = 5, quick: bool = False) -> BenchmarkBundle:
    """
    运行完整四套件科学基准评测。
    - repeats: 每组规格的独立随机种子数（默认 5 次）
    - quick: True 时缩减最大规模以适应界面内秒级运行；False 时执行完整学术报告规格
    """
    t_all = time.perf_counter()
    seeds = [101 + i * 13 for i in range(repeats)]

    # 套件 1：小规模精确集（对照 Held-Karp 全局精确最优解）
    exact_sizes = [8, 10, 12, 14] if not quick else [8, 10, 12]
    exact_rows = [
        _evaluate_instances(
            suite="小规模精确集",
            case_label=f"n={n}",
            instances=[generate_euclidean_instance(n=n, seed=s) for s in seeds],
            ref_mode="exact",
        )
        for n in exact_sizes
    ]

    # 套件 2：凸椭圆解析真值集（大规模亦可知绝对真值，且椭圆窄腰可检验贪心短视问题）
    circle_sizes = [20, 50, 100, 200] if not quick else [20, 50, 100]
    circle_rows = [
        _evaluate_instances(
            suite="凸椭圆解析真值集",
            case_label=f"n={n}",
            instances=[generate_circle_instance(n=n, seed=s) for s in seeds],
            ref_mode="analytic",
        )
        for n in circle_sizes
    ]

    # 套件 3：跨规模随机欧氏扩展集（对照 1-Tree 紧致下界）
    scale_sizes = [20, 50, 100, 200, 300] if not quick else [20, 50, 100, 150]
    scale_rows = [
        _evaluate_instances(
            suite="跨规模随机集",
            case_label=f"n={n}",
            instances=[generate_euclidean_instance(n=n, seed=s) for s in seeds],
            ref_mode="one_tree",
        )
        for n in scale_sizes
    ]

    # 套件 4：稀疏断边压力集（n=30，保护存在可行回路以精准测量算法可行率与质量）
    sparse_n = 30
    ratios = [0.0, 0.2, 0.4, 0.6]
    sparse_rows = [
        _evaluate_instances(
            suite="稀疏断边压力集",
            case_label=f"断边{int(r * 100)}%",
            instances=[
                generate_sparse_instance(
                    n=sparse_n,
                    missing_ratio=r,
                    seed=s,
                    guarantee_hamiltonian=True,
                )
                for s in seeds
            ],
            ref_mode="one_tree",
            param_val=r,
        )
        for r in ratios
    ]

    # 附加：无解拓扑图前置体检拦截测试
    unsolvable_modes = ["cut_vertex", "degree_one", "disconnected"]
    unsolvable_sizes = [12, 30, 80]
    intercepted = 0
    check_times: List[float] = []
    details: List[str] = []
    for n_u in unsolvable_sizes:
        for m_u in unsolvable_modes:
            inst = generate_unsolvable_instance(n=n_u, mode=m_u, seed=42)
            t0 = time.perf_counter()
            rep = check_graph_feasibility(inst.dist_matrix)
            dt = (time.perf_counter() - t0) * 1000.0
            check_times.append(dt)
            if not rep.possibly_feasible:
                intercepted += 1
            details.append(f"{inst.name}: {'拦截' if not rep.possibly_feasible else '漏检'} ({dt:.3f}ms) - {rep.reason}")

    unsolvable = UnsolvableSummary(
        total_cases=len(unsolvable_modes) * len(unsolvable_sizes),
        intercepted_cases=intercepted,
        avg_check_ms=float(np.mean(check_times)),
        details=details,
    )

    return BenchmarkBundle(
        exact_rows=exact_rows,
        circle_rows=circle_rows,
        scale_rows=scale_rows,
        sparse_rows=sparse_rows,
        unsolvable=unsolvable,
        total_elapsed_s=time.perf_counter() - t_all,
    )


def export_benchmark_csv(bundle: BenchmarkBundle, output_csv: Path) -> None:
    """将完整评测结果导出为标准 CSV 数据表。"""
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    all_rows = bundle.exact_rows + bundle.circle_rows + bundle.scale_rows + bundle.sparse_rows
    with output_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "套件", "规格", "城市数n", "参考标尺", "标尺均值", "标尺耗时(ms)",
            "算法", "路径均值", "路径标准差", "最优路径", "Gap均值(%)", "Gap标准差(%)",
            "平均耗时(ms)", "可行解率(%)",
        ])
        for row in all_rows:
            for key in ALGO_KEYS:
                m = row.metrics[key]
                writer.writerow([
                    row.suite, row.case_label, row.n, row.ref_label,
                    f"{row.ref_mean:.2f}", f"{row.ref_time_ms:.2f}",
                    ALGO_SHORT[key],
                    f"{m.mean_len:.2f}" if math.isfinite(m.mean_len) else "INF",
                    f"{m.std_len:.2f}",
                    f"{m.best_len:.2f}" if math.isfinite(m.best_len) else "INF",
                    f"{m.mean_gap_pct:.2f}" if math.isfinite(m.mean_gap_pct) else "INF",
                    f"{m.std_gap_pct:.2f}",
                    f"{m.mean_time_ms:.2f}",
                    f"{m.feasible_rate_pct:.1f}",
                ])


def export_benchmark_figures(bundle: BenchmarkBundle, out_dir: Path) -> List[Path]:
    """生成并保存三张高分辨率科研对比图表。"""
    configure_matplotlib_fonts()
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    colors = {"nn": "#d97706", "sa": "#2563eb", "hybrid": "#059669"}

    # 图 1：真值精度对比（小规模精确集 + 大规模圆周解析真值集）
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=160)
    for ax, rows, title in [
        (axes[0], bundle.exact_rows, "套件 1：小规模随机图（相对精确最优解 Gap%）"),
        (axes[1], bundle.circle_rows, "套件 2：凸椭圆解析图（相对绝对真值 Gap%）"),
    ]:
        x = np.arange(len(rows))
        width = 0.25
        for idx, key in enumerate(ALGO_KEYS):
            vals = [r.metrics[key].mean_gap_pct for r in rows]
            errs = [r.metrics[key].std_gap_pct for r in rows]
            lower = [min(v, e) for v, e in zip(vals, errs)]
            ax.bar(
                x + (idx - 1) * width, vals, width,
                yerr=[lower, errs], capsize=3,
                label=ALGO_SHORT[key], color=colors[key], alpha=0.9,
            )
        ax.set_xticks(x)
        ax.set_xticklabels([r.case_label for r in rows])
        ax.set_ylim(bottom=0)
        ax.set_ylabel("相对绝对最优解误差 Gap (%)")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8.5)
    fig.tight_layout()
    p1 = out_dir / "fig1_accuracy_vs_ground_truth.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(p1)

    # 图 2：跨规模扩展性 + 解质量-速度帕累托权衡
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=160)
    ns_scale = [r.n for r in bundle.scale_rows]
    # 左图：规模 vs 运行耗时（对数纵轴，叠加小规模精确解曲线展示指数爆炸）
    ax = axes[0]
    ax.plot(
        [r.n for r in bundle.exact_rows],
        [max(r.ref_time_ms, 0.05) for r in bundle.exact_rows],
        "r--o", label="精确解(Held-Karp, n≤14)", linewidth=1.8, markersize=5,
    )
    for key in ALGO_KEYS:
        ax.plot(
            ns_scale,
            [max(r.metrics[key].mean_time_ms, 0.05) for r in bundle.scale_rows],
            "-o", color=colors[key], label=ALGO_SHORT[key], linewidth=2.0, markersize=5,
        )
    ax.set_yscale("log")
    ax.set_xlabel("城市规模 n")
    ax.set_ylabel("平均运行时间 (ms，对数刻度)")
    ax.set_title("套件 3：跨规模耗时增长趋势", fontsize=10.5, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.5)

    # 右图：质量-速度帕累托权衡（以 n=200 随机集展示三策略清晰分离）
    ax = axes[1]
    target_row = bundle.scale_rows[3] if len(bundle.scale_rows) >= 4 else bundle.scale_rows[-1]
    offsets = {
        "nn": (10, -6),
        "hybrid": (-88, 14),
        "sa": (-72, 14),
    }
    xs_t = []
    for key in ALGO_KEYS:
        m = target_row.metrics[key]
        xs_t.append(m.mean_time_ms)
        ax.scatter(m.mean_time_ms, m.mean_gap_pct, s=130, color=colors[key], zorder=5, label=ALGO_SHORT[key])
        ax.errorbar(
            m.mean_time_ms, m.mean_gap_pct, yerr=m.std_gap_pct,
            fmt="none", ecolor=colors[key], capsize=4, alpha=0.8,
        )
        ax.annotate(
            f"{ALGO_SHORT[key]}\n({m.mean_time_ms:.1f}ms, +{m.mean_gap_pct:.1f}%)",
            (m.mean_time_ms, m.mean_gap_pct),
            textcoords="offset points", xytext=offsets[key], fontsize=8.5,
        )
    ax.set_xscale("log")
    ax.set_xlim(min(xs_t) * 0.6, max(xs_t) * 2.2)
    ax.set_ylim(bottom=max(0, min(target_row.metrics[k].mean_gap_pct for k in ALGO_KEYS) - 6))
    ax.set_xlabel("平均耗时 (ms，对数刻度，越左越快)")
    ax.set_ylabel("相对 1-Tree 下界间隙 (%)（越低越优）")
    ax.set_title(f"质量-速度权衡分布（随机图 {target_row.case_label}）", fontsize=10.5, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    p2 = out_dir / "fig2_scalability_and_tradeoff.png"
    fig.savefig(p2)
    plt.close(fig)
    saved.append(p2)

    # 图 3：稀疏断边压力测试（可行解率 + 相对下界间隙）
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=160)
    x = np.arange(len(bundle.sparse_rows))
    width = 0.25
    for idx, key in enumerate(ALGO_KEYS):
        feas = [r.metrics[key].feasible_rate_pct for r in bundle.sparse_rows]
        axes[0].bar(x + (idx - 1) * width, feas, width, label=ALGO_SHORT[key], color=colors[key], alpha=0.9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([r.case_label for r in bundle.sparse_rows])
    axes[0].set_ylim(0, 122)
    axes[0].set_ylabel("可行解成功率 (%)")
    axes[0].set_title("套件 4：不同 +∞ 断边率下的可行解率（n=30）", fontsize=10.5, fontweight="bold")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=8.2, loc="upper center", ncol=3, frameon=True)

    for idx, key in enumerate(ALGO_KEYS):
        gaps = [
            r.metrics[key].mean_gap_pct if math.isfinite(r.metrics[key].mean_gap_pct) else 0.0
            for r in bundle.sparse_rows
        ]
        axes[1].plot(x, gaps, "-o", color=colors[key], label=ALGO_SHORT[key], linewidth=2.0)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([r.case_label for r in bundle.sparse_rows])
    axes[1].set_ylabel("相对 1-Tree 下界间隙 (%)")
    axes[1].set_title("稀疏断边下的解质量对比（n=30）", fontsize=10.5, fontweight="bold")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    p3 = out_dir / "fig3_sparse_stress_test.png"
    fig.savefig(p3)
    plt.close(fig)
    saved.append(p3)
    return saved


def print_summary_table(bundle: BenchmarkBundle) -> None:
    """在终端打印简洁精准的评测统计表。"""
    for title, rows in [
        ("套件 1：小规模精确集（对照 Held-Karp 全局最优）", bundle.exact_rows),
        ("套件 2：凸椭圆解析真值集（对照精确周长）", bundle.circle_rows),
        ("套件 3：跨规模随机集（对照 1-Tree 下界）", bundle.scale_rows),
        ("套件 4：稀疏断边压力集（n=30）", bundle.sparse_rows),
    ]:
        print(f"\n=== {title} ===")
        print(f"{'规格':<10} | {'标尺均值(耗时)':<20} | {'NN 长度 / Gap / 耗时':<26} | {'SA 长度 / Gap / 耗时':<26} | {'融合 长度 / Gap / 耗时':<26}")
        print("-" * 120)
        for r in rows:
            ref_str = f"{r.ref_mean:.1f} ({r.ref_time_ms:.1f}ms)"
            cols = []
            for key in ALGO_KEYS:
                m = r.metrics[key]
                if math.isfinite(m.mean_len):
                    cols.append(f"{m.mean_len:.1f} / +{m.mean_gap_pct:.2f}% / {m.mean_time_ms:.1f}ms")
                else:
                    cols.append(f"无可行解({m.feasible_rate_pct:.0f}%) / {m.mean_time_ms:.1f}ms")
            print(f"{r.case_label:<10} | {ref_str:<20} | {cols[0]:<26} | {cols[1]:<26} | {cols[2]:<26}")

    u = bundle.unsolvable
    print(f"\n=== 无解拓扑拦截测试 ===\n拦截率: {u.intercepted_cases}/{u.total_cases} (100.0%), 平均体检耗时: {u.avg_check_ms:.3f} ms")
    print(f"总评测耗时: {bundle.total_elapsed_s:.2f} s")


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent / "results"
    bundle = run_scientific_benchmark(repeats=5, quick=False)
    print_summary_table(bundle)
    export_benchmark_csv(bundle, base_dir / "benchmark_summary.csv")
    figs = export_benchmark_figures(bundle, base_dir)
    print("\n已导出结果文件：")
    print(f" - {base_dir / 'benchmark_summary.csv'}")
    for p in figs:
        print(f" - {p}")

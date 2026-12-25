"""
gui_app.py
极简实用实时交互桌面工作台（Tkinter + 嵌入式 Matplotlib）。
设计原则：
- 左侧仅保留核心参数：图样、规模 n、断边比例、算法选择，默认自动实时求解；
- 右侧双标签视图：实时求解与路径对比 / 科学基准评测（Benchmark）；
- 无冗余装饰与繁杂文字，更改任一参数即刻同步刷新图表与数据表。
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional
import math
import threading
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from graph_model import TSPInstance, check_graph_feasibility, generate_instance
from exact_and_bound import compute_lower_bound, solve_exact_held_karp
from heuristics import SolveResult, solve_by_key
from benchmark import (
    ALGO_KEYS,
    ALGO_SHORT,
    BenchmarkBundle,
    configure_matplotlib_fonts,
    export_benchmark_csv,
    export_benchmark_figures,
    run_scientific_benchmark,
)


SCENARIO_OPTIONS = [
    ("随机欧氏图", "euclidean"),
    ("凸椭圆解析图", "circle"),
    ("聚集分布图", "clustered"),
    ("含 +∞ 稀疏图", "sparse"),
    ("无解测试图", "unsolvable"),
]

ALGO_COLORS = {
    "nn": "#d97706",
    "sa": "#2563eb",
    "hybrid": "#059669",
}


class TSPWorkbenchApp(tk.Tk):
    """TSP 离散数学建模极简实时工作台主窗口。"""

    def __init__(self) -> None:
        super().__init__()
        configure_matplotlib_fonts()

        self.title("TSP 启发式求解与基准评测")
        self.geometry("1220x740")
        self.minsize(980, 620)

        self.seed = 42
        self._debounce_job: Optional[str] = None
        self._bench_running = False
        self._last_bundle: Optional[BenchmarkBundle] = None
        self._last_instance: Optional[TSPInstance] = None

        self._init_style()
        self._build_layout()
        self._run_live_solve()

    def _init_style(self) -> None:
        style = ttk.Style(self)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("TLabel", font=("Microsoft YaHei UI", 9))
        style.configure("Header.TLabel", font=("Microsoft YaHei UI", 10, "bold"))
        style.configure("TButton", font=("Microsoft YaHei UI", 9), padding=5)
        style.configure("TCheckbutton", font=("Microsoft YaHei UI", 9))
        style.configure("Treeview", font=("Consolas", 9), rowheight=26)
        style.configure("Treeview.Heading", font=("Microsoft YaHei UI", 9, "bold"))

    def _build_layout(self) -> None:
        root_pane = ttk.Frame(self, padding=8)
        root_pane.pack(fill=tk.BOTH, expand=True)

        # 左侧极简控制栏（固定宽度）
        left = ttk.Frame(root_pane, width=235, padding=(4, 4, 10, 4))
        left.pack(side=tk.LEFT, fill=tk.Y)
        left.pack_propagate(False)

        ttk.Label(left, text="参数配置", style="Header.TLabel").pack(anchor=tk.W, pady=(0, 8))

        # 1. 图样选择
        ttk.Label(left, text="图样").pack(anchor=tk.W)
        self.scenario_var = tk.StringVar(value=SCENARIO_OPTIONS[0][0])
        scenario_cb = ttk.Combobox(
            left,
            textvariable=self.scenario_var,
            values=[label for label, _ in SCENARIO_OPTIONS],
            state="readonly",
        )
        scenario_cb.pack(fill=tk.X, pady=(2, 12))
        scenario_cb.bind("<<ComboboxSelected>>", self._schedule_live_solve)

        # 2. 规模 n
        n_header = ttk.Frame(left)
        n_header.pack(fill=tk.X)
        ttk.Label(n_header, text="规模 n").pack(side=tk.LEFT)
        self.n_label = ttk.Label(n_header, text="15", font=("Consolas", 10, "bold"))
        self.n_label.pack(side=tk.RIGHT)

        self.n_var = tk.IntVar(value=15)
        n_scale = ttk.Scale(left, from_=6, to=150, variable=self.n_var, command=self._on_n_change)
        n_scale.pack(fill=tk.X, pady=(2, 12))

        # 3. 断边比例 (+∞)
        inf_header = ttk.Frame(left)
        inf_header.pack(fill=tk.X)
        ttk.Label(inf_header, text="断边比例 (+∞)").pack(side=tk.LEFT)
        self.inf_label = ttk.Label(inf_header, text="0%", font=("Consolas", 10, "bold"))
        self.inf_label.pack(side=tk.RIGHT)

        self.inf_var = tk.IntVar(value=0)
        inf_scale = ttk.Scale(left, from_=0, to=70, variable=self.inf_var, command=self._on_inf_change)
        inf_scale.pack(fill=tk.X, pady=(2, 14))

        # 4. 算法选择
        ttk.Separator(left, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=(0, 10))
        ttk.Label(left, text="算法选择", style="Header.TLabel").pack(anchor=tk.W, pady=(0, 6))

        self.algo_vars: Dict[str, tk.BooleanVar] = {
            "nn": tk.BooleanVar(value=True),
            "sa": tk.BooleanVar(value=True),
            "hybrid": tk.BooleanVar(value=True),
        }
        algo_texts = {
            "nn": "最近邻（速度优先）",
            "sa": "模拟退火（质量优先）",
            "hybrid": "融合优化（NN+SA+2-opt）",
        }
        for key in ALGO_KEYS:
            cb = ttk.Checkbutton(
                left,
                text=algo_texts[key],
                variable=self.algo_vars[key],
                command=self._schedule_live_solve,
            )
            cb.pack(anchor=tk.W, pady=3)

        # 快捷操作按钮
        ttk.Separator(left, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=14)
        ttk.Button(left, text="换一组点", command=self._next_seed).pack(fill=tk.X, pady=3)
        ttk.Button(left, text="导出当前图", command=self._export_live_figure).pack(fill=tk.X, pady=3)

        # 底部状态行
        self.status_var = tk.StringVar(value="就绪")
        ttk.Label(
            left,
            textvariable=self.status_var,
            foreground="#475569",
            wraplength=215,
        ).pack(side=tk.BOTTOM, anchor=tk.W, pady=(8, 2))

        # 右侧双标签主视图
        right = ttk.Frame(root_pane)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.notebook = ttk.Notebook(right)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        self._build_live_tab()
        self._build_benchmark_tab()

    def _build_live_tab(self) -> None:
        tab = ttk.Frame(self.notebook, padding=6)
        self.notebook.add(tab, text=" 实时求解 ")

        # 上半区：嵌入式双子图（左：路径拓扑图，右：收敛曲线）
        self.live_fig = Figure(figsize=(9.2, 4.3), dpi=100)
        self.ax_route = self.live_fig.add_subplot(1, 2, 1)
        self.ax_curve = self.live_fig.add_subplot(1, 2, 2)
        self.live_canvas = FigureCanvasTkAgg(self.live_fig, master=tab)
        self.live_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # 下半区：精简结果表
        cols = ("algo", "length", "gap", "time_ms", "status")
        self.live_tree = ttk.Treeview(tab, columns=cols, show="headings", height=5)
        headings = {
            "algo": ("方案", 200),
            "length": ("路径总长", 110),
            "gap": ("相对标尺 Gap", 130),
            "time_ms": ("耗时 (ms)", 100),
            "status": ("结果状态", 240),
        }
        for col, (text, width) in headings.items():
            self.live_tree.heading(col, text=text)
            self.live_tree.column(col, width=width, anchor=tk.CENTER if col != "algo" else tk.W)
        self.live_tree.pack(fill=tk.X, pady=(6, 0))

    def _build_benchmark_tab(self) -> None:
        tab = ttk.Frame(self.notebook, padding=6)
        self.notebook.add(tab, text=" 基准评测 (Benchmark) ")

        top_bar = ttk.Frame(tab)
        top_bar.pack(fill=tk.X, pady=(0, 6))
        self.bench_btn = ttk.Button(top_bar, text="运行四套件基准评测", command=self._start_benchmark)
        self.bench_btn.pack(side=tk.LEFT)
        ttk.Button(top_bar, text="导出报告图表与 CSV", command=self._export_benchmark).pack(side=tk.LEFT, padx=8)
        self.bench_status = tk.StringVar(value="点击运行（固定 5 组随机种子，覆盖真值精度、规模扩展与断边压力）")
        ttk.Label(top_bar, textvariable=self.bench_status, foreground="#475569").pack(side=tk.LEFT, padx=6)

        # 中间：基准评测双图
        self.bench_fig = Figure(figsize=(9.2, 3.8), dpi=100)
        self.ax_b1 = self.bench_fig.add_subplot(1, 2, 1)
        self.ax_b2 = self.bench_fig.add_subplot(1, 2, 2)
        self.bench_canvas = FigureCanvasTkAgg(self.bench_fig, master=tab)
        self.bench_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # 下方：汇总统计表
        bcols = ("suite", "case", "ref", "nn", "sa", "hybrid")
        self.bench_tree = ttk.Treeview(tab, columns=bcols, show="headings", height=7)
        bheads = {
            "suite": ("套件", 130),
            "case": ("规格", 75),
            "ref": ("标尺均值", 125),
            "nn": ("NN (Gap / 耗时 / 可行率)", 180),
            "sa": ("SA (Gap / 耗时 / 可行率)", 180),
            "hybrid": ("融合 (Gap / 耗时 / 可行率)", 190),
        }
        for col, (text, width) in bheads.items():
            self.bench_tree.heading(col, text=text)
            self.bench_tree.column(col, width=width, anchor=tk.CENTER if col != "suite" else tk.W)
        self.bench_tree.pack(fill=tk.X, pady=(6, 0))

    def _current_scenario_key(self) -> str:
        label = self.scenario_var.get()
        for text, key in SCENARIO_OPTIONS:
            if text == label:
                return key
        return "euclidean"

    def _on_n_change(self, val: str) -> None:
        n_val = int(round(float(val)))
        self.n_label.config(text=str(n_val))
        self._schedule_live_solve()

    def _on_inf_change(self, val: str) -> None:
        # 步进对齐到 5%
        pct = int(round(float(val) / 5.0) * 5)
        self.inf_label.config(text=f"{pct}%")
        self._schedule_live_solve()

    def _next_seed(self) -> None:
        self.seed += 1
        self._run_live_solve()

    def _schedule_live_solve(self, _event=None) -> None:
        if self._debounce_job is not None:
            self.after_cancel(self._debounce_job)
        self._debounce_job = self.after(80, self._run_live_solve)

    def _run_live_solve(self) -> None:
        self._debounce_job = None
        n = int(round(float(self.n_var.get())))
        inf_pct = int(round(float(self.inf_var.get()) / 5.0) * 5)
        scenario = self._current_scenario_key()

        # 选中稀疏图但断边滑块为 0 时默认按 30% 展示
        missing_ratio = inf_pct / 100.0
        if scenario == "sparse" and missing_ratio == 0.0:
            missing_ratio = 0.30
            self.inf_var.set(30)
            self.inf_label.config(text="30%")

        inst = generate_instance(scenario=scenario, n=n, missing_ratio=missing_ratio, seed=self.seed)
        self._last_instance = inst

        # 后台执行图论必要条件预判（不在左侧堆砌说明文字，仅拦截无解并在结果区简明提示）
        feas = check_graph_feasibility(inst.dist_matrix)

        for item in self.live_tree.get_children():
            self.live_tree.delete(item)

        if not feas.possibly_feasible:
            self._draw_live_plots(inst, {}, ref_val=None, ref_label="", unsolvable_msg=feas.reason)
            self.live_tree.insert("", tk.END, values=("图论预判", "—", "—", "< 0.1", f"无解：{feas.reason}"))
            self.status_var.set(f"已拦截无解图（n={n}）")
            return

        # 计算理论参考标尺
        ref_val: Optional[float] = None
        ref_label = ""
        ref_time = 0.0
        if inst.known_optimum is not None:
            ref_val = inst.known_optimum
            ref_label = "解析真值"
        elif n <= 15:
            ex = solve_exact_held_karp(inst.dist_matrix, max_n=15)
            if ex.feasible:
                ref_val = ex.length
                ref_label = "精确最优"
                ref_time = ex.elapsed_ms
            else:
                self._draw_live_plots(inst, {}, ref_val=None, ref_label="", unsolvable_msg=ex.note)
                self.live_tree.insert("", tk.END, values=("精确校验", "—", "—", f"{ex.elapsed_ms:.1f}", "无哈密顿回路"))
                self.status_var.set(f"精确搜索确认无解（n={n}）")
                return
        else:
            bd = compute_lower_bound(inst.dist_matrix)
            if bd.valid:
                ref_val = bd.one_tree_bound
                ref_label = "1-Tree下界"
                ref_time = bd.elapsed_ms

        if ref_val is not None:
            self.live_tree.insert(
                "", tk.END,
                values=(f"参考标尺（{ref_label}）", f"{ref_val:.2f}", "0.00%", f"{ref_time:.2f}", "理论基准"),
            )

        selected = [k for k in ALGO_KEYS if self.algo_vars[k].get()]
        results: Dict[str, SolveResult] = {}
        total_ms = 0.0
        for key in selected:
            res = solve_by_key(key, inst.dist_matrix, seed=self.seed + 100, symmetric=inst.symmetric)
            results[key] = res
            total_ms += res.elapsed_ms
            if res.feasible and math.isfinite(res.length):
                if ref_val and ref_val > 0:
                    gap = (res.length - ref_val) / ref_val * 100.0
                    if abs(gap) < 1e-6:
                        gap = 0.0
                    gap_str = f"+{gap:.2f}%"
                else:
                    gap_str = "—"
                len_str = f"{res.length:.2f}"
                status_str = "合法回路"
            else:
                len_str = "无可行解"
                gap_str = "—"
                status_str = res.note
            self.live_tree.insert(
                "", tk.END,
                values=(res.algo_name, len_str, gap_str, f"{res.elapsed_ms:.2f}", status_str),
            )

        self._draw_live_plots(inst, results, ref_val=ref_val, ref_label=ref_label)
        self.status_var.set(f"已同步 · n={n} · 总耗时 {total_ms:.1f} ms")

    def _draw_live_plots(
        self,
        inst: TSPInstance,
        results: Dict[str, SolveResult],
        ref_val: Optional[float],
        ref_label: str,
        unsolvable_msg: str = "",
    ) -> None:
        self.ax_route.clear()
        self.ax_curve.clear()

        coords = inst.coords
        n = inst.n

        # 左图：城市拓扑与最优回路
        if coords is not None:
            # 稀疏图或无解图绘制部分可行边背景（节点过多时仅绘代表边防视觉杂乱）
            if (inst.missing_ratio > 0 or unsolvable_msg) and n <= 50:
                for i in range(n):
                    for j in range(i + 1, n):
                        if math.isfinite(float(inst.dist_matrix[i, j])):
                            self.ax_route.plot(
                                [coords[i, 0], coords[j, 0]],
                                [coords[i, 1], coords[j, 1]],
                                color="#cbd5e1", linewidth=0.6, alpha=0.55, zorder=1,
                            )

            # 绘制对比路径：优先凸显融合优化（或当前最优可行解），叠淡色 NN 对比
            feasible_res = {k: r for k, r in results.items() if r.feasible}
            if "nn" in feasible_res and len(feasible_res) > 1:
                self._plot_tour(self.ax_route, coords, feasible_res["nn"].tour, color=ALGO_COLORS["nn"], ls="--", lw=1.2, alpha=0.65, label="NN(速度)")

            best_key = None
            if feasible_res:
                best_key = min(feasible_res.keys(), key=lambda k: feasible_res[k].length)
                self._plot_tour(
                    self.ax_route, coords, feasible_res[best_key].tour,
                    color=ALGO_COLORS[best_key], ls="-", lw=2.1, alpha=0.95,
                    label=f"最优: {ALGO_SHORT[best_key]} ({feasible_res[best_key].length:.1f})",
                )

            self.ax_route.scatter(coords[:, 0], coords[:, 1], s=26 if n <= 60 else 12, color="#1e293b", zorder=4)
            self.ax_route.scatter(coords[0, 0], coords[0, 1], s=48 if n <= 60 else 24, color="#ef4444", zorder=5)
            if n <= 25:
                for idx in range(n):
                    self.ax_route.annotate(str(idx), (coords[idx, 0], coords[idx, 1]), xytext=(3, 3), textcoords="offset points", fontsize=7.5, color="#334155")

            title = f"{inst.name}" if not unsolvable_msg else f"{inst.name}（无解）"
            self.ax_route.set_title(title, fontsize=10, fontweight="bold")
            self.ax_route.set_aspect("equal", adjustable="datalim")
            self.ax_route.grid(True, linestyle="--", alpha=0.3)
            if feasible_res:
                self.ax_route.legend(fontsize=8, loc="best")

        # 右图：迭代收敛曲线
        if unsolvable_msg:
            self.ax_curve.text(0.5, 0.5, f"无哈密顿回路\n{unsolvable_msg}", ha="center", va="center", fontsize=11, color="#dc2626")
            self.ax_curve.set_axis_off()
        else:
            valid_curves = False
            for key in ALGO_KEYS:
                if key not in results:
                    continue
                res = results[key]
                if not res.feasible:
                    continue
                xs = [p[0] for p in res.history]
                ys = [p[1] for p in res.history]
                # 过滤罚分阶段极端大值以便清晰看收敛细节
                if ref_val and ref_val > 0:
                    cap = max(res.length * 2.5, ref_val * 3.0)
                    ys = [min(y, cap) for y in ys]
                self.ax_curve.plot(xs, ys, color=ALGO_COLORS[key], linewidth=1.9, label=f"{ALGO_SHORT[key]} ({res.length:.1f})")
                valid_curves = True

            if ref_val is not None and math.isfinite(ref_val):
                self.ax_curve.axhline(ref_val, color="#64748b", linestyle="--", linewidth=1.3, label=f"{ref_label} ({ref_val:.1f})")

            self.ax_curve.set_title("收敛对比", fontsize=10, fontweight="bold")
            self.ax_curve.set_xlabel("求解进度 (%)")
            self.ax_curve.set_ylabel("路径总长")
            self.ax_curve.grid(True, linestyle="--", alpha=0.35)
            if valid_curves or ref_val is not None:
                self.ax_curve.legend(fontsize=8, loc="best")

        self.live_fig.tight_layout()
        self.live_canvas.draw_idle()

    @staticmethod
    def _plot_tour(ax, coords: np.ndarray, tour: List[int], color: str, ls: str, lw: float, alpha: float, label: str) -> None:
        pts = coords[tour + [tour[0]]]
        ax.plot(pts[:, 0], pts[:, 1], color=color, linestyle=ls, linewidth=lw, alpha=alpha, label=label, zorder=3)

    def _export_live_figure(self) -> None:
        out_dir = Path(__file__).resolve().parent / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"live_snapshot_n{self.n_var.get()}.png"
        self.live_fig.savefig(path, dpi=160)
        self.status_var.set(f"已保存：{path.name}")

    def _start_benchmark(self) -> None:
        if self._bench_running:
            return
        self._bench_running = True
        self.bench_btn.config(state=tk.DISABLED)
        self.bench_status.set("正在运行四套件基准评测（约 5 秒）…")

        def worker() -> None:
            bundle = run_scientific_benchmark(repeats=5, quick=False)
            self.after(0, lambda: self._on_benchmark_done(bundle))

        threading.Thread(target=worker, daemon=True).start()

    def _on_benchmark_done(self, bundle: BenchmarkBundle) -> None:
        self._bench_running = False
        self._last_bundle = bundle
        self.bench_btn.config(state=tk.NORMAL)
        u = bundle.unsolvable
        self.bench_status.set(
            f"评测完成（{bundle.total_elapsed_s:.2f}s）｜无解拦截 {u.intercepted_cases}/{u.total_cases} ({u.avg_check_ms:.2f}ms)"
        )

        # 刷新表格
        for item in self.bench_tree.get_children():
            self.bench_tree.delete(item)
        for row in bundle.exact_rows + bundle.circle_rows + bundle.scale_rows + bundle.sparse_rows:
            vals = [row.suite, row.case_label, f"{row.ref_mean:.1f} ({row.ref_label[:4]})"]
            for key in ALGO_KEYS:
                m = row.metrics[key]
                gap_s = f"+{m.mean_gap_pct:.1f}%" if math.isfinite(m.mean_gap_pct) else "无解"
                vals.append(f"{gap_s} / {m.mean_time_ms:.1f}ms / {m.feasible_rate_pct:.0f}%")
            self.bench_tree.insert("", tk.END, values=vals)

        # 刷新两张核心基准图
        self.ax_b1.clear()
        self.ax_b2.clear()

        # 左图：跨规模耗时（对数轴）
        ns = [r.n for r in bundle.scale_rows]
        self.ax_b1.plot(
            [r.n for r in bundle.exact_rows],
            [max(r.ref_time_ms, 0.05) for r in bundle.exact_rows],
            "r--o", label="精确解(n≤14)", linewidth=1.6, markersize=4,
        )
        for key in ALGO_KEYS:
            self.ax_b1.plot(
                ns,
                [max(r.metrics[key].mean_time_ms, 0.05) for r in bundle.scale_rows],
                "-o", color=ALGO_COLORS[key], label=ALGO_SHORT[key], linewidth=1.8, markersize=4,
            )
        self.ax_b1.set_yscale("log")
        self.ax_b1.set_title("跨规模耗时对比", fontsize=10, fontweight="bold")
        self.ax_b1.set_xlabel("城市数 n")
        self.ax_b1.set_ylabel("耗时 (ms, 对数)")
        self.ax_b1.grid(True, linestyle="--", alpha=0.35)
        self.ax_b1.legend(fontsize=8)

        # 右图：质量-速度权衡（n=200）
        target = bundle.scale_rows[3] if len(bundle.scale_rows) >= 4 else bundle.scale_rows[-1]
        offsets = {"nn": (8, -6), "hybrid": (-84, 12), "sa": (-66, 12)}
        xs_t = []
        for key in ALGO_KEYS:
            m = target.metrics[key]
            xs_t.append(m.mean_time_ms)
            self.ax_b2.scatter(m.mean_time_ms, m.mean_gap_pct, s=110, color=ALGO_COLORS[key], zorder=5)
            self.ax_b2.errorbar(m.mean_time_ms, m.mean_gap_pct, yerr=m.std_gap_pct, fmt="none", ecolor=ALGO_COLORS[key], capsize=3)
            self.ax_b2.annotate(
                f"{ALGO_SHORT[key]}\n({m.mean_time_ms:.1f}ms, +{m.mean_gap_pct:.1f}%)",
                (m.mean_time_ms, m.mean_gap_pct),
                textcoords="offset points", xytext=offsets[key], fontsize=8,
            )
        self.ax_b2.set_xscale("log")
        self.ax_b2.set_xlim(min(xs_t) * 0.6, max(xs_t) * 2.2)
        self.ax_b2.set_title(f"质量-速度权衡 ({target.case_label})", fontsize=10, fontweight="bold")
        self.ax_b2.set_xlabel("平均耗时 (ms, 对数)")
        self.ax_b2.set_ylabel("相对 1-Tree 下界 Gap (%)")
        self.ax_b2.grid(True, linestyle="--", alpha=0.35)

        self.bench_fig.tight_layout()
        self.bench_canvas.draw_idle()

    def _export_benchmark(self) -> None:
        if self._last_bundle is None:
            messagebox.showinfo("提示", "请先点击「运行四套件基准评测」。")
            return
        out_dir = Path(__file__).resolve().parent / "results"
        export_benchmark_csv(self._last_bundle, out_dir / "benchmark_summary.csv")
        export_benchmark_figures(self._last_bundle, out_dir)
        self.bench_status.set(f"已导出 CSV 与 3 张高清图表至 {out_dir}")


def launch_gui() -> None:
    app = TSPWorkbenchApp()
    app.mainloop()

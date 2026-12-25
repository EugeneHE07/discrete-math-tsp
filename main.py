"""
main.py
项目统一入口：
- 默认启动极简实时交互桌面工作台：`python main.py`
- 命令行运行完整四套件基准评测并导出报告图表：`python main.py --benchmark`
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="TSP 离散数学建模与启发式求解系统")
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="命令行模式运行完整四套件科学基准评测并导出 CSV 与图表",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="基准评测每组规模独立重复次数（默认 5）",
    )
    args = parser.parse_args()

    if args.benchmark:
        from benchmark import (
            export_benchmark_csv,
            export_benchmark_figures,
            print_summary_table,
            run_scientific_benchmark,
        )

        out_dir = Path(__file__).resolve().parent / "results"
        bundle = run_scientific_benchmark(repeats=args.repeats, quick=False)
        print_summary_table(bundle)
        export_benchmark_csv(bundle, out_dir / "benchmark_summary.csv")
        figs = export_benchmark_figures(bundle, out_dir)
        print("\n已导出结果文件：")
        print(f" - {out_dir / 'benchmark_summary.csv'}")
        for p in figs:
            print(f" - {p}")
    else:
        from gui_app import launch_gui

        launch_gui()


if __name__ == "__main__":
    main()

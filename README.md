# 任意规模旅行商问题（TSP）离散数学建模与启发式求解（C++17）

南京航空航天大学离散数学建模课程设计（题 5：6.6.8）。纯标准 C++17 实现，涵盖图论建模与前置无解判定、三层递进启发式求解、四套件科学基准评测与原生 Win32+GDI+ 实时桌面工作台。

## 核心架构

```text
src/
├── graph_model.hpp/.cpp       # 离散图模型、多场景生成器（含 +∞ 断边与无解拓扑）、前置体检与校验
├── exact_and_bound.hpp/.cpp   # 小规模状态压缩精确最优解 (n<=16) + 大规模 Prim 1-Tree 理论下界
├── heuristics.hpp/.cpp        # ① NN（速度优先）② SA（质量优先）③ HYBRID NN+SA+2-opt（融合优化）
├── benchmark.hpp/.cpp         # 四套件科学基准评测、多轮均值±标准差统计、CSV 与 SVG 图表导出
├── main_gui.cpp               # 极简实时桌面工具（图样 / 规模 / 断边比例 / 算法选择，改动即刻求解）
└── main_bench.cpp             # 命令行批量基准评测入口
```

## 快速编译与运行（Windows / MinGW-w64 `g++`）

```powershell
# 一键编译 tsp_bench.exe 与 tsp_app.exe
.\build.ps1

# 启动极简实时桌面交互界面
.\tsp_app.exe

# 运行全套科学基准评测并导出 results/ 下的 CSV 与 SVG 矢量图
.\tsp_bench.exe
```

## 实验成果与报告
* 完整课程设计报告见 [report.md](report.md)
* 基准原始统计数据见 `results/benchmark_summary.csv`
* 导出矢量对比图表见 `results/pareto_tradeoff.svg`、`results/scaling_runtime_gap.svg`、`results/sparse_stress.svg`

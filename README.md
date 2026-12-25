# 任意规模旅行商问题（TSP）离散数学建模与启发式求解（C++17）

南京航空航天大学离散数学建模课程设计（题 5：6.6.8）。纯标准 C++17 实现，结构精简清晰，涵盖图论建模、前置无解判定、三层递进启发式求解、多场景分组对比测试与原生 Win32+GDI+ 极简实时界面。

## 模块结构

```text
src/
├── graph_model.hpp/.cpp       # 离散图模型、4类测试图生成（含 +∞ 断边与无解拓扑）、前置检查与合法性校验
├── exact_and_bound.hpp/.cpp   # 小规模精确最优解 (n<=15) + 大规模 Prim 1-Tree 理论下界
├── heuristics.hpp/.cpp        # ① NN（速度优先）② SA（质量优先）③ HYBRID NN+SA+2-opt（融合优化）
├── test_compare.cpp           # 极简分组对比测试（小规模/圆周真值/规模扩展/断边压力/无解拦截，导出 CSV）
└── main_gui.cpp               # 极简单页实时桌面工具（图样 / 规模 / 断边比例 / 算法勾选，参数一动即刻求解）
```

## 编译与运行（Windows / MinGW-w64 `g++`）

```powershell
# 一键编译 tsp_test.exe 与 tsp_app.exe
.\build.ps1

# 启动极简实时桌面界面
.\tsp_app.exe

# 运行分组对比测试并导出 results/compare_results.csv
.\tsp_test.exe
```

## 报告与结果
* 完整课程设计报告见 [report.md](report.md)
* 分组对比测试数据见 `results/compare_results.csv`

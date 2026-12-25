#pragma once

#include "exact_and_bound.hpp"
#include "graph_model.hpp"
#include "heuristics.hpp"

#include <functional>
#include <string>
#include <vector>

namespace tsp {

struct AlgoBenchStats {
    std::string algo_id;
    std::string algo_name;
    int runs = 0;
    int feasible_runs = 0;
    double feasible_rate = 0.0; // 0..100 (%)
    double mean_length = INF;
    double std_length = 0.0;
    double best_length = INF;
    double worst_length = INF;
    double mean_gap_pct = INF;  // 相对参考标尺的平均间隙 (%)
    double std_gap_pct = 0.0;
    double mean_time_ms = 0.0;
    double std_time_ms = 0.0;
};

struct CaseBenchSummary {
    std::string suite_name;     // SmallExact / CircleExact / Scaling / SparseInf
    std::string case_label;
    int n = 0;
    double inf_ratio = 0.0;
    std::string ref_type;       // "ExactDP" / "Analytic" / "1-TreeBound"
    double ref_mean = INF;
    double ref_time_ms = 0.0;
    std::vector<AlgoBenchStats> algos; // 按 NN, SA, HYBRID 顺序
};

struct UnsolvableCheckSummary {
    int total_cases = 0;
    int intercepted_cases = 0;
    double mean_check_ms = 0.0;
};

struct FullBenchmarkReport {
    std::vector<CaseBenchSummary> cases;
    UnsolvableCheckSummary unsolvable_summary;
};

// 运行全部 4 大科学基准测试套件（可通过 progress_cb 向 CLI 或 GUI 实时反馈进度）
FullBenchmarkReport run_full_benchmark(
    int repeats = 5,
    bool quick_mode = false,
    const std::function<void(int done, int total, const std::string& msg)>& progress_cb = nullptr);

// 导出 CSV 统计总表
bool export_benchmark_csv(const FullBenchmarkReport& report, const std::string& filepath);

// 导出 3 张科学评测矢量图（SVG）：帕累托权衡图、跨规模扩展图、断边压力图
bool export_benchmark_svgs(const FullBenchmarkReport& report, const std::string& out_dir);

} // namespace tsp

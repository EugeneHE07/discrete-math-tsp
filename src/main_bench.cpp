#include "benchmark.hpp"

#include <iomanip>
#include <iostream>

int main() {
    std::cout << "=== TSP 科学基准评测（C++17 -O2）===\n";
    auto report = tsp::run_full_benchmark(
        5, false, [](int done, int total, const std::string& msg) {
            std::cout << "[" << done << "/" << total << "] " << msg << "\n";
        });

    std::cout << "\n--- 评测汇总表（均值 ± 标准差，Gap% 相对标尺）---\n";
    for (const auto& c : report.cases) {
        std::cout << "\n[" << c.suite_name << "] " << c.case_label
                  << " | 标尺(" << c.ref_type << ")=" << std::fixed << std::setprecision(2)
                  << c.ref_mean << " (标尺耗时 " << std::setprecision(2) << c.ref_time_ms << " ms)\n";
        for (const auto& a : c.algos) {
            std::cout << "  " << std::left << std::setw(8) << a.algo_id
                      << " | 可行=" << std::setw(5) << std::setprecision(1) << a.feasible_rate << "%";
            if (a.feasible_runs == 0) {
                std::cout << " | 长度=N/A               | Gap=N/A   ";
            } else {
                std::cout << " | 长度=" << std::setw(8) << std::setprecision(2) << a.mean_length
                          << " ± " << std::setw(6) << a.std_length
                          << " | Gap=" << std::setw(6) << a.mean_gap_pct << "%";
            }
            std::cout << " | 耗时=" << std::setw(7) << std::setprecision(2) << a.mean_time_ms << " ms\n";
        }
    }

    std::cout << "\n[Unsolvable Precheck] 拦截 "
              << report.unsolvable_summary.intercepted_cases << "/"
              << report.unsolvable_summary.total_cases
              << "，平均耗时 " << std::fixed << std::setprecision(4)
              << report.unsolvable_summary.mean_check_ms << " ms\n";

    bool csv_ok = tsp::export_benchmark_csv(report, "results/benchmark_summary.csv");
    bool svg_ok = tsp::export_benchmark_svgs(report, "results");
    std::cout << "\n导出结果: CSV=" << (csv_ok ? "OK" : "FAIL")
              << ", SVGs=" << (svg_ok ? "OK" : "FAIL") << "\n";
    return 0;
}

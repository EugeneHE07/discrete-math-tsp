#include "exact_and_bound.hpp"
#include "graph_model.hpp"
#include "heuristics.hpp"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

// 运行单个测试配置：用 5 个固定随机种子重复求平均，对比三种算法的长度、误差和耗时
void run_case(const std::string& group, const std::string& label,
              int n, tsp::Scenario scenario, double inf_ratio,
              bool use_exact, std::ofstream& csv) {
    const int REPEATS = 5;
    double sum_ref = 0.0;
    int ref_cnt = 0;
    std::string ref_type = "1-Tree下界";

    double sum_len[3] = {0, 0, 0};
    double sum_time[3] = {0, 0, 0};
    int ok_cnt[3] = {0, 0, 0};

    for (int r = 0; r < REPEATS; ++r) {
        unsigned int seed = 1000u + static_cast<unsigned int>(n * 31 + r * 131);
        tsp::CityGraph g = tsp::generate_graph(n, scenario, inf_ratio, seed);

        // 1. 计算参考标尺（解析真值 / 小规模精确最优解 / 理论下界）
        double ref_val = tsp::INF;
        if (g.known_exact > 0.0) {
            ref_type = "解析最优";
            ref_val = g.known_exact;
        } else if (use_exact && n <= 15) {
            ref_type = "精确最优";
            auto ex = tsp::solve_exact_dp(g, 15);
            if (ex.solved && ex.feasible) ref_val = ex.length;
        } else {
            auto br = tsp::compute_lower_bound(g);
            if (br.valid) ref_val = br.one_tree_bound;
        }
        if (!tsp::is_inf(ref_val)) {
            sum_ref += ref_val;
            ++ref_cnt;
        }

        // 2. 分别调用三种算法求解并累计耗时与合法路径长度
        tsp::SolveResult res[3] = {
            tsp::solve_nearest_neighbor(g, seed + 1),
            tsp::solve_simulated_annealing(g, seed + 2),
            tsp::solve_hybrid_nn_sa_2opt(g, seed + 3)
        };
        for (int a = 0; a < 3; ++a) {
            sum_time[a] += res[a].time_ms;
            if (res[a].feasible && !tsp::is_inf(res[a].length)) {
                sum_len[a] += res[a].length;
                ++ok_cnt[a];
            }
        }
    }

    double avg_ref = (ref_cnt > 0) ? (sum_ref / ref_cnt) : tsp::INF;
    const char* names[3] = {"NN", "SA", "HYBRID"};

    std::cout << "\n[" << group << "] " << label
              << " | " << ref_type << "=" << std::fixed << std::setprecision(2) << avg_ref << "\n";

    for (int a = 0; a < 3; ++a) {
        double rate = 100.0 * ok_cnt[a] / REPEATS;
        double avg_t = sum_time[a] / REPEATS;
        double avg_l = (ok_cnt[a] > 0) ? (sum_len[a] / ok_cnt[a]) : tsp::INF;
        double gap = (!tsp::is_inf(avg_l) && !tsp::is_inf(avg_ref) && avg_ref > 1e-9)
                         ? std::max(0.0, (avg_l - avg_ref) / avg_ref * 100.0)
                         : tsp::INF;

        std::cout << "  " << std::left << std::setw(7) << names[a]
                  << " | 可行=" << std::setw(5) << std::setprecision(0) << rate << "%";
        if (ok_cnt[a] == 0) {
            std::cout << " | 均长=N/A      | Gap=N/A   ";
        } else {
            std::cout << " | 均长=" << std::setw(8) << std::setprecision(2) << avg_l
                      << " | Gap=" << std::setw(5) << gap << "%";
        }
        std::cout << " | 耗时=" << std::setw(6) << std::setprecision(2) << avg_t << " ms\n";

        csv << group << ",\"" << label << "\"," << n << ","
            << static_cast<int>(std::round(inf_ratio * 100)) << "," << ref_type << ","
            << std::fixed << std::setprecision(2) << avg_ref << "," << names[a] << ","
            << std::setprecision(0) << rate << ",";
        if (ok_cnt[a] == 0) csv << "N/A,N/A,";
        else csv << std::setprecision(2) << avg_l << "," << gap << ",";
        csv << std::setprecision(2) << avg_t << "\n";
    }
}

int main() {
    std::ofstream csv("results/compare_results.csv", std::ios::binary);
    csv << "\xEF\xBB\xBF"
        << "Group,Case,N,InfRatioPct,RefType,RefValue,Algo,FeasiblePct,AvgLength,GapPct,AvgTimeMs\n";

    std::cout << "=== TSP 三种算法对比测试（每组 5 种子平均）===\n";

    // 1. 小规模精确对照（有绝对最优解）
    for (int n : {10, 12, 15}) {
        run_case("小规模精确", "随机欧氏 n=" + std::to_string(n),
                 n, tsp::Scenario::EuclideanComplete, 0.0, true, csv);
    }

    // 2. 圆周已知最优测试（大规模也能校验精确误差）
    for (int n : {50, 100, 200}) {
        run_case("圆周真值", "圆周分布 n=" + std::to_string(n),
                 n, tsp::Scenario::CircleExact, 0.0, false, csv);
    }

    // 3. 规模适应性测试（n 从 20 扩到 400）
    for (int n : {20, 50, 100, 200, 400}) {
        run_case("规模扩展", "随机欧氏 n=" + std::to_string(n),
                 n, tsp::Scenario::EuclideanComplete, 0.0, false, csv);
    }

    // 4. 含 +∞ 断边稀疏图测试（n=40，逐步加大断边比例）
    for (double ratio : {0.0, 0.30, 0.60, 0.75}) {
        int pct = static_cast<int>(std::round(ratio * 100));
        run_case("断边压力", "稀疏图 n=40 (+∞=" + std::to_string(pct) + "%)",
                 40, tsp::Scenario::SparseInf, ratio, false, csv);
    }

    // 5. 无解图前置检查验证
    int blocked = 0;
    for (int i = 0; i < 20; ++i) {
        tsp::CityGraph g = tsp::generate_graph(10 + (i % 4) * 10, tsp::Scenario::Unsolvable, 0.0, 5000u + i);
        if (!tsp::check_hamiltonian_necessary(g).feasible) ++blocked;
    }
    std::cout << "\n[无解拦截测试] 成功拦截 " << blocked << "/20 组无解拓扑图\n";
    std::cout << "结果表已保存至 results/compare_results.csv\n";
    return 0;
}

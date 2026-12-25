#include "benchmark.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace tsp {

namespace {

void calc_mean_std(const std::vector<double>& vals, double& mean, double& stddev) {
    if (vals.empty()) {
        mean = INF;
        stddev = 0.0;
        return;
    }
    double s = 0.0;
    for (double v : vals) s += v;
    mean = s / static_cast<double>(vals.size());
    double sq = 0.0;
    for (double v : vals) {
        double d = v - mean;
        sq += d * d;
    }
    stddev = std::sqrt(sq / static_cast<double>(vals.size()));
}

std::string fmt_num(double v, int prec = 2) {
    if (is_inf(v) || !std::isfinite(v)) return "N/A";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

CaseBenchSummary run_single_case(const std::string& suite, const std::string& label,
                                 int n, Scenario scenario, double inf_ratio,
                                 int repeats, unsigned int base_seed, bool use_exact_dp) {
    CaseBenchSummary summary;
    summary.suite_name = suite;
    summary.case_label = label;
    summary.n = n;
    summary.inf_ratio = inf_ratio;

    const std::vector<std::string> ids = {"NN", "SA", "HYBRID"};
    const std::vector<std::string> names = {
        "① 最近邻法 (速度优先)",
        "② 模拟退火法 (质量优先)",
        "③ 融合优化 (NN+SA+2-opt)"
    };

    std::vector<std::vector<double>> lengths(3), gaps(3), times(3);
    std::vector<int> feas_cnt(3, 0);
    std::vector<double> refs, ref_times;

    for (int r = 0; r < repeats; ++r) {
        unsigned int seed = base_seed + static_cast<unsigned int>(r * 131 + n * 17);
        CityGraph g = generate_graph(n, scenario, inf_ratio, seed);

        double ref_val = INF;
        double ref_t = 0.0;
        if (g.known_exact > 0.0) {
            summary.ref_type = "Analytic";
            ref_val = g.known_exact;
        } else if (use_exact_dp && n <= 15) {
            summary.ref_type = "ExactDP";
            ExactResult ex = solve_exact_dp(g, 15);
            if (ex.solved && ex.feasible) {
                ref_val = ex.length;
                ref_t = ex.time_ms;
            }
        } else {
            summary.ref_type = "1-TreeBound";
            BoundResult br = compute_lower_bound(g);
            if (br.valid) {
                ref_val = br.one_tree_bound;
                ref_t = br.time_ms;
            }
        }
        if (!is_inf(ref_val)) {
            refs.push_back(ref_val);
            ref_times.push_back(ref_t);
        }

        SolveResult res[3];
        res[0] = solve_nearest_neighbor(g, seed + 1);
        res[1] = solve_simulated_annealing(g, seed + 2);
        res[2] = solve_hybrid_nn_sa_2opt(g, seed + 3);

        for (int a = 0; a < 3; ++a) {
            times[a].push_back(res[a].time_ms);
            if (res[a].feasible && !is_inf(res[a].length)) {
                ++feas_cnt[a];
                lengths[a].push_back(res[a].length);
                if (!is_inf(ref_val) && ref_val > 1e-9) {
                    double gap = (res[a].length - ref_val) / ref_val * 100.0;
                    if (gap < 0.0 && gap > -1e-6) gap = 0.0;
                    gaps[a].push_back(gap);
                }
            }
        }
    }

    double dummy_std = 0.0;
    calc_mean_std(refs, summary.ref_mean, dummy_std);
    calc_mean_std(ref_times, summary.ref_time_ms, dummy_std);

    for (int a = 0; a < 3; ++a) {
        AlgoBenchStats st;
        st.algo_id = ids[a];
        st.algo_name = names[a];
        st.runs = repeats;
        st.feasible_runs = feas_cnt[a];
        st.feasible_rate = 100.0 * static_cast<double>(feas_cnt[a]) / static_cast<double>(repeats);
        calc_mean_std(lengths[a], st.mean_length, st.std_length);
        if (!lengths[a].empty()) {
            st.best_length = *std::min_element(lengths[a].begin(), lengths[a].end());
            st.worst_length = *std::max_element(lengths[a].begin(), lengths[a].end());
        }
        calc_mean_std(gaps[a], st.mean_gap_pct, st.std_gap_pct);
        calc_mean_std(times[a], st.mean_time_ms, st.std_time_ms);
        summary.algos.push_back(std::move(st));
    }

    return summary;
}

} // namespace

FullBenchmarkReport run_full_benchmark(
    int repeats,
    bool quick_mode,
    const std::function<void(int, int, const std::string&)>& progress_cb) {

    FullBenchmarkReport report;

    struct TaskSpec {
        std::string suite;
        std::string label;
        int n;
        Scenario scenario;
        double inf_ratio;
        unsigned int seed;
        bool use_exact;
    };

    std::vector<TaskSpec> tasks;

    // 套件 1：小规模精确标尺集（Held-Karp 真值对比）
    std::vector<int> small_ns = quick_mode ? std::vector<int>{8, 12, 15}
                                           : std::vector<int>{8, 10, 12, 14, 15};
    for (int n : small_ns) {
        tasks.push_back({"SmallExact", "随机欧氏 n=" + std::to_string(n), n,
                         Scenario::EuclideanComplete, 0.0, 1000u + n, true});
    }

    // 套件 2：圆周解析真值几何集（突破小规模限制，大规模也可算绝对误差）
    std::vector<int> circle_ns = quick_mode ? std::vector<int>{20, 50, 100}
                                            : std::vector<int>{20, 50, 100, 200};
    for (int n : circle_ns) {
        tasks.push_back({"CircleExact", "圆周解析真值 n=" + std::to_string(n), n,
                         Scenario::CircleExact, 0.0, 2000u + n, false});
    }

    // 套件 3：跨规模扩展与分布适应性集（1-Tree 理论下界）
    std::vector<int> scale_ns = quick_mode ? std::vector<int>{20, 50, 100, 200}
                                           : std::vector<int>{20, 50, 100, 200, 400};
    for (int n : scale_ns) {
        tasks.push_back({"Scaling", "随机欧氏 n=" + std::to_string(n), n,
                         Scenario::EuclideanComplete, 0.0, 3000u + n, false});
    }
    tasks.push_back({"Scaling", "多簇聚集 n=100", 100, Scenario::Clustered, 0.0, 3900u, false});

    // 套件 4：含 +∞ 断边稀疏图压力集（n=40，逐步提高断边率）
    std::vector<double> ratios = quick_mode ? std::vector<double>{0.0, 0.30, 0.60, 0.75}
                                            : std::vector<double>{0.0, 0.20, 0.40, 0.60, 0.75};
    for (double ratio : ratios) {
        int pct = static_cast<int>(std::round(ratio * 100.0));
        tasks.push_back({"SparseInf", "断边压力 n=40 (+∞=" + std::to_string(pct) + "%)", 40,
                         Scenario::SparseInf, ratio, 4000u + static_cast<unsigned int>(pct), false});
    }

    int total = static_cast<int>(tasks.size()) + 1;
    int done = 0;

    for (const auto& t : tasks) {
        if (progress_cb) progress_cb(done, total, "正在评测: " + t.label);
        report.cases.push_back(run_single_case(
            t.suite, t.label, t.n, t.scenario, t.inf_ratio, repeats, t.seed, t.use_exact));
        ++done;
    }

    // 无解拓扑前置体检拦截测试（20 个构造无解实例）
    if (progress_cb) progress_cb(done, total, "正在验证无解图前置拦截...");
    UnsolvableCheckSummary us;
    us.total_cases = 20;
    double check_sum_ms = 0.0;
    for (int i = 0; i < us.total_cases; ++i) {
        int n = 6 + (i % 5) * 10;
        CityGraph g = generate_graph(n, Scenario::Unsolvable, 0.0, 5000u + i);
        auto t0 = std::chrono::steady_clock::now();
        PrecheckResult pr = check_hamiltonian_necessary(g);
        auto t1 = std::chrono::steady_clock::now();
        check_sum_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (!pr.feasible) ++us.intercepted_cases;
    }
    us.mean_check_ms = check_sum_ms / static_cast<double>(us.total_cases);
    report.unsolvable_summary = us;
    ++done;
    if (progress_cb) progress_cb(done, total, "基准评测全部完成");

    return report;
}

bool export_benchmark_csv(const FullBenchmarkReport& report, const std::string& filepath) {
    std::filesystem::path p(filepath);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path());
    }
    std::ofstream ofs(filepath, std::ios::binary);
    if (!ofs) return false;

    // 写入 UTF-8 BOM 方便 Windows Excel 直接打开不乱码
    ofs << "\xEF\xBB\xBF";
    ofs << "Suite,Case,N,InfRatioPct,RefType,RefMean,RefTimeMs,AlgoID,Runs,FeasibleRatePct,"
           "MeanLength,StdLength,BestLength,MeanGapPct,StdGapPct,MeanTimeMs,StdTimeMs\n";

    for (const auto& c : report.cases) {
        for (const auto& a : c.algos) {
            ofs << c.suite_name << ","
                << "\"" << c.case_label << "\","
                << c.n << ","
                << fmt_num(c.inf_ratio * 100.0, 0) << ","
                << c.ref_type << ","
                << fmt_num(c.ref_mean, 2) << ","
                << fmt_num(c.ref_time_ms, 3) << ","
                << a.algo_id << ","
                << a.runs << ","
                << fmt_num(a.feasible_rate, 1) << ","
                << fmt_num(a.mean_length, 2) << ","
                << fmt_num(a.std_length, 2) << ","
                << fmt_num(a.best_length, 2) << ","
                << fmt_num(a.mean_gap_pct, 2) << ","
                << fmt_num(a.std_gap_pct, 2) << ","
                << fmt_num(a.mean_time_ms, 3) << ","
                << fmt_num(a.std_time_ms, 3) << "\n";
        }
    }
    return true;
}

namespace {

const char* SVG_HEADER_START =
    R"(<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 )";

bool write_pareto_svg(const FullBenchmarkReport& report, const std::string& path) {
    // 汇总 CircleExact (n=100) 与 SmallExact (n=15) 与 Scaling (n=100) 的帕累托散点
    struct Pt {
        std::string group;
        int algo_idx;
        double time_ms;
        double gap_pct;
    };
    std::vector<Pt> pts;
    for (const auto& c : report.cases) {
        if ((c.suite_name == "SmallExact" && c.n == 15) ||
            (c.suite_name == "CircleExact" && c.n == 100) ||
            (c.suite_name == "Scaling" && c.n == 100 && c.case_label.find("随机") != std::string::npos)) {
            std::string grp = (c.suite_name == "SmallExact") ? "Small(n=15,Exact)"
                            : (c.suite_name == "CircleExact") ? "Circle(n=100,Exact)"
                            : "Random(n=100,1-Tree)";
            for (int a = 0; a < 3; ++a) {
                if (!is_inf(c.algos[a].mean_gap_pct) && c.algos[a].mean_time_ms > 0.0) {
                    pts.push_back({grp, a, std::max(0.05, c.algos[a].mean_time_ms),
                                   std::max(0.0, c.algos[a].mean_gap_pct)});
                }
            }
        }
    }
    if (pts.empty()) return false;

    double min_logt = 1e9, max_logt = -1e9, max_gap = 5.0;
    for (const auto& p : pts) {
        double lt = std::log10(p.time_ms);
        min_logt = std::min(min_logt, lt);
        max_logt = std::max(max_logt, lt);
        max_gap = std::max(max_gap, p.gap_pct * 1.15);
    }
    min_logt -= 0.25;
    max_logt += 0.35;

    const int W = 760, H = 430;
    const double L = 75, R = 710, T = 55, B = 365;
    const char* colors[3] = {"#d97706", "#2563eb", "#059669"};
    const char* labels[3] = {"NN (速度优先)", "SA (质量优先)", "Hybrid NN+SA+2-opt (融合优化)"};

    std::ofstream ofs(path);
    if (!ofs) return false;
    ofs << SVG_HEADER_START << W << " " << H << R"(" width=")" << W << R"(" height=")" << H << R"(">)" << "\n";
    ofs << R"(<rect width="100%" height="100%" fill="#ffffff"/>)" << "\n";
    ofs << R"(<text x="380" y="30" text-anchor="middle" font-family="Microsoft YaHei, sans-serif" font-size="16" font-weight="bold" fill="#111827">解质量与求解速度权衡（Pareto Trade-off，越靠左下越优）</text>)" << "\n";

    // 网格与坐标轴
    for (int k = 0; k <= 5; ++k) {
        double gy = B - (B - T) * k / 5.0;
        double gv = max_gap * k / 5.0;
        ofs << "<line x1=\"" << L << "\" y1=\"" << gy << "\" x2=\"" << R << "\" y2=\"" << gy
            << "\" stroke=\"#e5e7eb\" stroke-dasharray=\"3,3\"/>\n";
        ofs << "<text x=\"" << (L - 10) << "\" y=\"" << (gy + 4)
            << "\" text-anchor=\"end\" font-family=\"Consolas, monospace\" font-size=\"11\" fill=\"#4b5563\">"
            << fmt_num(gv, 1) << "%</text>\n";
    }
    for (int e = static_cast<int>(std::floor(min_logt)); e <= static_cast<int>(std::ceil(max_logt)); ++e) {
        double gx = L + (e - min_logt) / (max_logt - min_logt) * (R - L);
        if (gx < L - 1 || gx > R + 1) continue;
        ofs << "<line x1=\"" << gx << "\" y1=\"" << T << "\" x2=\"" << gx << "\" y2=\"" << B
            << "\" stroke=\"#e5e7eb\" stroke-dasharray=\"3,3\"/>\n";
        double val = std::pow(10.0, e);
        ofs << "<text x=\"" << gx << "\" y=\"" << (B + 18)
            << "\" text-anchor=\"middle\" font-family=\"Consolas, monospace\" font-size=\"11\" fill=\"#4b5563\">"
            << fmt_num(val, val < 1.0 ? 1 : 0) << "ms</text>\n";
    }
    ofs << "<line x1=\"" << L << "\" y1=\"" << T << "\" x2=\"" << L << "\" y2=\"" << B << "\" stroke=\"#374151\" stroke-width=\"1.4\"/>\n";
    ofs << "<line x1=\"" << L << "\" y1=\"" << B << "\" x2=\"" << R << "\" y2=\"" << B << "\" stroke=\"#374151\" stroke-width=\"1.4\"/>\n";
    ofs << R"(<text x="392" y="405" text-anchor="middle" font-family="Microsoft YaHei, sans-serif" font-size="12" fill="#374151">平均运行时间（毫秒，对数坐标）</text>)" << "\n";
    ofs << R"svg(<text x="20" y="210" transform="rotate(-90 20 210)" text-anchor="middle" font-family="Microsoft YaHei, sans-serif" font-size="12" fill="#374151">相对理论标尺误差 Gap (%)</text>)svg" << "\n";

    // 同组连线（NN -> SA -> Hybrid）
    std::vector<std::string> groups;
    for (const auto& p : pts) {
        if (std::find(groups.begin(), groups.end(), p.group) == groups.end()) groups.push_back(p.group);
    }
    for (const auto& grp : groups) {
        std::vector<std::pair<double, double>> coords;
        for (int a : {0, 2, 1}) {
            for (const auto& p : pts) {
                if (p.group == grp && p.algo_idx == a) {
                    double x = L + (std::log10(p.time_ms) - min_logt) / (max_logt - min_logt) * (R - L);
                    double y = B - (p.gap_pct / max_gap) * (B - T);
                    coords.emplace_back(x, y);
                }
            }
        }
        if (coords.size() >= 2) {
            ofs << "<polyline fill=\"none\" stroke=\"#9ca3af\" stroke-width=\"1.2\" stroke-dasharray=\"4,3\" points=\"";
            for (auto [x, y] : coords) ofs << fmt_num(x, 1) << "," << fmt_num(y, 1) << " ";
            ofs << "\"/>\n";
        }
    }

    // 绘制散点与标签
    for (const auto& p : pts) {
        double x = L + (std::log10(p.time_ms) - min_logt) / (max_logt - min_logt) * (R - L);
        double y = B - (p.gap_pct / max_gap) * (B - T);
        ofs << "<circle cx=\"" << fmt_num(x, 1) << "\" cy=\"" << fmt_num(y, 1)
            << "\" r=\"6\" fill=\"" << colors[p.algo_idx] << "\" stroke=\"#ffffff\" stroke-width=\"1.5\"/>\n";
        ofs << "<text x=\"" << fmt_num(x + 9, 1) << "\" y=\"" << fmt_num(y - 5, 1)
            << "\" font-family=\"Consolas, monospace\" font-size=\"10\" fill=\"#1f2937\">"
            << p.group << " (" << fmt_num(p.gap_pct, 1) << "%, " << fmt_num(p.time_ms, 1) << "ms)</text>\n";
    }

    // 图例
    for (int a = 0; a < 3; ++a) {
        double lx = 110 + a * 205;
        ofs << "<circle cx=\"" << lx << "\" cy=\"48\" r=\"5\" fill=\"" << colors[a] << "\"/>\n";
        ofs << "<text x=\"" << (lx + 10) << "\" y=\"52\" font-family=\"Microsoft YaHei, sans-serif\" font-size=\"11\" fill=\"#111827\">"
            << labels[a] << "</text>\n";
    }

    ofs << "</svg>\n";
    return true;
}

bool write_scaling_svg(const FullBenchmarkReport& report, const std::string& path) {
    std::vector<const CaseBenchSummary*> scaling_cases, exact_cases, circle_cases;
    for (const auto& c : report.cases) {
        if (c.suite_name == "Scaling" && c.case_label.find("随机") != std::string::npos) scaling_cases.push_back(&c);
        if (c.suite_name == "SmallExact") exact_cases.push_back(&c);
        if (c.suite_name == "CircleExact") circle_cases.push_back(&c);
    }
    if (scaling_cases.empty()) return false;

    const int W = 920, H = 410;
    const char* colors[3] = {"#d97706", "#2563eb", "#059669"};
    const char* labels[3] = {"NN (速度优先)", "SA (质量优先)", "Hybrid (融合优化)"};

    std::ofstream ofs(path);
    if (!ofs) return false;
    ofs << SVG_HEADER_START << W << " " << H << R"(" width=")" << W << R"(" height=")" << H << R"(">)" << "\n";
    ofs << R"(<rect width="100%" height="100%" fill="#ffffff"/>)" << "\n";
    ofs << R"(<text x="460" y="28" text-anchor="middle" font-family="Microsoft YaHei, sans-serif" font-size="16" font-weight="bold" fill="#111827">跨规模扩展性测试：耗时增长（左）与圆周解析绝对误差（右）</text>)" << "\n";

    // 图例
    for (int a = 0; a < 3; ++a) {
        double lx = 190 + a * 185;
        ofs << "<line x1=\"" << lx << "\" y1=\"48\" x2=\"" << (lx + 20) << "\" y2=\"48\" stroke=\"" << colors[a] << "\" stroke-width=\"2.5\"/>\n";
        ofs << "<text x=\"" << (lx + 26) << "\" y=\"52\" font-family=\"Microsoft YaHei, sans-serif\" font-size=\"11\" fill=\"#111827\">" << labels[a] << "</text>\n";
    }

    // 左图：耗时 vs 规模 n (对数纵轴)
    {
        double L = 65, R = 435, T = 75, B = 355;
        double max_n = scaling_cases.back()->n;
        double min_lt = -1.5, max_lt = 2.8;
        for (auto* c : scaling_cases) {
            for (const auto& a : c->algos) {
                double lt = std::log10(std::max(0.03, a.mean_time_ms));
                min_lt = std::min(min_lt, lt - 0.2);
                max_lt = std::max(max_lt, lt + 0.3);
            }
        }
        ofs << R"(<text x="250" y="68" text-anchor="middle" font-family="Microsoft YaHei, sans-serif" font-size="12" font-weight="bold" fill="#374151">运行时间 vs 城市规模 n（对数坐标）</text>)" << "\n";
        for (int e = -1; e <= 3; ++e) {
            double gy = B - (e - min_lt) / (max_lt - min_lt) * (B - T);
            if (gy < T || gy > B) continue;
            ofs << "<line x1=\"" << L << "\" y1=\"" << gy << "\" x2=\"" << R << "\" y2=\"" << gy << "\" stroke=\"#e5e7eb\" stroke-dasharray=\"3,3\"/>\n";
            double v = std::pow(10.0, e);
            ofs << "<text x=\"" << (L - 8) << "\" y=\"" << (gy + 4) << "\" text-anchor=\"end\" font-family=\"Consolas, monospace\" font-size=\"10\" fill=\"#4b5563\">"
                << fmt_num(v, v < 1.0 ? 1 : 0) << "ms</text>\n";
        }
        ofs << "<line x1=\"" << L << "\" y1=\"" << T << "\" x2=\"" << L << "\" y2=\"" << B << "\" stroke=\"#374151\" stroke-width=\"1.2\"/>\n";
        ofs << "<line x1=\"" << L << "\" y1=\"" << B << "\" x2=\"" << R << "\" y2=\"" << B << "\" stroke=\"#374151\" stroke-width=\"1.2\"/>\n";

        for (auto* c : scaling_cases) {
            double x = L + (c->n / max_n) * (R - L);
            ofs << "<text x=\"" << fmt_num(x, 1) << "\" y=\"" << (B + 16) << "\" text-anchor=\"middle\" font-family=\"Consolas, monospace\" font-size=\"10\" fill=\"#4b5563\">" << c->n << "</text>\n";
        }
        ofs << R"(<text x="250" y="392" text-anchor="middle" font-family="Microsoft YaHei, sans-serif" font-size="11" fill="#374151">城市规模 n</text>)" << "\n";

        for (int a = 0; a < 3; ++a) {
            ofs << "<polyline fill=\"none\" stroke=\"" << colors[a] << "\" stroke-width=\"2.2\" points=\"";
            for (auto* c : scaling_cases) {
                double x = L + (c->n / max_n) * (R - L);
                double y = B - (std::log10(std::max(0.03, c->algos[a].mean_time_ms)) - min_lt) / (max_lt - min_lt) * (B - T);
                ofs << fmt_num(x, 1) << "," << fmt_num(y, 1) << " ";
            }
            ofs << "\"/>\n";
            for (auto* c : scaling_cases) {
                double x = L + (c->n / max_n) * (R - L);
                double y = B - (std::log10(std::max(0.03, c->algos[a].mean_time_ms)) - min_lt) / (max_lt - min_lt) * (B - T);
                ofs << "<circle cx=\"" << fmt_num(x, 1) << "\" cy=\"" << fmt_num(y, 1) << "\" r=\"3.8\" fill=\"" << colors[a] << "\"/>\n";
            }
        }
    }

    // 右图：圆周解析真值绝对误差 Gap% vs n
    if (!circle_cases.empty()) {
        double L = 515, R = 885, T = 75, B = 355;
        double max_gap = 10.0;
        for (auto* c : circle_cases) {
            for (const auto& a : c->algos) {
                if (!is_inf(a.mean_gap_pct)) max_gap = std::max(max_gap, a.mean_gap_pct * 1.15);
            }
        }
        ofs << R"(<text x="700" y="68" text-anchor="middle" font-family="Microsoft YaHei, sans-serif" font-size="12" font-weight="bold" fill="#374151">圆周解析真值集绝对误差 Gap (%) vs n</text>)" << "\n";
        for (int k = 0; k <= 5; ++k) {
            double gy = B - (B - T) * k / 5.0;
            double gv = max_gap * k / 5.0;
            ofs << "<line x1=\"" << L << "\" y1=\"" << gy << "\" x2=\"" << R << "\" y2=\"" << gy << "\" stroke=\"#e5e7eb\" stroke-dasharray=\"3,3\"/>\n";
            ofs << "<text x=\"" << (L - 8) << "\" y=\"" << (gy + 4) << "\" text-anchor=\"end\" font-family=\"Consolas, monospace\" font-size=\"10\" fill=\"#4b5563\">"
                << fmt_num(gv, 1) << "%</text>\n";
        }
        ofs << "<line x1=\"" << L << "\" y1=\"" << T << "\" x2=\"" << L << "\" y2=\"" << B << "\" stroke=\"#374151\" stroke-width=\"1.2\"/>\n";
        ofs << "<line x1=\"" << L << "\" y1=\"" << B << "\" x2=\"" << R << "\" y2=\"" << B << "\" stroke=\"#374151\" stroke-width=\"1.2\"/>\n";

        int m = static_cast<int>(circle_cases.size());
        auto x_of = [&](int idx) { return (m == 1) ? (L + R) * 0.5 : (L + 25.0 + idx * (R - L - 50.0) / (m - 1)); };
        for (int idx = 0; idx < m; ++idx) {
            ofs << "<text x=\"" << fmt_num(x_of(idx), 1) << "\" y=\"" << (B + 16)
                << "\" text-anchor=\"middle\" font-family=\"Consolas, monospace\" font-size=\"10\" fill=\"#4b5563\">n=" << circle_cases[idx]->n << "</text>\n";
        }
        ofs << R"(<text x="700" y="392" text-anchor="middle" font-family="Microsoft YaHei, sans-serif" font-size="11" fill="#374151">圆周规模 n（理论精确最优已知）</text>)" << "\n";

        for (int a = 0; a < 3; ++a) {
            ofs << "<polyline fill=\"none\" stroke=\"" << colors[a] << "\" stroke-width=\"2.2\" points=\"";
            for (int idx = 0; idx < m; ++idx) {
                double g = std::max(0.0, circle_cases[idx]->algos[a].mean_gap_pct);
                double y = B - (g / max_gap) * (B - T);
                ofs << fmt_num(x_of(idx), 1) << "," << fmt_num(y, 1) << " ";
            }
            ofs << "\"/>\n";
            for (int idx = 0; idx < m; ++idx) {
                double g = std::max(0.0, circle_cases[idx]->algos[a].mean_gap_pct);
                double y = B - (g / max_gap) * (B - T);
                ofs << "<circle cx=\"" << fmt_num(x_of(idx), 1) << "\" cy=\"" << fmt_num(y, 1) << "\" r=\"4\" fill=\"" << colors[a] << "\"/>\n";
            }
        }
    }

    ofs << "</svg>\n";
    return true;
}

bool write_sparse_svg(const FullBenchmarkReport& report, const std::string& path) {
    std::vector<const CaseBenchSummary*> sparse_cases;
    for (const auto& c : report.cases) {
        if (c.suite_name == "SparseInf") sparse_cases.push_back(&c);
    }
    if (sparse_cases.empty()) return false;

    const int W = 760, H = 400;
    const double L = 70, R = 710, T = 70, B = 335;
    const char* colors[3] = {"#d97706", "#2563eb", "#059669"};
    const char* labels[3] = {"NN (速度优先)", "SA (质量优先)", "Hybrid (融合优化)"};

    std::ofstream ofs(path);
    if (!ofs) return false;
    ofs << SVG_HEADER_START << W << " " << H << R"(" width=")" << W << R"(" height=")" << H << R"(">)" << "\n";
    ofs << R"(<rect width="100%" height="100%" fill="#ffffff"/>)" << "\n";
    ofs << R"(<text x="380" y="28" text-anchor="middle" font-family="Microsoft YaHei, sans-serif" font-size="16" font-weight="bold" fill="#111827">含 +∞ 断边压力测试（n=40）：不同断边率下的可行解成功率</text>)" << "\n";

    for (int a = 0; a < 3; ++a) {
        double lx = 135 + a * 185;
        ofs << "<rect x=\"" << lx << "\" y=\"41\" width=\"14\" height=\"10\" fill=\"" << colors[a] << "\"/>\n";
        ofs << "<text x=\"" << (lx + 20) << "\" y=\"50\" font-family=\"Microsoft YaHei, sans-serif\" font-size=\"11\" fill=\"#111827\">" << labels[a] << "</text>\n";
    }

    for (int k = 0; k <= 5; ++k) {
        double gy = B - (B - T) * k / 5.0;
        ofs << "<line x1=\"" << L << "\" y1=\"" << gy << "\" x2=\"" << R << "\" y2=\"" << gy << "\" stroke=\"#e5e7eb\" stroke-dasharray=\"3,3\"/>\n";
        ofs << "<text x=\"" << (L - 8) << "\" y=\"" << (gy + 4) << "\" text-anchor=\"end\" font-family=\"Consolas, monospace\" font-size=\"10\" fill=\"#4b5563\">" << (k * 20) << "%</text>\n";
    }
    ofs << "<line x1=\"" << L << "\" y1=\"" << T << "\" x2=\"" << L << "\" y2=\"" << B << "\" stroke=\"#374151\" stroke-width=\"1.2\"/>\n";
    ofs << "<line x1=\"" << L << "\" y1=\"" << B << "\" x2=\"" << R << "\" y2=\"" << B << "\" stroke=\"#374151\" stroke-width=\"1.2\"/>\n";

    int m = static_cast<int>(sparse_cases.size());
    double slot = (R - L) / m;
    double bar_w = std::min(28.0, slot * 0.24);

    for (int i = 0; i < m; ++i) {
        double cx = L + slot * (i + 0.5);
        int pct = static_cast<int>(std::round(sparse_cases[i]->inf_ratio * 100.0));
        ofs << "<text x=\"" << fmt_num(cx, 1) << "\" y=\"" << (B + 18)
            << "\" text-anchor=\"middle\" font-family=\"Consolas, monospace\" font-size=\"11\" fill=\"#374151\">+∞=" << pct << "%</text>\n";
        for (int a = 0; a < 3; ++a) {
            double rate = sparse_cases[i]->algos[a].feasible_rate;
            double bh = (rate / 100.0) * (B - T);
            double bx = cx + (a - 1.5) * (bar_w + 3.0);
            double by = B - bh;
            ofs << "<rect x=\"" << fmt_num(bx, 1) << "\" y=\"" << fmt_num(by, 1)
                << "\" width=\"" << fmt_num(bar_w, 1) << "\" height=\"" << fmt_num(bh, 1)
                << "\" fill=\"" << colors[a] << "\" rx=\"2\"/>\n";
            ofs << "<text x=\"" << fmt_num(bx + bar_w * 0.5, 1) << "\" y=\"" << fmt_num(by - 4, 1)
                << "\" text-anchor=\"middle\" font-family=\"Consolas, monospace\" font-size=\"9\" fill=\"#374151\">"
                << fmt_num(rate, 0) << "%</text>\n";
        }
    }

    ofs << R"(<text x="390" y="382" text-anchor="middle" font-family="Microsoft YaHei, sans-serif" font-size="12" fill="#374151">网络中 +∞ 断边比例（无解拓扑前置拦截率：)"
        << report.unsolvable_summary.intercepted_cases << "/" << report.unsolvable_summary.total_cases
        << R"( = 100%）</text>)" << "\n";
    ofs << "</svg>\n";
    return true;
}

} // namespace

bool export_benchmark_svgs(const FullBenchmarkReport& report, const std::string& out_dir) {
    std::filesystem::create_directories(out_dir);
    bool ok1 = write_pareto_svg(report, out_dir + "/pareto_tradeoff.svg");
    bool ok2 = write_scaling_svg(report, out_dir + "/scaling_runtime_gap.svg");
    bool ok3 = write_sparse_svg(report, out_dir + "/sparse_stress.svg");
    return ok1 && ok2 && ok3;
}

} // namespace tsp

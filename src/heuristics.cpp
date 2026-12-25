#include "heuristics.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <random>

namespace tsp {

namespace {

inline double edge_cost(const CityGraph& g, int u, int v, double penalty) {
    double d = g.dist[u][v];
    return is_inf(d) ? penalty : d;
}

double tour_penalized_cost(const CityGraph& g, const std::vector<int>& tour, double penalty) {
    double s = 0.0;
    int n = g.n;
    for (int i = 0; i < n; ++i) {
        s += edge_cost(g, tour[i], tour[(i + 1) % n], penalty);
    }
    return s;
}

// 单起点最近邻构造（支持含 +∞ 断边图：始终优先有限边）
std::vector<int> build_nn_from_start(const CityGraph& g, int start, double penalty) {
    int n = g.n;
    std::vector<int> tour;
    tour.reserve(n);
    std::vector<bool> vis(n, false);
    int cur = start;
    tour.push_back(cur);
    vis[cur] = true;

    for (int step = 1; step < n; ++step) {
        int next_v = -1;
        double best_c = INF * 2.0;
        for (int v = 0; v < n; ++v) {
            if (vis[v]) continue;
            double c = edge_cost(g, cur, v, penalty);
            if (c < best_c) {
                best_c = c;
                next_v = v;
            }
        }
        cur = next_v;
        vis[cur] = true;
        tour.push_back(cur);
    }
    return tour;
}

// 确定性 2-opt 局部消交叉优化（O(1) 增量评估，自动兼顾 +∞ 断边惩罚消除）
// 返回执行过的有效改进步数
int two_opt_polish(const CityGraph& g, std::vector<int>& tour, double& cur_cost,
                   double penalty, int max_passes,
                   std::vector<std::pair<int, double>>* trace = nullptr,
                   int* step_counter = nullptr) {
    int n = g.n;
    if (n < 4) return 0;
    int improvements = 0;
    bool improved = true;
    int pass = 0;

    while (improved && pass < max_passes) {
        improved = false;
        ++pass;
        for (int i = 0; i < n - 1; ++i) {
            int a = tour[i];
            int b = tour[i + 1];
            double ab = edge_cost(g, a, b, penalty);
            for (int j = i + 2; j < n; ++j) {
                if (i == 0 && j == n - 1) continue; // 整环翻转等价于原环
                int c = tour[j];
                int d = tour[(j + 1) % n];
                double before = ab + edge_cost(g, c, d, penalty);
                double after = edge_cost(g, a, c, penalty) + edge_cost(g, b, d, penalty);
                double delta = after - before;
                if (delta < -1e-9) {
                    std::reverse(tour.begin() + i + 1, tour.begin() + j + 1);
                    cur_cost += delta;
                    b = tour[i + 1];
                    ab = edge_cost(g, a, b, penalty);
                    improved = true;
                    ++improvements;
                    if (trace && step_counter) {
                        ++(*step_counter);
                        trace->emplace_back(*step_counter, cur_cost);
                    }
                }
            }
        }
    }
    return improvements;
}

// 计算交换 tour[i] 与 tour[j] 两个位置后的精确增量（对称图 O(1)）
double swap_delta(const CityGraph& g, const std::vector<int>& tour, int i, int j, double penalty) {
    int n = g.n;
    if (i == j) return 0.0;
    if (i > j) std::swap(i, j);

    int u = tour[i], v = tour[j];
    int pi = tour[(i - 1 + n) % n], ni = tour[(i + 1) % n];
    int pj = tour[(j - 1 + n) % n], nj = tour[(j + 1) % n];

    // 相邻情况单独处理
    if (j == i + 1) {
        double before = edge_cost(g, pi, u, penalty) + edge_cost(g, v, nj, penalty);
        double after  = edge_cost(g, pi, v, penalty) + edge_cost(g, u, nj, penalty);
        return after - before;
    }
    if (i == 0 && j == n - 1) {
        double before = edge_cost(g, pj, v, penalty) + edge_cost(g, u, ni, penalty);
        double after  = edge_cost(g, pj, u, penalty) + edge_cost(g, v, ni, penalty);
        return after - before;
    }

    double before = edge_cost(g, pi, u, penalty) + edge_cost(g, u, ni, penalty)
                  + edge_cost(g, pj, v, penalty) + edge_cost(g, v, nj, penalty);
    double after  = edge_cost(g, pi, v, penalty) + edge_cost(g, v, ni, penalty)
                  + edge_cost(g, pj, u, penalty) + edge_cost(g, u, nj, penalty);
    return after - before;
}

void finalize_result(const CityGraph& g, SolveResult& res, double penalty,
                     std::chrono::steady_clock::time_point t0) {
    auto t1 = std::chrono::steady_clock::now();
    res.time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    ValidationResult vr = validate_tour(g, res.tour);
    res.feasible = vr.valid;
    res.inf_edges = vr.inf_edges;
    res.length = vr.valid ? vr.total_length : INF;
    res.penalized_cost = tour_penalized_cost(g, res.tour, penalty);
}

} // namespace

SolveResult solve_nearest_neighbor(const CityGraph& g, unsigned int seed) {
    auto t0 = std::chrono::steady_clock::now();
    SolveResult res;
    res.algo_id = "NN";
    res.algo_name = "① 最近邻法 (速度优先)";

    if (g.n <= 2) {
        res.tour.resize(g.n);
        std::iota(res.tour.begin(), res.tour.end(), 0);
        finalize_result(g, res, 1000.0, t0);
        return res;
    }

    double penalty = compute_penalty_weight(g);
    // 兼顾速度与稀疏图可行性：小规模尝试全部起点，大规模抽样最多 12 个起点
    std::vector<int> starts(g.n);
    std::iota(starts.begin(), starts.end(), 0);
    std::mt19937 rng(seed);
    if (g.n > 12) {
        std::shuffle(starts.begin(), starts.end(), rng);
        starts.resize(12);
    }

    double best_cost = INF * 100.0;
    std::vector<int> best_tour;
    int step = 0;

    for (int s : starts) {
        std::vector<int> cand = build_nn_from_start(g, s, penalty);
        double c = tour_penalized_cost(g, cand, penalty);
        ++step;
        if (c < best_cost) {
            best_cost = c;
            best_tour = std::move(cand);
        }
        res.convergence.emplace_back(step, best_cost);
    }

    res.tour = std::move(best_tour);
    finalize_result(g, res, penalty, t0);
    return res;
}

SolveResult solve_simulated_annealing(const CityGraph& g, unsigned int seed) {
    auto t0 = std::chrono::steady_clock::now();
    SolveResult res;
    res.algo_id = "SA";
    res.algo_name = "② 模拟退火法 (质量优先)";

    if (g.n <= 3) {
        res.tour.resize(g.n);
        std::iota(res.tour.begin(), res.tour.end(), 0);
        finalize_result(g, res, 1000.0, t0);
        return res;
    }

    double penalty = compute_penalty_weight(g);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::uniform_int_distribution<int> idx_dist(0, g.n - 1);

    // 从随机排列起步（标准冷启动模拟退火）
    std::vector<int> cur(g.n);
    std::iota(cur.begin(), cur.end(), 0);
    std::shuffle(cur.begin(), cur.end(), rng);

    double cur_cost = tour_penalized_cost(g, cur, penalty);
    std::vector<int> best = cur;
    double best_cost = cur_cost;

    // 依据规模自适应设置迭代预算与初始温度（质量优先：随规模充分迭代，以时间换质量）
    int total_iters = std::clamp(g.n * 3000, 20000, 1200000);
    double t_start = std::max(50.0, cur_cost * 0.08);
    double t_end = 1e-3;
    double alpha = std::pow(t_end / t_start, 1.0 / total_iters);
    double T = t_start;

    int record_every = std::max(1, total_iters / 60);
    res.convergence.emplace_back(0, best_cost);

    for (int iter = 1; iter <= total_iters; ++iter) {
        int i = idx_dist(rng);
        int j = idx_dist(rng);
        if (i == j) {
            T *= alpha;
            continue;
        }
        if (i > j) std::swap(i, j);

        // 70% 随机交换两点 + 30% 随机片段反转（纯经典退火搜索）
        bool use_swap = (u01(rng) < 0.70) || (j - i == 1) || (i == 0 && j == g.n - 1);
        double delta = 0.0;
        if (use_swap) {
            delta = swap_delta(g, cur, i, j, penalty);
            if (delta < 0.0 || u01(rng) < std::exp(-delta / T)) {
                std::swap(cur[i], cur[j]);
                cur_cost += delta;
                if (cur_cost < best_cost) {
                    best_cost = cur_cost;
                    best = cur;
                }
            }
        } else {
            int a = cur[i], b = cur[i + 1];
            int c = cur[j], d = cur[(j + 1) % g.n];
            delta = (edge_cost(g, a, c, penalty) + edge_cost(g, b, d, penalty))
                  - (edge_cost(g, a, b, penalty) + edge_cost(g, c, d, penalty));
            if (delta < 0.0 || u01(rng) < std::exp(-delta / T)) {
                std::reverse(cur.begin() + i + 1, cur.begin() + j + 1);
                cur_cost += delta;
                if (cur_cost < best_cost) {
                    best_cost = cur_cost;
                    best = cur;
                }
            }
        }

        T *= alpha;
        if (iter % record_every == 0 || iter == total_iters) {
            res.convergence.emplace_back(iter, best_cost);
        }
    }

    res.tour = std::move(best);
    finalize_result(g, res, penalty, t0);
    return res;
}

SolveResult solve_hybrid_nn_sa_2opt(const CityGraph& g, unsigned int seed) {
    auto t0 = std::chrono::steady_clock::now();
    SolveResult res;
    res.algo_id = "HYBRID";
    res.algo_name = "③ 融合优化 (NN+SA+2-opt)";

    if (g.n <= 3) {
        res.tour.resize(g.n);
        std::iota(res.tour.begin(), res.tour.end(), 0);
        finalize_result(g, res, 1000.0, t0);
        return res;
    }

    double penalty = compute_penalty_weight(g);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::uniform_int_distribution<int> idx_dist(0, g.n - 1);

    // 阶段 1（借①之快）：多起点最近邻热启动，直接跨越随机乱序阶段
    int warm_starts = std::min(g.n, 8);
    std::vector<int> starts(g.n);
    std::iota(starts.begin(), starts.end(), 0);
    if (g.n > warm_starts) {
        std::shuffle(starts.begin(), starts.end(), rng);
        starts.resize(warm_starts);
    }

    std::vector<int> cur;
    double cur_cost = INF * 100.0;
    for (int s : starts) {
        std::vector<int> cand = build_nn_from_start(g, s, penalty);
        double c = tour_penalized_cost(g, cand, penalty);
        if (c < cur_cost) {
            cur_cost = c;
            cur = std::move(cand);
        }
    }
    res.convergence.emplace_back(0, cur_cost);

    // 阶段 2（初轮 2-opt 消交叉）：瞬间消除最近邻遗留的主要交叉边
    two_opt_polish(g, cur, cur_cost, penalty, 25);
    std::vector<int> best = cur;
    double best_cost = cur_cost;
    res.convergence.emplace_back(1, best_cost);

    // 阶段 3（借②之准 + 2-opt 邻域退火破局）：
    // 中低温退火 + 2-opt 翻转主导，在更少迭代预算下跳出局部最优
    int total_iters = std::clamp(g.n * 900, 9000, 160000);
    // 若当前仍残留 +∞ 断边，提高初始温度以便更快修复断边
    bool has_inf = (cur_cost >= penalty * 0.5);
    double t_start = has_inf ? std::max(penalty * 0.08, 100.0) : std::max(15.0, cur_cost * 0.035);
    double t_end = 1e-3;
    double alpha = std::pow(t_end / t_start, 1.0 / total_iters);
    double T = t_start;

    int record_every = std::max(1, total_iters / 58);

    for (int iter = 1; iter <= total_iters; ++iter) {
        int i = idx_dist(rng);
        int j = idx_dist(rng);
        if (i == j) {
            T *= alpha;
            continue;
        }
        if (i > j) std::swap(i, j);

        bool do_2opt = (u01(rng) < 0.85) && (j - i >= 2) && !(i == 0 && j == g.n - 1);
        if (do_2opt) {
            int a = cur[i], b = cur[i + 1];
            int c = cur[j], d = cur[(j + 1) % g.n];
            double delta = (edge_cost(g, a, c, penalty) + edge_cost(g, b, d, penalty))
                         - (edge_cost(g, a, b, penalty) + edge_cost(g, c, d, penalty));
            if (delta < 0.0 || u01(rng) < std::exp(-delta / T)) {
                std::reverse(cur.begin() + i + 1, cur.begin() + j + 1);
                cur_cost += delta;
                if (cur_cost < best_cost) {
                    best_cost = cur_cost;
                    best = cur;
                }
            }
        } else {
            double delta = swap_delta(g, cur, i, j, penalty);
            if (delta < 0.0 || u01(rng) < std::exp(-delta / T)) {
                std::swap(cur[i], cur[j]);
                cur_cost += delta;
                if (cur_cost < best_cost) {
                    best_cost = cur_cost;
                    best = cur;
                }
            }
        }

        T *= alpha;
        if (iter % record_every == 0 || iter == total_iters) {
            res.convergence.emplace_back(iter, best_cost);
        }
    }

    // 阶段 4（终局 2-opt 精修）：彻底清理退火末期可能残留的微小交叉
    two_opt_polish(g, best, best_cost, penalty, 50);
    res.convergence.emplace_back(total_iters + 1, best_cost);

    res.tour = std::move(best);
    finalize_result(g, res, penalty, t0);
    return res;
}

} // namespace tsp

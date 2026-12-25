#include "exact_and_bound.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>

namespace tsp {

ExactResult solve_exact_dp(const CityGraph& g, int max_n) {
    ExactResult res;
    if (g.n > max_n || g.n <= 0) {
        res.solved = false;
        return res;
    }

    auto t0 = std::chrono::steady_clock::now();
    res.solved = true;

    if (g.n == 1) {
        res.feasible = true;
        res.length = 0.0;
        res.tour = {0};
        res.time_ms = 0.0;
        return res;
    }

    int n = g.n;
    int m = n - 1; // 固定起点为 0，其余节点编号 1..n-1 映射到 bit 0..m-1
    int total_masks = 1 << m;

    // dp[mask * m + u] 表示从 0 出发，已访问集合 mask（不含 0），当前停在节点 u+1 的最短距离
    std::vector<double> dp(static_cast<size_t>(total_masks) * m, INF);
    std::vector<int16_t> parent(static_cast<size_t>(total_masks) * m, -1);

    for (int u = 0; u < m; ++u) {
        double d = g.dist[0][u + 1];
        if (!is_inf(d)) {
            dp[(1 << u) * m + u] = d;
        }
    }

    for (int mask = 1; mask < total_masks; ++mask) {
        for (int u = 0; u < m; ++u) {
            if (!(mask & (1 << u))) continue;
            double cur = dp[static_cast<size_t>(mask) * m + u];
            if (is_inf(cur)) continue;

            int rem = ((total_masks - 1) ^ mask);
            for (int v = 0; v < m; ++v) {
                if (!(rem & (1 << v))) continue;
                double w = g.dist[u + 1][v + 1];
                if (is_inf(w)) continue;
                int nmask = mask | (1 << v);
                size_t idx = static_cast<size_t>(nmask) * m + v;
                double cand = cur + w;
                if (cand < dp[idx]) {
                    dp[idx] = cand;
                    parent[idx] = static_cast<int16_t>(u);
                }
            }
        }
    }

    int full = total_masks - 1;
    double best = INF;
    int last_u = -1;
    for (int u = 0; u < m; ++u) {
        double cur = dp[static_cast<size_t>(full) * m + u];
        double back = g.dist[u + 1][0];
        if (!is_inf(cur) && !is_inf(back) && cur + back < best) {
            best = cur + back;
            last_u = u;
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    res.time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (last_u == -1) {
        res.feasible = false;
        res.length = INF;
        return res;
    }

    res.feasible = true;
    res.length = best;
    std::vector<int> rev_path;
    rev_path.reserve(n);
    int cur_mask = full;
    int cur_u = last_u;
    while (cur_u != -1) {
        rev_path.push_back(cur_u + 1);
        int prev_u = parent[static_cast<size_t>(cur_mask) * m + cur_u];
        cur_mask ^= (1 << cur_u);
        cur_u = prev_u;
    }
    rev_path.push_back(0);
    std::reverse(rev_path.begin(), rev_path.end());
    res.tour = std::move(rev_path);
    return res;
}

namespace {

// 在排除顶点 excluded 的子图上用 Prim 算法求最小生成树总权值
double prim_mst_excluding(const CityGraph& g, int excluded) {
    int n = g.n;
    int target = (excluded >= 0) ? (n - 1) : n;
    if (target <= 1) return 0.0;

    int start = (excluded == 0) ? 1 : 0;
    std::vector<double> key(n, INF);
    std::vector<bool> in_mst(n, false);
    if (excluded >= 0) in_mst[excluded] = true;

    key[start] = 0.0;
    double total = 0.0;
    int picked = 0;

    for (int iter = 0; iter < target; ++iter) {
        int u = -1;
        double best = INF;
        for (int i = 0; i < n; ++i) {
            if (!in_mst[i] && key[i] < best) {
                best = key[i];
                u = i;
            }
        }
        if (u == -1) return INF; // 子图不连通
        in_mst[u] = true;
        total += best;
        ++picked;
        for (int v = 0; v < n; ++v) {
            if (!in_mst[v] && g.dist[u][v] < key[v]) {
                key[v] = g.dist[u][v];
            }
        }
    }
    return (picked == target) ? total : INF;
}

} // namespace

BoundResult compute_lower_bound(const CityGraph& g) {
    BoundResult res;
    auto t0 = std::chrono::steady_clock::now();

    if (g.n < 3) {
        res.valid = false;
        return res;
    }

    double mst = prim_mst_excluding(g, -1);
    if (is_inf(mst)) {
        res.valid = false;
        return res;
    }
    res.mst_length = mst;

    // 1-Tree 下界：任选顶点 r，求 V\{r} 的 MST 加上与 r 相连的最短两条有限边，
    // 对多个 r 取最大值，依然严格 <= 任意哈密顿回路总长
    double best_1tree = mst;
    int sample_roots = (g.n <= 60) ? g.n : 16;
    for (int k = 0; k < sample_roots; ++k) {
        int r = (sample_roots == g.n) ? k : (k * g.n / sample_roots);
        double sub_mst = prim_mst_excluding(g, r);
        if (is_inf(sub_mst)) continue;

        double e1 = INF, e2 = INF;
        for (int v = 0; v < g.n; ++v) {
            if (v == r) continue;
            double d = g.dist[r][v];
            if (d < e1) {
                e2 = e1;
                e1 = d;
            } else if (d < e2) {
                e2 = d;
            }
        }
        if (!is_inf(e1) && !is_inf(e2)) {
            best_1tree = std::max(best_1tree, sub_mst + e1 + e2);
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    res.valid = true;
    res.one_tree_bound = best_1tree;
    res.time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
}

} // namespace tsp

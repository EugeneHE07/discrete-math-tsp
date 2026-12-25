#pragma once

#include "graph_model.hpp"

#include <string>
#include <vector>

namespace tsp {

struct ExactResult {
    bool solved = false;    // 是否在规模允许范围内完成了求解
    bool feasible = false;  // 是否存在合法哈密顿回路
    double length = INF;
    double time_ms = 0.0;
    std::vector<int> tour;
};

struct BoundResult {
    bool valid = false;
    double mst_length = INF;
    double one_tree_bound = INF; // 更紧凑的 1-Tree 理论下界（必 <= 最优哈密顿回路）
    double time_ms = 0.0;
};

// 小规模精确递推求解（Held-Karp 状态压缩动态规划），默认支持 n <= 16
ExactResult solve_exact_dp(const CityGraph& g, int max_n = 16);

// 计算最小生成树（Prim）及 1-Tree 理论下界（适用任意大规模）
BoundResult compute_lower_bound(const CityGraph& g);

} // namespace tsp

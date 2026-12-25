#pragma once

#include "graph_model.hpp"

#include <string>
#include <utility>
#include <vector>

namespace tsp {

struct SolveResult {
    std::string algo_id;   // "NN", "SA", "HYBRID"
    std::string algo_name; // 中文展示名称
    std::vector<int> tour;
    double length = INF;   // 合法回路精确长度（非法时为 INF）
    double penalized_cost = INF;
    bool feasible = false;
    int inf_edges = 0;
    double time_ms = 0.0;
    // 收敛轨迹：(归一化进度或迭代步, 当前最优代价值)
    std::vector<std::pair<int, double>> convergence;
};

// ① 速度优先型：多起点最近邻法（Nearest Neighbor）
// 优先沿有限边构造可行骨架，时间复杂度 O(k * n^2)，毫秒级响应
SolveResult solve_nearest_neighbor(const CityGraph& g, unsigned int seed = 42);

// ② 质量优先型：标准模拟退火法（Simulated Annealing，随机初解起步）
// 通过概率接受较差解跳出局部陷阱，采用交换+插入邻域与几何降温
SolveResult solve_simulated_annealing(const CityGraph& g, unsigned int seed = 42);

// ③ 融合优化型：最近邻热启动 + 模拟退火全局破局 + 2-opt 局部消交叉（NN-SA-2opt）
// 结合①的快速可行起步、②的跳出局部能力，以及 2-opt 对交叉边的 O(1) 增量消除
SolveResult solve_hybrid_nn_sa_2opt(const CityGraph& g, unsigned int seed = 42);

} // namespace tsp

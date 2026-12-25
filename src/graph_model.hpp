#pragma once

#include <cmath>
#include <string>
#include <vector>

namespace tsp {

constexpr double INF = 1e18;

inline bool is_inf(double d) {
    return d >= INF * 0.5 || !std::isfinite(d);
}

enum class Scenario {
    EuclideanComplete = 0, // 随机欧氏完全图
    SparseInf = 1,         // 含 +∞ 断边稀疏图（保留随机可行骨架，用于测断边求解能力）
    CircleExact = 2,       // 圆周解析真值图（节点随机打乱，理论最优=圆周多边形周长）
    Unsolvable = 3,        // 无解拓扑图（含割点或度<2顶点，用于验证前置拦截）
    Clustered = 4,         // 多簇聚集分布图（用于基准评测贴近真实城市分布）
    PureRandomSparse = 5   // 纯随机删边稀疏图（不保证有解，用于测无解率与拦截）
};

struct CityGraph {
    int n = 0;
    std::vector<double> x;
    std::vector<double> y;
    std::vector<std::vector<double>> dist;
    double known_exact = -1.0; // 若存在解析精确最优解（如圆周图），记录于此；否则为 -1
    Scenario scenario = Scenario::EuclideanComplete;
    double inf_ratio = 0.0;
    unsigned int seed = 42;
    std::string label;
};

struct PrecheckResult {
    bool feasible = true;
    std::string reason;
    int components = 1;
    int min_degree = 0;
    int articulation_points = 0;
};

struct ValidationResult {
    bool valid = false;
    double total_length = INF;
    int inf_edges = 0;
    std::string message;
};

// 生成指定场景与规模的测试图
CityGraph generate_graph(int n, Scenario scenario, double inf_ratio, unsigned int seed);

// 图论前置必要条件检查：连通性、最小度数 >= 2、点双连通（无割点）
PrecheckResult check_hamiltonian_necessary(const CityGraph& g);

// 严格校验一条路径是否为合法哈密顿回路，并计算精确长度
ValidationResult validate_tour(const CityGraph& g, const std::vector<int>& tour);

// 计算惩罚权值（严格大于任意可能合法回路长度）
double compute_penalty_weight(const CityGraph& g);

// 场景名称转换
std::string scenario_name(Scenario s);

} // namespace tsp

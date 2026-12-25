#include "graph_model.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <queue>
#include <random>

namespace tsp {

namespace {

constexpr double PI = 3.14159265358979323846;

double euclid(double x1, double y1, double x2, double y2) {
    double dx = x1 - x2;
    double dy = y1 - y2;
    return std::sqrt(dx * dx + dy * dy);
}

void build_complete_euclidean(CityGraph& g) {
    g.dist.assign(g.n, std::vector<double>(g.n, INF));
    for (int i = 0; i < g.n; ++i) {
        for (int j = i + 1; j < g.n; ++j) {
            double d = euclid(g.x[i], g.y[i], g.x[j], g.y[j]);
            g.dist[i][j] = g.dist[j][i] = d;
        }
    }
}

void tarjan_dfs(int u, int parent, const std::vector<std::vector<int>>& adj,
                std::vector<int>& disc, std::vector<int>& low,
                std::vector<bool>& is_ap, int& timer) {
    disc[u] = low[u] = ++timer;
    int children = 0;
    for (int v : adj[u]) {
        if (v == parent) continue;
        if (disc[v] == 0) {
            ++children;
            tarjan_dfs(v, u, adj, disc, low, is_ap, timer);
            low[u] = std::min(low[u], low[v]);
            if (parent != -1 && low[v] >= disc[u]) {
                is_ap[u] = true;
            }
        } else {
            low[u] = std::min(low[u], disc[v]);
        }
    }
    if (parent == -1 && children > 1) {
        is_ap[u] = true;
    }
}

} // namespace

std::string scenario_name(Scenario s) {
    switch (s) {
        case Scenario::EuclideanComplete: return "随机欧氏完全图";
        case Scenario::SparseInf:         return "含+∞断边稀疏图";
        case Scenario::CircleExact:       return "圆周解析真值图";
        case Scenario::Unsolvable:        return "无解拓扑图";
        case Scenario::Clustered:         return "多簇聚集分布图";
        case Scenario::PureRandomSparse:  return "纯随机断边图";
    }
    return "未知场景";
}

CityGraph generate_graph(int n, Scenario scenario, double inf_ratio, unsigned int seed) {
    CityGraph g;
    g.n = std::max(1, n);
    g.scenario = scenario;
    g.inf_ratio = std::clamp(inf_ratio, 0.0, 0.95);
    g.seed = seed;
    g.label = scenario_name(scenario);
    g.x.assign(g.n, 0.0);
    g.y.assign(g.n, 0.0);

    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> coord_dist(5.0, 95.0);

    if (scenario == Scenario::CircleExact) {
        // 将节点均匀分布在圆周上并随机打乱编号，防止按索引顺次作弊
        std::vector<int> perm(g.n);
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        double cx = 50.0, cy = 50.0, radius = 40.0;
        for (int k = 0; k < g.n; ++k) {
            double theta = 2.0 * PI * k / g.n;
            int id = perm[k];
            g.x[id] = cx + radius * std::cos(theta);
            g.y[id] = cy + radius * std::sin(theta);
        }
        build_complete_euclidean(g);
        if (g.n >= 3) {
            double perim = 0.0;
            for (int k = 0; k < g.n; ++k) {
                perim += g.dist[perm[k]][perm[(k + 1) % g.n]];
            }
            g.known_exact = perim;
        }
        return g;
    }

    if (scenario == Scenario::Clustered) {
        int num_clusters = std::max(2, std::min(6, g.n / 8));
        std::vector<double> cx(num_clusters), cy(num_clusters);
        std::uniform_real_distribution<double> center_dist(15.0, 85.0);
        for (int c = 0; c < num_clusters; ++c) {
            cx[c] = center_dist(rng);
            cy[c] = center_dist(rng);
        }
        std::normal_distribution<double> jitter(0.0, 7.5);
        for (int i = 0; i < g.n; ++i) {
            int c = i % num_clusters;
            g.x[i] = std::clamp(cx[c] + jitter(rng), 3.0, 97.0);
            g.y[i] = std::clamp(cy[c] + jitter(rng), 3.0, 97.0);
        }
        build_complete_euclidean(g);
        return g;
    }

    if (scenario == Scenario::Unsolvable) {
        // 构造经典“双团单割点”无解拓扑（连通且所有点度 >= 2，但存在割点，绝无哈密顿回路）
        if (g.n >= 5) {
            int left_cnt = g.n / 2; // 0 .. left_cnt-1
            int ap = left_cnt;      // 割点
            // 左侧团坐标偏左，右侧团坐标偏右，割点居中
            std::uniform_real_distribution<double> lx(8.0, 38.0), rx(62.0, 92.0), yy(15.0, 85.0);
            for (int i = 0; i < left_cnt; ++i) {
                g.x[i] = lx(rng);
                g.y[i] = yy(rng);
            }
            g.x[ap] = 50.0;
            g.y[ap] = 50.0;
            for (int i = ap + 1; i < g.n; ++i) {
                g.x[i] = rx(rng);
                g.y[i] = yy(rng);
            }
            g.dist.assign(g.n, std::vector<double>(g.n, INF));
            // 左侧团（含割点）全连接
            for (int i = 0; i <= ap; ++i) {
                for (int j = i + 1; j <= ap; ++j) {
                    double d = euclid(g.x[i], g.y[i], g.x[j], g.y[j]);
                    g.dist[i][j] = g.dist[j][i] = d;
                }
            }
            // 右侧团（含割点）全连接
            for (int i = ap; i < g.n; ++i) {
                for (int j = i + 1; j < g.n; ++j) {
                    double d = euclid(g.x[i], g.y[i], g.x[j], g.y[j]);
                    g.dist[i][j] = g.dist[j][i] = d;
                }
            }
            return g;
        } else {
            // n < 5 时构造度为 1 的悬挂点
            for (int i = 0; i < g.n; ++i) {
                g.x[i] = coord_dist(rng);
                g.y[i] = coord_dist(rng);
            }
            g.dist.assign(g.n, std::vector<double>(g.n, INF));
            for (int i = 0; i + 1 < g.n; ++i) {
                double d = euclid(g.x[i], g.y[i], g.x[i + 1], g.y[i + 1]);
                g.dist[i][i + 1] = g.dist[i + 1][i] = d;
            }
            return g;
        }
    }

    // 默认生成平面随机坐标
    for (int i = 0; i < g.n; ++i) {
        g.x[i] = coord_dist(rng);
        g.y[i] = coord_dist(rng);
    }
    build_complete_euclidean(g);

    if (scenario == Scenario::SparseInf && g.n >= 4 && g.inf_ratio > 0.0) {
        // 先保留一条基于随机排列的隐藏可行回路（保证该稀疏图理论上有解），
        // 再对其余非骨架边按目标断边率精准删除为 +∞
        std::vector<int> perm(g.n);
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);

        std::vector<std::vector<bool>> keep(g.n, std::vector<bool>(g.n, false));
        for (int k = 0; k < g.n; ++k) {
            int u = perm[k], v = perm[(k + 1) % g.n];
            keep[u][v] = keep[v][u] = true;
        }

        std::vector<std::pair<int, int>> non_backbone;
        int total_edges = g.n * (g.n - 1) / 2;
        non_backbone.reserve(total_edges - g.n);
        for (int i = 0; i < g.n; ++i) {
            for (int j = i + 1; j < g.n; ++j) {
                if (!keep[i][j]) non_backbone.emplace_back(i, j);
            }
        }
        std::shuffle(non_backbone.begin(), non_backbone.end(), rng);

        int target_drop = static_cast<int>(std::round(total_edges * g.inf_ratio));
        int actual_drop = std::min(target_drop, static_cast<int>(non_backbone.size()));
        for (int k = 0; k < actual_drop; ++k) {
            int u = non_backbone[k].first;
            int v = non_backbone[k].second;
            g.dist[u][v] = g.dist[v][u] = INF;
        }
    } else if (scenario == Scenario::PureRandomSparse && g.n >= 3 && g.inf_ratio > 0.0) {
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        for (int i = 0; i < g.n; ++i) {
            for (int j = i + 1; j < g.n; ++j) {
                if (u01(rng) < g.inf_ratio) {
                    g.dist[i][j] = g.dist[j][i] = INF;
                }
            }
        }
    }

    return g;
}

PrecheckResult check_hamiltonian_necessary(const CityGraph& g) {
    PrecheckResult res;
    if (g.n <= 1) {
        res.feasible = true;
        res.reason = "单节点平凡回路";
        return res;
    }
    if (g.n == 2) {
        res.feasible = !is_inf(g.dist[0][1]);
        res.min_degree = res.feasible ? 1 : 0;
        res.components = res.feasible ? 1 : 2;
        res.reason = res.feasible ? "通过" : "两节点间无有限边";
        return res;
    }

    std::vector<std::vector<int>> adj(g.n);
    int min_deg = g.n;
    for (int i = 0; i < g.n; ++i) {
        for (int j = 0; j < g.n; ++j) {
            if (i != j && !is_inf(g.dist[i][j])) {
                adj[i].push_back(j);
            }
        }
        min_deg = std::min(min_deg, static_cast<int>(adj[i].size()));
    }
    res.min_degree = min_deg;

    // 1. BFS 检查连通分量个数
    std::vector<bool> vis(g.n, false);
    int comps = 0;
    for (int s = 0; s < g.n; ++s) {
        if (vis[s]) continue;
        ++comps;
        std::queue<int> q;
        q.push(s);
        vis[s] = true;
        while (!q.empty()) {
            int u = q.front();
            q.pop();
            for (int v : adj[u]) {
                if (!vis[v]) {
                    vis[v] = true;
                    q.push(v);
                }
            }
        }
    }
    res.components = comps;
    if (comps > 1) {
        res.feasible = false;
        res.reason = "图不连通（存在 " + std::to_string(comps) + " 个连通分量）";
        return res;
    }

    // 2. 检查最小度数 >= 2
    if (min_deg < 2) {
        res.feasible = false;
        res.reason = "存在度数小于 2 的顶点（最小度=" + std::to_string(min_deg) + "）";
        return res;
    }

    // 3. Tarjan 算法检测割点（点双连通性）
    std::vector<int> disc(g.n, 0), low(g.n, 0);
    std::vector<bool> is_ap(g.n, false);
    int timer = 0;
    tarjan_dfs(0, -1, adj, disc, low, is_ap, timer);
    int ap_cnt = 0;
    for (bool f : is_ap) {
        if (f) ++ap_cnt;
    }
    res.articulation_points = ap_cnt;
    if (ap_cnt > 0) {
        res.feasible = false;
        res.reason = "存在割点（共 " + std::to_string(ap_cnt) + " 个），必经节点重复，无哈密顿回路";
        return res;
    }

    res.feasible = true;
    res.reason = "满足连通性、最小度>=2与无割点条件";
    return res;
}

ValidationResult validate_tour(const CityGraph& g, const std::vector<int>& tour) {
    ValidationResult v;
    if (static_cast<int>(tour.size()) != g.n) {
        v.message = "路径节点数与城市数不匹配";
        return v;
    }
    std::vector<bool> seen(g.n, false);
    for (int id : tour) {
        if (id < 0 || id >= g.n || seen[id]) {
            v.message = "存在重复或越界城市编号";
            return v;
        }
        seen[id] = true;
    }

    double sum = 0.0;
    int inf_cnt = 0;
    for (int i = 0; i < g.n; ++i) {
        int a = tour[i];
        int b = tour[(i + 1) % g.n];
        if (is_inf(g.dist[a][b])) {
            ++inf_cnt;
        } else {
            sum += g.dist[a][b];
        }
    }
    v.inf_edges = inf_cnt;
    if (inf_cnt > 0) {
        v.valid = false;
        v.total_length = INF;
        v.message = "包含 " + std::to_string(inf_cnt) + " 条 +∞ 断边";
        return v;
    }
    v.valid = true;
    v.total_length = sum;
    v.message = "合法闭合回路";
    return v;
}

double compute_penalty_weight(const CityGraph& g) {
    double max_edge = 0.0;
    for (int i = 0; i < g.n; ++i) {
        for (int j = i + 1; j < g.n; ++j) {
            if (!is_inf(g.dist[i][j]) && g.dist[i][j] > max_edge) {
                max_edge = g.dist[i][j];
            }
        }
    }
    if (max_edge <= 0.0) max_edge = 100.0;
    // 确保单条非法边的惩罚远大于任何可能合法回路的总长
    return max_edge * static_cast<double>(g.n) * 10.0 + 1000.0;
}

} // namespace tsp

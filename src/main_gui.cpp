#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif
#define NOMINMAX

#include <windows.h>
#include <commctrl.h>
#include <gdiplus.h>

#include "benchmark.hpp"
#include "exact_and_bound.hpp"
#include "graph_model.hpp"
#include "heuristics.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

using namespace Gdiplus;

namespace {

// 控件 ID 定义
constexpr int ID_COMBO_SCENARIO = 101;
constexpr int ID_SLIDER_N       = 102;
constexpr int ID_SLIDER_INF     = 103;
constexpr int ID_CHK_NN         = 104;
constexpr int ID_CHK_SA         = 105;
constexpr int ID_CHK_HYBRID     = 106;
constexpr int ID_BTN_TAB_LIVE   = 107;
constexpr int ID_BTN_TAB_BENCH  = 108;
constexpr int ID_BTN_RUN_BENCH  = 109;
constexpr int ID_LBL_N_VAL      = 110;
constexpr int ID_LBL_INF_VAL    = 111;

constexpr int LEFT_PANEL_W = 248;

std::wstring to_wide(const std::string& s) {
    if (s.empty()) return L"";
    int len = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (len <= 0) return L"";
    std::wstring ws(len - 1, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, ws.data(), len);
    return ws;
}

std::wstring fmt_w(double v, int prec = 2) {
    if (tsp::is_inf(v) || !std::isfinite(v)) return L"N/A";
    std::wostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

struct AppState {
    // 用户可控参数（仅 4 类核心控件）
    tsp::Scenario scenario = tsp::Scenario::SparseInf;
    int n = 20;
    int inf_pct = 25;
    bool use_nn = true;
    bool use_sa = true;
    bool use_hybrid = true;
    int active_tab = 0; // 0 = 实时求解, 1 = 科学基准评测

    // 实时求解状态
    tsp::CityGraph graph;
    tsp::PrecheckResult precheck;
    double ref_value = tsp::INF;
    std::wstring ref_label = L"理论标尺";
    std::vector<tsp::SolveResult> results;
    double total_solve_ms = 0.0;

    // 基准评测状态
    bool has_bench = false;
    tsp::FullBenchmarkReport bench;
    std::wstring bench_notice = L"点击左下角“运行基准并导出”执行全套科学评测";

    // Win32 控件句柄
    HWND hCombo = nullptr;
    HWND hSliderN = nullptr;
    HWND hSliderInf = nullptr;
    HWND hLblN = nullptr;
    HWND hLblInf = nullptr;
    HWND hChkNN = nullptr;
    HWND hChkSA = nullptr;
    HWND hChkHybrid = nullptr;
    HWND hBtnTabLive = nullptr;
    HWND hBtnTabBench = nullptr;
    HWND hBtnRunBench = nullptr;
    HFONT hFont = nullptr;
    HFONT hFontBold = nullptr;
};

AppState g_app;

void recompute_live() {
    double ratio = (g_app.scenario == tsp::Scenario::SparseInf) ? (g_app.inf_pct / 100.0) : 0.0;
    g_app.graph = tsp::generate_graph(g_app.n, g_app.scenario, ratio, 42u + static_cast<unsigned int>(g_app.n * 7));
    g_app.precheck = tsp::check_hamiltonian_necessary(g_app.graph);
    g_app.results.clear();
    g_app.ref_value = tsp::INF;
    g_app.total_solve_ms = 0.0;

    if (!g_app.precheck.feasible) {
        g_app.ref_label = L"无解";
        return;
    }

    // 计算参考标尺：解析真值 > 小规模精确 DP (n<=15) > 1-Tree 理论下界
    if (g_app.graph.known_exact > 0.0) {
        g_app.ref_value = g_app.graph.known_exact;
        g_app.ref_label = L"解析最优";
    } else if (g_app.graph.n <= 15) {
        auto ex = tsp::solve_exact_dp(g_app.graph, 15);
        if (ex.solved && ex.feasible) {
            g_app.ref_value = ex.length;
            g_app.ref_label = L"精确最优";
        }
    } else {
        auto br = tsp::compute_lower_bound(g_app.graph);
        if (br.valid) {
            g_app.ref_value = br.one_tree_bound;
            g_app.ref_label = L"1-Tree下界";
        }
    }

    if (g_app.use_nn) {
        auto r = tsp::solve_nearest_neighbor(g_app.graph, 101u);
        g_app.total_solve_ms += r.time_ms;
        g_app.results.push_back(std::move(r));
    }
    if (g_app.use_sa) {
        auto r = tsp::solve_simulated_annealing(g_app.graph, 102u);
        g_app.total_solve_ms += r.time_ms;
        g_app.results.push_back(std::move(r));
    }
    if (g_app.use_hybrid) {
        auto r = tsp::solve_hybrid_nn_sa_2opt(g_app.graph, 103u);
        g_app.total_solve_ms += r.time_ms;
        g_app.results.push_back(std::move(r));
    }
}

Color algo_color(const std::string& id) {
    if (id == "NN")     return Color(255, 217, 119, 6);   // 琥珀橙
    if (id == "SA")     return Color(255, 37, 99, 235);   // 钴蓝
    return Color(255, 5, 150, 105);                       // 翠绿 (HYBRID)
}

void draw_text(Graphics& g, const std::wstring& txt, const Font& font, const Color& col,
               float x, float y, float w, float h, StringAlignment hAlign = StringAlignmentNear,
               StringAlignment vAlign = StringAlignmentNear) {
    SolidBrush br(col);
    StringFormat fmt;
    fmt.SetAlignment(hAlign);
    fmt.SetLineAlignment(vAlign);
    fmt.SetTrimming(StringTrimmingEllipsisCharacter);
    RectF rc(x, y, w, h);
    g.DrawString(txt.c_str(), -1, &font, rc, &fmt, &br);
}

void draw_card(Graphics& g, float x, float y, float w, float h) {
    SolidBrush fill(Color(255, 255, 255, 255));
    Pen border(Color(255, 226, 232, 240), 1.0f);
    g.FillRectangle(&fill, x, y, w, h);
    g.DrawRectangle(&border, x, y, w, h);
}

// 绘制页 1 左图：城市拓扑与最优闭合路线
void draw_route_plot(Graphics& g, float x, float y, float w, float h) {
    draw_card(g, x, y, w, h);
    Font titleFont(L"Microsoft YaHei", 9.5f, FontStyleBold);
    Font smallFont(L"Consolas", 8.0f, FontStyleRegular);
    draw_text(g, L"城市拓扑与最优闭合回路", titleFont, Color(255, 15, 23, 42), x + 10, y + 7, w - 120, 20);

    float px = x + 16, py = y + 32, pw = w - 32, ph = h - 44;
    if (pw < 40 || ph < 40 || g_app.graph.n <= 0) return;

    // 淡灰背景网格
    Pen gridPen(Color(255, 241, 245, 249), 1.0f);
    for (int k = 0; k <= 4; ++k) {
        float gx = px + pw * k / 4.0f;
        float gy = py + ph * k / 4.0f;
        g.DrawLine(&gridPen, gx, py, gx, py + ph);
        g.DrawLine(&gridPen, px, gy, px + pw, gy);
    }

    auto map_pt = [&](int i) -> PointF {
        float nx = static_cast<float>(g_app.graph.x[i] / 100.0);
        float ny = static_cast<float>(g_app.graph.y[i] / 100.0);
        return PointF(px + nx * pw, py + (1.0f - ny) * ph);
    };

    // 稀疏图或无解图绘制可行背景边（n<=45 时绘制，避免视觉杂乱）
    if ((g_app.scenario == tsp::Scenario::SparseInf || g_app.scenario == tsp::Scenario::Unsolvable) && g_app.graph.n <= 45) {
        Pen bgEdge(Color(55, 100, 116, 139), 1.0f);
        for (int i = 0; i < g_app.graph.n; ++i) {
            for (int j = i + 1; j < g_app.graph.n; ++j) {
                if (!tsp::is_inf(g_app.graph.dist[i][j])) {
                    g.DrawLine(&bgEdge, map_pt(i), map_pt(j));
                }
            }
        }
    }

    if (!g_app.precheck.feasible) {
        draw_text(g, L"无解：" + to_wide(g_app.precheck.reason),
                  Font(L"Microsoft YaHei", 9.0f, FontStyleBold),
                  Color(255, 220, 38, 38), x + 10, y + h - 24, w - 20, 20, StringAlignmentCenter);
    } else if (!g_app.results.empty()) {
        // 找到当前所有结果中的最短合法解；若 NN 与最优不同，则淡虚线叠加 NN 做对比
        const tsp::SolveResult* best = nullptr;
        const tsp::SolveResult* nn_res = nullptr;
        for (const auto& r : g_app.results) {
            if (r.algo_id == "NN" && r.feasible) nn_res = &r;
            if (r.feasible && (!best || r.length < best->length)) best = &r;
        }
        if (nn_res && best && nn_res != best) {
            Pen nnPen(Color(130, 217, 119, 6), 1.4f);
            nnPen.SetDashStyle(DashStyleDash);
            int n = g_app.graph.n;
            for (int i = 0; i < n; ++i) {
                g.DrawLine(&nnPen, map_pt(nn_res->tour[i]), map_pt(nn_res->tour[(i + 1) % n]));
            }
        }
        if (best) {
            Pen bestPen(algo_color(best->algo_id), 2.3f);
            int n = g_app.graph.n;
            for (int i = 0; i < n; ++i) {
                g.DrawLine(&bestPen, map_pt(best->tour[i]), map_pt(best->tour[(i + 1) % n]));
            }
            draw_text(g, L"实线=" + to_wide(best->algo_id) + L" 最优回路",
                      smallFont, algo_color(best->algo_id), x + w - 165, y + 9, 155, 16, StringAlignmentFar);
        }
    }

    // 绘制城市节点
    float r = (g_app.graph.n <= 40) ? 4.2f : (g_app.graph.n <= 100 ? 3.0f : 2.2f);
    SolidBrush nodeBr(Color(255, 30, 64, 175));
    SolidBrush startBr(Color(255, 234, 88, 12));
    Pen whiteRing(Color(255, 255, 255, 255), 1.2f);
    for (int i = 0; i < g_app.graph.n; ++i) {
        PointF pt = map_pt(i);
        g.FillEllipse(i == 0 ? &startBr : &nodeBr, pt.X - r, pt.Y - r, r * 2, r * 2);
        if (g_app.graph.n <= 60) {
            g.DrawEllipse(&whiteRing, pt.X - r, pt.Y - r, r * 2, r * 2);
        }
    }
}

// 绘制页 1 右图：迭代收敛曲线
void draw_convergence_plot(Graphics& g, float x, float y, float w, float h) {
    draw_card(g, x, y, w, h);
    Font titleFont(L"Microsoft YaHei", 9.5f, FontStyleBold);
    Font smallFont(L"Consolas", 8.0f, FontStyleRegular);
    draw_text(g, L"收敛过程对比（路径总长 vs 进度）", titleFont, Color(255, 15, 23, 42), x + 10, y + 7, w - 20, 20);

    float L = x + 52, R = x + w - 18, T = y + 38, B = y + h - 28;
    if (R - L < 50 || B - T < 40) return;

    Pen axisPen(Color(255, 100, 116, 139), 1.2f);
    g.DrawLine(&axisPen, L, T, L, B);
    g.DrawLine(&axisPen, L, B, R, B);

    if (!g_app.precheck.feasible || g_app.results.empty()) {
        draw_text(g, L"暂无收敛数据", smallFont, Color(255, 148, 163, 184), L, T, R - L, B - T,
                  StringAlignmentCenter, StringAlignmentCenter);
        return;
    }

    // 计算纵轴范围（忽略惩罚超高值，以有限合法值为核心区间）
    double ymin = tsp::INF, ymax = 0.0;
    if (!tsp::is_inf(g_app.ref_value)) {
        ymin = std::min(ymin, g_app.ref_value);
        ymax = std::max(ymax, g_app.ref_value);
    }
    double penalty = tsp::compute_penalty_weight(g_app.graph);
    for (const auto& r : g_app.results) {
        if (r.feasible) {
            ymin = std::min(ymin, r.length);
            ymax = std::max(ymax, r.length);
        }
        for (const auto& kv : r.convergence) {
            if (kv.second < penalty * 0.5) {
                ymin = std::min(ymin, kv.second);
                ymax = std::max(ymax, kv.second);
            }
        }
    }
    if (tsp::is_inf(ymin) || ymax <= ymin) {
        ymin = 0.0;
        ymax = 1000.0;
    }
    double pad = std::max(10.0, (ymax - ymin) * 0.12);
    ymin = std::max(0.0, ymin - pad * 0.6);
    ymax = ymax + pad;

    // 网格与纵轴刻度
    Pen gridPen(Color(255, 241, 245, 249), 1.0f);
    for (int k = 0; k <= 4; ++k) {
        float gy = B - (B - T) * k / 4.0f;
        double gv = ymin + (ymax - ymin) * k / 4.0;
        g.DrawLine(&gridPen, L, gy, R, gy);
        draw_text(g, fmt_w(gv, 0), smallFont, Color(255, 100, 116, 139), x + 4, gy - 7, 44, 14, StringAlignmentFar);
    }

    // 标尺虚线
    if (!tsp::is_inf(g_app.ref_value) && g_app.ref_value >= ymin && g_app.ref_value <= ymax) {
        float ry = B - static_cast<float>((g_app.ref_value - ymin) / (ymax - ymin)) * (B - T);
        Pen refPen(Color(255, 22, 163, 74), 1.3f);
        refPen.SetDashStyle(DashStyleDash);
        g.DrawLine(&refPen, L, ry, R, ry);
        draw_text(g, g_app.ref_label + L" " + fmt_w(g_app.ref_value, 1),
                  smallFont, Color(255, 22, 163, 74), R - 135, ry - 14, 132, 14, StringAlignmentFar);
    }

    // 绘制各算法收敛曲线
    float legendX = L + 8;
    for (const auto& r : g_app.results) {
        Color c = algo_color(r.algo_id);
        Pen p(c, 2.0f);
        std::vector<PointF> pts;
        int m = static_cast<int>(r.convergence.size());
        for (int i = 0; i < m; ++i) {
            double val = r.convergence[i].second;
            if (val >= penalty * 0.5) val = ymax;
            val = std::clamp(val, ymin, ymax);
            float px = (m <= 1) ? R : (L + (R - L) * i / static_cast<float>(m - 1));
            float py = B - static_cast<float>((val - ymin) / (ymax - ymin)) * (B - T);
            pts.emplace_back(px, py);
        }
        if (pts.size() == 1) {
            g.DrawLine(&p, L, pts[0].Y, R, pts[0].Y);
        } else if (pts.size() >= 2) {
            g.DrawLines(&p, pts.data(), static_cast<INT>(pts.size()));
        }
        SolidBrush br(c);
        g.FillRectangle(&br, legendX, y + 25, 10.0f, 3.0f);
        draw_text(g, to_wide(r.algo_id), smallFont, Color(255, 51, 65, 85), legendX + 13, y + 20, 56, 14);
        legendX += 72;
    }
    draw_text(g, L"迭代进度 (0% → 100%)", smallFont, Color(255, 100, 116, 139), L, B + 5, R - L, 16, StringAlignmentCenter);
}

// 绘制页 1 下半部分：实时指标汇总表
void draw_live_table(Graphics& g, float x, float y, float w, float h) {
    draw_card(g, x, y, w, h);
    Font hdrFont(L"Microsoft YaHei", 8.8f, FontStyleBold);
    Font rowFont(L"Microsoft YaHei", 8.8f, FontStyleRegular);
    Font monoFont(L"Consolas", 8.8f, FontStyleRegular);

    // 表头背景
    SolidBrush hdrBg(Color(255, 248, 250, 252));
    g.FillRectangle(&hdrBg, x + 1.0f, y + 1.0f, w - 2.0f, 28.0f);
    Pen sep(Color(255, 226, 232, 240), 1.0f);
    g.DrawLine(&sep, x, y + 29, x + w, y + 29);

    float cols[5] = {0.0f, 0.30f, 0.48f, 0.66f, 0.82f};
    const wchar_t* headers[5] = {L"算法策略", L"路径总长", L"相对标尺 Gap", L"耗时 (ms)", L"状态"};
    for (int c = 0; c < 5; ++c) {
        float cx = x + 12 + cols[c] * (w - 24);
        float cw = ((c < 4 ? cols[c + 1] : 1.0f) - cols[c]) * (w - 24);
        draw_text(g, headers[c], hdrFont, Color(255, 71, 85, 105), cx, y + 6, cw, 18);
    }

    float ry = y + 34;
    if (!g_app.precheck.feasible) {
        draw_text(g, L"当前图无解：" + to_wide(g_app.precheck.reason),
                  hdrFont, Color(255, 220, 38, 38), x + 14, ry + 12, w - 28, 24);
        return;
    }

    // 第一行展示参考标尺
    if (!tsp::is_inf(g_app.ref_value)) {
        draw_text(g, L"参考标尺（" + g_app.ref_label + L"）", rowFont, Color(255, 22, 163, 74), x + 12, ry, (cols[1] - cols[0]) * (w - 24), 22);
        draw_text(g, fmt_w(g_app.ref_value, 2), monoFont, Color(255, 22, 163, 74), x + 12 + cols[1] * (w - 24), ry, 100, 22);
        draw_text(g, L"0.00%", monoFont, Color(255, 22, 163, 74), x + 12 + cols[2] * (w - 24), ry, 100, 22);
        draw_text(g, L"-", monoFont, Color(255, 148, 163, 184), x + 12 + cols[3] * (w - 24), ry, 80, 22);
        draw_text(g, L"理论基准", rowFont, Color(255, 22, 163, 74), x + 12 + cols[4] * (w - 24), ry, 90, 22);
        ry += 26;
        g.DrawLine(&sep, x + 8, ry - 4, x + w - 8, ry - 4);
    }

    for (const auto& r : g_app.results) {
        std::wstring gap_s = L"N/A";
        if (r.feasible && !tsp::is_inf(g_app.ref_value) && g_app.ref_value > 1e-9) {
            double gap = std::max(0.0, (r.length - g_app.ref_value) / g_app.ref_value * 100.0);
            gap_s = L"+" + fmt_w(gap, 2) + L"%";
        }
        draw_text(g, to_wide(r.algo_name), rowFont, algo_color(r.algo_id), x + 12, ry, (cols[1] - cols[0]) * (w - 24), 22);
        draw_text(g, r.feasible ? fmt_w(r.length, 2) : L"非法", monoFont, Color(255, 15, 23, 42), x + 12 + cols[1] * (w - 24), ry, 100, 22);
        draw_text(g, gap_s, monoFont, Color(255, 15, 23, 42), x + 12 + cols[2] * (w - 24), ry, 100, 22);
        draw_text(g, fmt_w(r.time_ms, 2), monoFont, Color(255, 15, 23, 42), x + 12 + cols[3] * (w - 24), ry, 80, 22);
        draw_text(g, r.feasible ? L"合法回路" : L"含断边", rowFont,
                  r.feasible ? Color(255, 5, 150, 105) : Color(255, 220, 38, 38),
                  x + 12 + cols[4] * (w - 24), ry, 90, 22);
        ry += 26;
    }
}

// 绘制页 2：科学基准评测视图
void draw_benchmark_view(Graphics& g, float x, float y, float w, float h) {
    Font titleFont(L"Microsoft YaHei", 9.5f, FontStyleBold);
    Font smallFont(L"Consolas", 8.0f, FontStyleRegular);
    Font rowFont(L"Microsoft YaHei", 8.3f, FontStyleRegular);

    if (!g_app.has_bench) {
        draw_card(g, x, y, w, h);
        draw_text(g, g_app.bench_notice, titleFont, Color(255, 71, 85, 105),
                  x, y, w, h, StringAlignmentCenter, StringAlignmentCenter);
        return;
    }

    float topH = h * 0.50f;
    float gap = 10.0f;
    float halfW = (w - gap) * 0.5f;

    // 左上图：帕累托权衡（Scaling n=100 与 n=200）
    draw_card(g, x, y, halfW, topH);
    draw_text(g, L"质量-速度权衡（Scaling n=100 / 200，越靠左下越优）", titleFont, Color(255, 15, 23, 42), x + 10, y + 7, halfW - 20, 20);
    {
        float L = x + 48, R = x + halfW - 18, T = y + 36, B = y + topH - 26;
        Pen axisPen(Color(255, 100, 116, 139), 1.2f);
        g.DrawLine(&axisPen, L, T, L, B);
        g.DrawLine(&axisPen, L, B, R, B);

        double min_lt = -1.2, max_lt = 2.0, max_gap = 40.0;
        std::vector<const tsp::CaseBenchSummary*> picks;
        for (const auto& c : g_app.bench.cases) {
            if (c.suite_name == "Scaling" && (c.n == 100 || c.n == 200) && c.case_label.find("随机") != std::string::npos) {
                picks.push_back(&c);
                for (const auto& a : c.algos) {
                    if (!tsp::is_inf(a.mean_gap_pct)) {
                        max_gap = std::max(max_gap, a.mean_gap_pct * 1.15);
                        max_lt = std::max(max_lt, std::log10(std::max(0.05, a.mean_time_ms)) + 0.25);
                    }
                }
            }
        }
        for (auto* c : picks) {
            for (const auto& a : c->algos) {
                if (tsp::is_inf(a.mean_gap_pct)) continue;
                float px = L + static_cast<float>((std::log10(std::max(0.05, a.mean_time_ms)) - min_lt) / (max_lt - min_lt)) * (R - L);
                float py = B - static_cast<float>(a.mean_gap_pct / max_gap) * (B - T);
                SolidBrush br(algo_color(a.algo_id));
                g.FillEllipse(&br, px - 5.0f, py - 5.0f, 10.0f, 10.0f);
                draw_text(g, to_wide(a.algo_id) + L"(n=" + std::to_wstring(c->n) + L")",
                          smallFont, Color(255, 30, 41, 59), px + 7, py - 7, 95, 14);
            }
        }
        draw_text(g, L"平均耗时 (ms，对数刻度)", smallFont, Color(255, 100, 116, 139), L, B + 5, R - L, 15, StringAlignmentCenter);
        draw_text(g, L"Gap%", smallFont, Color(255, 100, 116, 139), x + 4, T, 40, 15);
    }

    // 右上图：跨规模耗时增长曲线
    float rx = x + halfW + gap;
    draw_card(g, rx, y, halfW, topH);
    draw_text(g, L"跨规模耗时趋势（n = 20 → 400）", titleFont, Color(255, 15, 23, 42), rx + 10, y + 7, halfW - 20, 20);
    {
        float L = rx + 48, R = rx + halfW - 18, T = y + 36, B = y + topH - 26;
        Pen axisPen(Color(255, 100, 116, 139), 1.2f);
        g.DrawLine(&axisPen, L, T, L, B);
        g.DrawLine(&axisPen, L, B, R, B);

        std::vector<const tsp::CaseBenchSummary*> sc;
        for (const auto& c : g_app.bench.cases) {
            if (c.suite_name == "Scaling" && c.case_label.find("随机") != std::string::npos) sc.push_back(&c);
        }
        if (!sc.empty()) {
            double max_n = sc.back()->n;
            double max_t = 5.0;
            for (auto* c : sc)
                for (const auto& a : c->algos) max_t = std::max(max_t, a.mean_time_ms * 1.15);

            for (int a = 0; a < 3; ++a) {
                std::vector<PointF> pts;
                for (auto* c : sc) {
                    float px = L + static_cast<float>(c->n / max_n) * (R - L);
                    float py = B - static_cast<float>(c->algos[a].mean_time_ms / max_t) * (B - T);
                    pts.emplace_back(px, py);
                }
                Pen p(algo_color(sc[0]->algos[a].algo_id), 2.0f);
                if (pts.size() >= 2) g.DrawLines(&p, pts.data(), static_cast<INT>(pts.size()));
                SolidBrush br(algo_color(sc[0]->algos[a].algo_id));
                for (const auto& pt : pts) g.FillEllipse(&br, pt.X - 3.5f, pt.Y - 3.5f, 7.0f, 7.0f);
            }
            draw_text(g, fmt_w(max_t, 0) + L"ms", smallFont, Color(255, 100, 116, 139), rx + 4, T - 4, 42, 14, StringAlignmentFar);
            draw_text(g, L"0ms", smallFont, Color(255, 100, 116, 139), rx + 4, B - 8, 42, 14, StringAlignmentFar);
            draw_text(g, L"城市规模 n (20 → " + std::to_wstring(static_cast<int>(max_n)) + L")",
                      smallFont, Color(255, 100, 116, 139), L, B + 5, R - L, 15, StringAlignmentCenter);
        }
    }

    // 下半区：代表性套件实测汇总表
    float ty = y + topH + gap;
    float th = h - topH - gap;
    draw_card(g, x, ty, w, th);
    SolidBrush hdrBg(Color(255, 248, 250, 252));
    g.FillRectangle(&hdrBg, x + 1.0f, ty + 1.0f, w - 2.0f, 26.0f);

    float cols[5] = {0.0f, 0.25f, 0.41f, 0.61f, 0.81f};
    const wchar_t* hdrs[5] = {L"代表基准场景", L"理论标尺", L"NN (速度优先)", L"SA (质量优先)", L"HYBRID (融合优化)"};
    for (int c = 0; c < 5; ++c) {
        draw_text(g, hdrs[c], titleFont, Color(255, 71, 85, 105), x + 10 + cols[c] * (w - 20), ty + 5, 170, 18);
    }

    float ry = ty + 32;
    for (const auto& c : g_app.bench.cases) {
        bool pick = (c.suite_name == "SmallExact" && c.n == 15) ||
                    (c.suite_name == "CircleExact" && (c.n == 100 || c.n == 200)) ||
                    (c.suite_name == "Scaling" && (c.n == 100 || c.n == 400) && c.case_label.find("随机") != std::string::npos) ||
                    (c.suite_name == "SparseInf" && (c.inf_ratio > 0.55));
        if (!pick || ry + 22 > ty + th) continue;

        draw_text(g, to_wide(c.case_label), rowFont, Color(255, 15, 23, 42), x + 10, ry, (cols[1] - cols[0]) * (w - 20), 20);
        draw_text(g, fmt_w(c.ref_mean, 1) + L" (" + to_wide(c.ref_type) + L")",
                  smallFont, Color(255, 22, 163, 74), x + 10 + cols[1] * (w - 20), ry + 1, 145, 20);
        for (int a = 0; a < 3; ++a) {
            const auto& st = c.algos[a];
            std::wstring cell = (st.feasible_runs == 0)
                                    ? L"可行0% (" + fmt_w(st.mean_time_ms, 1) + L"ms)"
                                    : fmt_w(st.mean_length, 1) + L" | " + fmt_w(st.mean_gap_pct, 1) + L"% | " + fmt_w(st.mean_time_ms, 1) + L"ms";
            draw_text(g, cell, smallFont, algo_color(st.algo_id), x + 10 + cols[2 + a] * (w - 20), ry + 1, 175, 20);
        }
        ry += 24;
    }
}

void paint_window(HWND hwnd) {
    PAINTSTRUCT ps;
    HDC hdc = BeginPaint(hwnd, &ps);
    RECT rc;
    GetClientRect(hwnd, &rc);
    int W = rc.right - rc.left;
    int H = rc.bottom - rc.top;
    if (W <= LEFT_PANEL_W + 40 || H <= 100) {
        EndPaint(hwnd, &ps);
        return;
    }

    // 仅重绘右侧绘图区（双缓冲防闪烁）
    int rx = LEFT_PANEL_W;
    int rw = W - LEFT_PANEL_W;
    Bitmap backBuf(rw, H, PixelFormat32bppARGB);
    Graphics g(&backBuf);
    g.SetSmoothingMode(SmoothingModeAntiAlias);
    g.SetTextRenderingHint(TextRenderingHintClearTypeGridFit);

    SolidBrush pageBg(Color(255, 241, 245, 249));
    g.FillRectangle(&pageBg, 0, 0, rw, H);

    // 顶部状态栏
    SolidBrush topBar(Color(255, 255, 255, 255));
    g.FillRectangle(&topBar, 0, 0, rw, 36);
    Pen sep(Color(255, 226, 232, 240), 1.0f);
    g.DrawLine(&sep, 0, 36, rw, 36);

    Font topFont(L"Microsoft YaHei", 9.0f, FontStyleBold);
    Font statusFont(L"Consolas", 8.8f, FontStyleRegular);
    std::wstring modeTxt = (g_app.active_tab == 0) ? L"视图：实时求解与路径对比" : L"视图：科学基准评测（Benchmark）";
    draw_text(g, modeTxt, topFont, Color(255, 15, 23, 42), 14, 9, 260, 20);

    std::wstring statusTxt;
    Color statusCol(255, 5, 150, 105);
    if (g_app.active_tab == 0) {
        if (!g_app.precheck.feasible) {
            statusTxt = L"● 无解图（前置拦截）";
            statusCol = Color(255, 220, 38, 38);
        } else {
            statusTxt = L"● 实时同步 | n=" + std::to_wstring(g_app.n) + L" | 总耗时 " + fmt_w(g_app.total_solve_ms, 2) + L" ms";
        }
    } else {
        statusTxt = g_app.has_bench ? L"● 评测完成（已导出 results/ CSV 与 SVG）" : L"● 就绪";
    }
    draw_text(g, statusTxt, statusFont, statusCol, 280, 10, static_cast<float>(rw - 294), 20, StringAlignmentFar);

    float pad = 12.0f;
    float cx = pad, cy = 36.0f + pad;
    float cw = static_cast<float>(rw) - pad * 2.0f;
    float ch = static_cast<float>(H) - cy - pad;

    if (g_app.active_tab == 0) {
        float topH = ch * 0.58f;
        float gap = 10.0f;
        float halfW = (cw - gap) * 0.5f;
        draw_route_plot(g, cx, cy, halfW, topH);
        draw_convergence_plot(g, cx + halfW + gap, cy, halfW, topH);
        draw_live_table(g, cx, cy + topH + gap, cw, ch - topH - gap);
    } else {
        draw_benchmark_view(g, cx, cy, cw, ch);
    }

    Graphics screenG(hdc);
    screenG.DrawImage(&backBuf, rx, 0);

    // 左侧控制栏背景与分割线
    SolidBrush leftBg(Color(255, 248, 250, 252));
    screenG.FillRectangle(&leftBg, 0, 0, LEFT_PANEL_W, H);
    screenG.DrawLine(&sep, LEFT_PANEL_W - 1, 0, LEFT_PANEL_W - 1, H);

    EndPaint(hwnd, &ps);
}

void refresh_right_pane(HWND hwnd) {
    RECT rc;
    GetClientRect(hwnd, &rc);
    rc.left = LEFT_PANEL_W;
    InvalidateRect(hwnd, &rc, FALSE);
}

void sync_labels() {
    SetWindowTextW(g_app.hLblN, (L"城市规模 n：" + std::to_wstring(g_app.n)).c_str());
    SetWindowTextW(g_app.hLblInf, (L"+∞ 断边比例：" + std::to_wstring(g_app.inf_pct) + L"%").c_str());
    EnableWindow(g_app.hSliderInf, g_app.scenario == tsp::Scenario::SparseInf ? TRUE : FALSE);
}

LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
        case WM_CREATE: {
            g_app.hFont = CreateFontW(-14, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
                                      DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                                      CLEARTYPE_QUALITY, DEFAULT_PITCH, L"Microsoft YaHei");
            g_app.hFontBold = CreateFontW(-15, 0, 0, 0, FW_BOLD, FALSE, FALSE, FALSE,
                                          DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                                          CLEARTYPE_QUALITY, DEFAULT_PITCH, L"Microsoft YaHei");

            auto make_ctrl = [&](const wchar_t* cls, const wchar_t* text, DWORD style,
                                 int x, int y, int w, int h, int id, bool bold = false) {
                HWND c = CreateWindowExW(0, cls, text, WS_CHILD | WS_VISIBLE | style,
                                         x, y, w, h, hwnd, reinterpret_cast<HMENU>(static_cast<intptr_t>(id)),
                                         nullptr, nullptr);
                SendMessageW(c, WM_SETFONT, reinterpret_cast<WPARAM>(bold ? g_app.hFontBold : g_app.hFont), TRUE);
                return c;
            };

            make_ctrl(L"STATIC", L"TSP 参数控制", 0, 16, 14, 210, 22, 0, true);

            // 1. 图样选择
            make_ctrl(L"STATIC", L"图样场景", 0, 16, 48, 210, 20, 0);
            g_app.hCombo = make_ctrl(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_VSCROLL, 16, 70, 214, 160, ID_COMBO_SCENARIO);
            SendMessageW(g_app.hCombo, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"随机欧氏完全图"));
            SendMessageW(g_app.hCombo, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"含 +∞ 断边稀疏图"));
            SendMessageW(g_app.hCombo, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"圆周解析真值图"));
            SendMessageW(g_app.hCombo, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"无解拓扑图"));
            SendMessageW(g_app.hCombo, CB_SETCURSEL, 1, 0);

            // 2. 规模 n 滑块
            g_app.hLblN = make_ctrl(L"STATIC", L"城市规模 n：20", 0, 16, 112, 214, 20, ID_LBL_N_VAL);
            g_app.hSliderN = make_ctrl(TRACKBAR_CLASSW, L"", TBS_AUTOTICKS, 12, 134, 222, 30, ID_SLIDER_N);
            SendMessageW(g_app.hSliderN, TBM_SETRANGE, TRUE, MAKELONG(6, 200));
            SendMessageW(g_app.hSliderN, TBM_SETPOS, TRUE, g_app.n);
            SendMessageW(g_app.hSliderN, TBM_SETTICFREQ, 20, 0);

            // 3. +∞ 断边比例滑块
            g_app.hLblInf = make_ctrl(L"STATIC", L"+∞ 断边比例：25%", 0, 16, 178, 214, 20, ID_LBL_INF_VAL);
            g_app.hSliderInf = make_ctrl(TRACKBAR_CLASSW, L"", TBS_AUTOTICKS, 12, 200, 222, 30, ID_SLIDER_INF);
            SendMessageW(g_app.hSliderInf, TBM_SETRANGE, TRUE, MAKELONG(0, 75));
            SendMessageW(g_app.hSliderInf, TBM_SETPOS, TRUE, g_app.inf_pct);
            SendMessageW(g_app.hSliderInf, TBM_SETTICFREQ, 15, 0);

            // 4. 三种算法按钮
            make_ctrl(L"STATIC", L"算法对比", 0, 16, 248, 214, 20, 0, true);
            g_app.hChkNN     = make_ctrl(L"BUTTON", L"① 最近邻（速度优先）", BS_AUTOCHECKBOX, 18, 276, 210, 24, ID_CHK_NN);
            g_app.hChkSA     = make_ctrl(L"BUTTON", L"② 模拟退火（质量优先）", BS_AUTOCHECKBOX, 18, 304, 210, 24, ID_CHK_SA);
            g_app.hChkHybrid = make_ctrl(L"BUTTON", L"③ 融合优化（NN+SA+2-opt）", BS_AUTOCHECKBOX, 18, 332, 216, 24, ID_CHK_HYBRID);
            SendMessageW(g_app.hChkNN, BM_SETCHECK, BST_CHECKED, 0);
            SendMessageW(g_app.hChkSA, BM_SETCHECK, BST_CHECKED, 0);
            SendMessageW(g_app.hChkHybrid, BM_SETCHECK, BST_CHECKED, 0);

            // 视图与基准评测按钮
            make_ctrl(L"STATIC", L"视图与基准", 0, 16, 382, 214, 20, 0, true);
            g_app.hBtnTabLive  = make_ctrl(L"BUTTON", L"实时求解视图", BS_PUSHBUTTON, 16, 408, 102, 32, ID_BTN_TAB_LIVE);
            g_app.hBtnTabBench = make_ctrl(L"BUTTON", L"基准评测视图", BS_PUSHBUTTON, 126, 408, 104, 32, ID_BTN_TAB_BENCH);
            g_app.hBtnRunBench = make_ctrl(L"BUTTON", L"运行全套基准并导出", BS_PUSHBUTTON, 16, 450, 214, 34, ID_BTN_RUN_BENCH);

            sync_labels();
            recompute_live();
            return 0;
        }
        case WM_CTLCOLORSTATIC: {
            HDC hdcStatic = reinterpret_cast<HDC>(wp);
            SetBkColor(hdcStatic, RGB(248, 250, 252));
            SetTextColor(hdcStatic, RGB(30, 41, 59));
            static HBRUSH hBrush = CreateSolidBrush(RGB(248, 250, 252));
            return reinterpret_cast<INT_PTR>(hBrush);
        }
        case WM_HSCROLL: {
            HWND src = reinterpret_cast<HWND>(lp);
            if (src == g_app.hSliderN) {
                g_app.n = static_cast<int>(SendMessageW(g_app.hSliderN, TBM_GETPOS, 0, 0));
                sync_labels();
                g_app.active_tab = 0;
                recompute_live();
                refresh_right_pane(hwnd);
            } else if (src == g_app.hSliderInf) {
                g_app.inf_pct = static_cast<int>(SendMessageW(g_app.hSliderInf, TBM_GETPOS, 0, 0));
                sync_labels();
                g_app.active_tab = 0;
                recompute_live();
                refresh_right_pane(hwnd);
            }
            return 0;
        }
        case WM_COMMAND: {
            int id = LOWORD(wp);
            int code = HIWORD(wp);
            if (id == ID_COMBO_SCENARIO && code == CBN_SELCHANGE) {
                int sel = static_cast<int>(SendMessageW(g_app.hCombo, CB_GETCURSEL, 0, 0));
                g_app.scenario = static_cast<tsp::Scenario>(sel);
                sync_labels();
                g_app.active_tab = 0;
                recompute_live();
                refresh_right_pane(hwnd);
            } else if (id == ID_CHK_NN || id == ID_CHK_SA || id == ID_CHK_HYBRID) {
                g_app.use_nn     = (SendMessageW(g_app.hChkNN, BM_GETCHECK, 0, 0) == BST_CHECKED);
                g_app.use_sa     = (SendMessageW(g_app.hChkSA, BM_GETCHECK, 0, 0) == BST_CHECKED);
                g_app.use_hybrid = (SendMessageW(g_app.hChkHybrid, BM_GETCHECK, 0, 0) == BST_CHECKED);
                g_app.active_tab = 0;
                recompute_live();
                refresh_right_pane(hwnd);
            } else if (id == ID_BTN_TAB_LIVE) {
                g_app.active_tab = 0;
                refresh_right_pane(hwnd);
            } else if (id == ID_BTN_TAB_BENCH) {
                g_app.active_tab = 1;
                refresh_right_pane(hwnd);
            } else if (id == ID_BTN_RUN_BENCH) {
                g_app.active_tab = 1;
                SetCursor(LoadCursorW(nullptr, IDC_WAIT));
                g_app.bench = tsp::run_full_benchmark(5, false, nullptr);
                tsp::export_benchmark_csv(g_app.bench, "results/benchmark_summary.csv");
                tsp::export_benchmark_svgs(g_app.bench, "results");
                g_app.has_bench = true;
                SetCursor(LoadCursorW(nullptr, IDC_ARROW));
                refresh_right_pane(hwnd);
            }
            return 0;
        }
        case WM_SIZE:
            InvalidateRect(hwnd, nullptr, FALSE);
            return 0;
        case WM_PAINT:
            paint_window(hwnd);
            return 0;
        case WM_DESTROY:
            if (g_app.hFont) DeleteObject(g_app.hFont);
            if (g_app.hFontBold) DeleteObject(g_app.hFontBold);
            PostQuitMessage(0);
            return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

} // namespace

int WINAPI wWinMain(HINSTANCE hInst, HINSTANCE, PWSTR, int nCmdShow) {
    INITCOMMONCONTROLSEX icc{sizeof(icc), ICC_BAR_CLASSES};
    InitCommonControlsEx(&icc);

    GdiplusStartupInput gdiInput;
    ULONG_PTR gdiToken = 0;
    GdiplusStartup(&gdiToken, &gdiInput, nullptr);

    const wchar_t* clsName = L"TSPWorkbenchWindow";
    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.lpfnWndProc = WndProc;
    wc.hInstance = hInst;
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.hbrBackground = reinterpret_cast<HBRUSH>(COLOR_WINDOW + 1);
    wc.lpszClassName = clsName;
    RegisterClassExW(&wc);

    HWND hwnd = CreateWindowExW(
        0, clsName, L"TSP 离散数学建模与启发式求解工作台（C++17）",
        WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT, 1180, 720,
        nullptr, nullptr, hInst, nullptr);

    ShowWindow(hwnd, nCmdShow);
    UpdateWindow(hwnd);

    MSG msg;
    while (GetMessageW(&msg, nullptr, 0, 0)) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }

    GdiplusShutdown(gdiToken);
    return 0;
}

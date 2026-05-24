#pragma once

#include <zombie/zombie.h>

    template<typename T>
bool is_nan_inf(T value) {
    static_assert(std::is_floating_point_v<T>, 
                  "is_nan can only be used with floating point types");
    return (std::isnan(value) || std::isinf(value));
}

template<typename T>
bool is_nan(T value) {
    static_assert(std::is_floating_point_v<T>, 
                  "is_nan can only be used with floating point types");
    return std::isnan(value);
}

#include <tbb/tbb.h>

#include <tbb/parallel_for.h>
#include <tbb/blocked_range.h>
template <typename T, size_t DIM>
void smooth_edges(size_t gridSize,
                  std::vector<std::vector<zombie::PointData<T, DIM>>>& solution_with_gradient,
                  const std::vector<size_t>& oldToNew,
                  size_t N,
                  const std::vector<std::pair<int, int>>& offsets)
{

    constexpr int radius = 3;
    constexpr T sigma2 = T(2.0);
    const size_t GS = gridSize;
    const size_t total = GS * GS;

    int offsets_size = offsets.size();
    std::vector<T> default_raw_vec(offsets_size, std::numeric_limits<T>::signaling_NaN());
    std::vector<T> default_smooth_vec(offsets_size, T(0));

    std::vector<std::vector<T>> raw_vars(total, default_raw_vec);
    std::vector<std::vector<T>> smoothed(total, default_smooth_vec);

    // Step 1: 填充原始数据
    for (size_t i = 0; i < N; ++i) {
        if (oldToNew[i] == std::numeric_limits<size_t>::max()) continue;
        size_t idx = (i / GS) * GS + (i % GS);
        for (size_t d = 0; d < offsets.size(); ++d) {
            if (solution_with_gradient[i].size() > d && solution_with_gradient[i][d].count > 0) {
                raw_vars[idx][d] = solution_with_gradient[i][d].variance;
            }
        }
    }

    // Step 2: TBB 并行高斯平滑（8个方向 + 所有网格点一起并行）
    tbb::parallel_for(tbb::blocked_range<size_t>(0, total * offsets.size()), [&](const tbb::blocked_range<size_t>& r) {
        for (size_t flat = r.begin(); flat != r.end(); ++flat) {
            size_t d = flat / total;
            size_t idx = flat % total;
            size_t y = idx / GS;
            size_t x = idx % GS;

            T val = raw_vars[idx][d];
            if (std::isnan(val)) {
                smoothed[idx][d] = val;
                continue;
            }

            T sum_val = 0, sum_w = 0;
            int dy0 = offsets[d].first;
            int dx0 = offsets[d].second;

            for (int dy = -radius; dy <= radius; ++dy) {
                int py = static_cast<int>(y) + dy;
                if (py < 0 || py >= static_cast<int>(GS)) continue;
                for (int dx = -radius; dx <= radius; ++dx) {
                    int px = static_cast<int>(x) + dx;
                    if (px < 0 || px >= static_cast<int>(GS)) continue;

                    int qy = py + dy0;
                    int qx = px + dx0;
                    if (qy >= 0 && qy < static_cast<int>(GS) &&
                        qx >= 0 && qx < static_cast<int>(GS)) {
                        size_t qidx = qy * GS + qx;
                        T qval = raw_vars[qidx][d];
                        if (!std::isnan(qval)) {
                            T dist2 = T(dy * dy + dx * dx);
                            T w = std::exp(-dist2 / sigma2);
                            sum_val += w * qval;
                            sum_w += w;
                        }
                    }
                }
            }
            smoothed[idx][d] = (sum_w > T(1e-10)) ? sum_val / sum_w : val;
        }
    }, tbb::auto_partitioner());

    // Step 3: 写回结果（并行）
    tbb::parallel_for(tbb::blocked_range<size_t>(0, N), [&](const tbb::blocked_range<size_t>& r) {
        for (size_t i = r.begin(); i != r.end(); ++i) {
            if (oldToNew[i] == std::numeric_limits<size_t>::max()) continue;
            size_t idx = (i / GS) * GS + (i % GS);
            for (size_t d = 0; d < offsets.size(); ++d) {
                if (solution_with_gradient[i].size() > d) {
                    T v = smoothed[idx][d];
                    if (!std::isnan(v)) {
                        solution_with_gradient[i][d].variance = v;
                    }
                }
            }
        }
    });
}

template <typename T, size_t DIM>
void smooth_valid_solution(size_t gridSize,
                           std::vector<zombie::PointData<T, DIM>>& valid_solution,
                           const std::vector<size_t>& oldToNew,
                           size_t N, const std::vector<std::pair<int, int>> offsets)
{
    constexpr int radius = 3;
    constexpr T sigma2 = T(2.0);
    const size_t GS = gridSize;
    const size_t total = GS * GS;

    std::vector<T> raw_vars(total, std::numeric_limits<T>::signaling_NaN());
    std::vector<T> smoothed(total, T(0));

    // 填充
    for (size_t i = 0; i < N; ++i) {
        if (oldToNew[i] != std::numeric_limits<size_t>::max()) {
            size_t idx = (i / GS) * GS + (i % GS);
            raw_vars[idx] = valid_solution[oldToNew[i]].variance;
        }
    }

    // TBB 并行高斯平滑（所有点一起并行）
    tbb::parallel_for(tbb::blocked_range<size_t>(0, total), [&](const tbb::blocked_range<size_t>& r) {
        for (size_t idx = r.begin(); idx != r.end(); ++idx) {
            size_t y = idx / GS;
            size_t x = idx % GS;
            T val = raw_vars[idx];
            if (std::isnan(val)) {
                smoothed[idx] = val;
                continue;
            }

            T sum_val = 0, sum_w = 0;
            for (int dy = -radius; dy <= radius; ++dy) {
                int ny = static_cast<int>(y) + dy;
                if (ny < 0 || ny >= static_cast<int>(GS)) continue;
                for (int dx = -radius; dx <= radius; ++dx) {
                    int nx = static_cast<int>(x) + dx;
                    if (nx < 0 || nx >= static_cast<int>(GS)) continue;
                    size_t nidx = ny * GS + nx;
                    T nval = raw_vars[nidx];
                    if (!std::isnan(nval)) {
                        T dist2 = T(dy * dy + dx * dx);
                        T w = std::exp(-dist2 / sigma2);
                        sum_val += w * nval;
                        sum_w += w;
                    }
                }
            }
            smoothed[idx] = (sum_w > T(1e-10)) ? sum_val / sum_w : val;
        }
    }, tbb::auto_partitioner());

    // 写回
    tbb::parallel_for(tbb::blocked_range<size_t>(0, N), [&](const tbb::blocked_range<size_t>& r) {
        for (size_t i = r.begin(); i != r.end(); ++i) {
            if (oldToNew[i] != std::numeric_limits<size_t>::max()) {
                size_t idx = (i / GS) * GS + (i % GS);
                T v = smoothed[idx];
                if (!std::isnan(v)) {
                    valid_solution[oldToNew[i]].variance = v;
                }
            }
        }
    });
}

template <typename T, size_t DIM>
void extract_edges_2d(size_t gridSize,
                     const std::vector<std::vector<zombie::PointData<T, DIM>>>& solution_with_gradient,
                     const std::vector<size_t>& oldToNew,
                     const size_t N,
                     const std::vector<std::pair<int, int>>& offsets,
                     std::vector<zombie::Edge<T>>& edges, bool ignore_reverse = true) {
    auto step5_start = std::chrono::high_resolution_clock::now();
    edges.clear();  // 清空现有 edges
    int size = offsets.size();
    edges.reserve(N * size);  // 预分配空间，假设最多 N*8 条边

    for (size_t i = 0; i < N; ++i) {
        if (oldToNew[i] == std::numeric_limits<size_t>::max()) {
            continue;
        }
        size_t row = i / gridSize;
        size_t col = i % gridSize;
        for (size_t d = 0; d < offsets.size(); ++d) {
            const auto& [dx, dy] = offsets[d];
            int newRow = row + dx;
            int newCol = col + dy;
            if (newRow >= 0 && newRow < (int)gridSize && newCol >= 0 && newCol < (int)gridSize) {
                size_t j = newRow * gridSize + newCol;
                if (oldToNew[j] == std::numeric_limits<size_t>::max()) {
                    continue;
                }
                if (oldToNew[i] < oldToNew[j] && ignore_reverse) {
                    continue;  // 跳过逆序边
                }
                if (solution_with_gradient[i].size() > d && solution_with_gradient[i][d].count > 0) {
                    edges.push_back({oldToNew[i], oldToNew[j],
                                    solution_with_gradient[i][d].solution,
                                    solution_with_gradient[i][d].variance,
                                    solution_with_gradient[i][d].count});
                }
            }
        }
    }
}

template<typename T, size_t DIM>
void computeContributionDifferences(
    const zombie::CachesBall<T, DIM>& ball,           // ball 引用
    const zombie::Vector<DIM>& pt_i,                  // samplePts[i].pt - 使用 zombie::Vector<DIM>
    const zombie::Vector<DIM>& pt_j,                  // samplePts[j].pt - 使用 zombie::Vector<DIM>
    T& diffMean,                                      // 运行均值
    T& diffM2,                                        // 运行平方差和
    int& point_count,                                 // 有效点计数
    size_t i, size_t j,                                // 调试用索引
    pcg32& sampler, const zombie::PDE<T, DIM>& pde
) {
    const auto& points = ball.points;
    const auto& sourcePoints = ball.sourcePoints;
    size_t num_points = points.size();

    if (num_points <= 1) return; // Skip if insufficient points

    for (size_t l = 0; l < num_points; ++l) {
        if (is_nan_inf(points[l].jacobi)) {
            continue; // Skip points with invalid jacobi
        }

        double contrib_i = 0.0, contrib_j = 0.0;

        // Source points contribution
        if (sourcePoints[l].isValid) {
            contrib_i += sourcePoints[l].jacobi * ball.greenFunctionG(pt_i, sourcePoints[l].point, DIM);
            contrib_j += sourcePoints[l].jacobi * ball.greenFunctionG(pt_j, sourcePoints[l].point, DIM);
        }

        contrib_i += points[l].value * ball.getPossionKernelFinal(pt_i, l);
        contrib_j += points[l].value * ball.getPossionKernelFinal(pt_j, l);

        // Compute difference and update running statistics
        T diff_contrib = static_cast<T>(contrib_j - contrib_i);

        // Update running mean and M2 using Welford's algorithm
        point_count += 1;
        T delta = diff_contrib - diffMean;
        diffMean += delta / point_count;
        T delta2 = diff_contrib - diffMean;
        diffM2 += delta * delta2;
    }
    // std::cout << diffMean <<" " << diffM2<< std::endl;
}
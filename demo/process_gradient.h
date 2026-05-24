#pragma once

#include <zombie/zombie.h>
#include "edges_utils.h"


// ============ 2D 专用处理函数 ============
template<typename T, size_t DIM>
void processPoint2D(
    size_t i,
    const std::vector<size_t>& oldToNew,
    size_t gridSize,
    const std::vector<std::pair<int,int>>& offsets,  // 注意：这里是 (dx, dy)
    const std::vector<zombie::SamplePoint<T, DIM>>& samplePts,
    const std::vector<zombie::CachesBall<T, DIM>>& cachesBalls,
    const std::vector<size_t>& point_to_ball_indices,
    pcg32& sampler,
    const zombie::PDE<T, DIM>& pde,
    std::vector<std::vector<zombie::PointData<T, DIM>>>& solution_with_gradient)
{
    if (oldToNew[i] == std::numeric_limits<size_t>::max())
        return;

    size_t row = i / gridSize;
    size_t col = i % gridSize;

    for (size_t d = 0; d < offsets.size(); ++d) {
        const auto& [dx, dy] = offsets[d];
        int newRow = static_cast<int>(row) + dx;
        int newCol = static_cast<int>(col) + dy;

        if (newRow < 0 || newRow >= static_cast<int>(gridSize) ||
            newCol < 0 || newCol >= static_cast<int>(gridSize)) {
            solution_with_gradient[i].push_back({T(0.0), std::numeric_limits<T>::infinity(), 0});
            continue;
        }

        size_t j = static_cast<size_t>(newRow) * gridSize + newCol;
        if (oldToNew[j] == std::numeric_limits<size_t>::max()) {
            solution_with_gradient[i].push_back({T(0.0), std::numeric_limits<T>::infinity(), 0});
            continue;
        }

        // ===== 下面这整段完全复制你原来的核心逻辑 =====
        bool iSatisfies = (samplePts[i].estimationQuantity != zombie::EstimationQuantity::Skip);
        bool jSatisfies = (samplePts[j].estimationQuantity != zombie::EstimationQuantity::Skip);

        if (iSatisfies && jSatisfies) {
            T diffMean = T(0.0);
            T diffM2   = T(0.0);
            int point_count = 0;

            size_t k_i = point_to_ball_indices[i];
            // if(k_i > cachesBalls.size()){
            //     if(samplePts[i].estimationQuantity == zombie::EstimationQuantity::Solution){
            //         std::cout << "error";
            //     }
            //     std::cout << k_i <<" " << cachesBalls.size()<< std::endl;
            // }
            
            if (cachesBalls[k_i].satisfyBallCondition(samplePts[j])) {
                computeContributionDifferences<T, DIM>(cachesBalls[k_i], samplePts[i].pt, samplePts[j].pt,
                    diffMean, diffM2, point_count, i, j, sampler, pde);
            }
            size_t k_j = point_to_ball_indices[j];
            // if(k_j > cachesBalls.size()){
            //     if(samplePts[j].estimationQuantity == zombie::EstimationQuantity::Solution){
            //         std::cout << "error";
            //     }
            //     std::cout << k_j << " " << cachesBalls.size()<< std::endl;
            // }
            
            
            if (cachesBalls[k_j].satisfyBallCondition(samplePts[i])) {
                computeContributionDifferences<T, DIM>(cachesBalls[k_j], samplePts[i].pt, samplePts[j].pt,
                    diffMean, diffM2, point_count, i, j, sampler, pde);
            }

            if (point_count > 1) {
                T diffVariance = diffM2 / (point_count - 1);
                solution_with_gradient[i].push_back({diffMean, diffVariance, point_count});
            } else {
                diffMean = -samplePts[i].statistics.getEstimatedSolution() + samplePts[j].statistics.getEstimatedSolution();
                T diffVariance = samplePts[i].statistics.getEstimatedSolutionVariance() + samplePts[j].statistics.getEstimatedSolutionVariance();
                int point_count = samplePts[i].statistics.getSolutionEstimateCount();
                solution_with_gradient[i].push_back({diffMean, diffVariance, point_count});
            }
        } else {
            solution_with_gradient[i].push_back({T(0.0), std::numeric_limits<T>::infinity(), 0});
        }
    }
}

template <typename T, size_t DIM>
std::pair<std::vector<zombie::PointData<T, DIM>>, std::vector<zombie::Edge<T>>>
computeValidSolutionAndEdges(
    const std::vector<zombie::SamplePoint<T, DIM>>& samplePts,
    const std::vector<zombie::CachesBall<T, DIM>>& cachesBalls,
    const zombie::PDE<T, DIM>& pde,
    size_t gridSize,
    bool debug = true,
    bool useMultithreading = true,
    int neighbors_radius = 0, int smooth_radius = 3)
{
    using namespace std::chrono;

    const size_t N = samplePts.size();
    if (N == 0) {
        throw std::runtime_error("Empty samplePts vector");
    }

    auto t_start = high_resolution_clock::now();
    auto print = [&](const std::string& msg, auto t0) {
        if (debug) {
            auto ms = duration_cast<microseconds>(high_resolution_clock::now() - t0).count() / 1000.0;
            std::cout << msg << " took " << ms << " ms\n";
        }
    };

    // Step 1: 初始化 solution
    auto t1 = high_resolution_clock::now();
    std::vector<zombie::PointData<T, DIM>> solution(N, {T(0), T(0), 0});

    if (useMultithreading) {
        #pragma omp parallel for schedule(dynamic)
        for (size_t i = 0; i < N; ++i) {
            if (samplePts[i].estimationQuantity == zombie::EstimationQuantity::Skip) {
                solution[i] = {T(0), T(0), 0};
                continue;
            }
            T mean = samplePts[i].statistics.getEstimatedSolution();
            T var  = samplePts[i].statistics.getEstimatedSolutionVariance();
            solution[i] = {mean, var, 1};
        }
    } else {
        for (size_t i = 0; i < N; ++i) {
            if (samplePts[i].estimationQuantity == zombie::EstimationQuantity::Skip) {
                solution[i] = {T(0), T(0), 0};
                continue;
            }
            T mean = samplePts[i].statistics.getEstimatedSolution();
            T var  = samplePts[i].statistics.getEstimatedSolutionVariance();
            solution[i] = {mean, var, 1};
        }
    }
    print("Step 1: Initialize solution", t1);

    // Step 2: 提取有效点 + old -> new 映射
    auto t2 = high_resolution_clock::now();
    std::vector<size_t> oldToNew(N, std::numeric_limits<size_t>::max());
    std::vector<zombie::PointData<T, DIM>> valid_solution;
    valid_solution.reserve(N);

    size_t validCnt = 0;
    for (size_t i = 0; i < N; ++i) {
        if (solution[i].count > 0) {
            oldToNew[i] = validCnt++;
            valid_solution.push_back(solution[i]);
        }
    }
    if (debug) std::cout << "Valid points: " << validCnt << " / " << N << "\n";
    print("Step 2: Build valid mapping", t2);
    if (debug) std::cout << cachesBalls.size() << std::endl;
    // Step 3a: point -> ball index
    auto t3a = high_resolution_clock::now();
    std::vector<size_t> point_to_ball(N, std::numeric_limits<size_t>::max());
    for (size_t k = 0; k < cachesBalls.size(); ++k) {
        size_t idx = cachesBalls[k].index;
        if (idx < N) point_to_ball[idx] = k;
    }
    print("Step 3a: point_to_ball index", t3a);

    // Step 3b: 计算梯度（核心）
    auto t3b = high_resolution_clock::now();
    std::vector<std::vector<zombie::PointData<T, DIM>>> solution_with_gradient(N);

    // 注意：这里不能用 const，因为 processPoint3D 可能要修改 offsets（你原代码也是非const）
    std::vector<std::pair<int, int>> offsets2d = {
        {-1,0},{1,0},{0,-1},{0,1},{-1,-1},{-1,1},{1,-1},{1,1}
    };

    if (debug) std::cout << "Using neighbors radius: " << neighbors_radius << std::endl;
    ProgressBar pb(samplePts.size());
    std::function<void(int, int)> reportProgress = getReportProgressCallback(pb);

    pcg32 rng(duration_cast<nanoseconds>(high_resolution_clock::now().time_since_epoch()).count());
    auto process_task = [&](size_t i, const tbb::blocked_range<size_t>& range) {
        pcg32 local_rng = rng;
        local_rng.advance(i * 12345ULL);

        if constexpr (DIM == 2) {
            processPoint2D<T, DIM>(i, oldToNew, gridSize, offsets2d,
                                samplePts, cachesBalls, point_to_ball,
                                local_rng, pde, solution_with_gradient);
        }else{
            std::cout << "NOT IMPLEMENTED";
        }
    };

    // ============ 执行并行 ============
    if (useMultithreading) {
        tbb::parallel_for(tbb::blocked_range<size_t>(0, N),
            [&](const tbb::blocked_range<size_t>& range) {
                for (size_t i = range.begin(); i < range.end(); ++i) {
                    process_task(i, range);  // 传入 range 给回调用
                }
            });
    }else {
        tbb::blocked_range<size_t> dummy_range(0, N);
        for (size_t i = 0; i < N; ++i) {
            process_task(i, dummy_range);
        }
    }
    print("Step 3b: Compute gradients", t3b);

    // Step 4: 平滑
    auto t4 = high_resolution_clock::now();
    if constexpr (DIM == 2) {
        smooth_valid_solution(gridSize, valid_solution, oldToNew, N, offsets2d);
        smooth_edges(gridSize, solution_with_gradient, oldToNew, N, offsets2d);
    }
    print("Step 4b: Smoothing", t4);

    // Step 5: 提取 edges
    auto t5 = high_resolution_clock::now();
    std::vector<zombie::Edge<T>> edges;
    edges.reserve(N * 8);

    if constexpr (DIM == 2) {
        extract_edges_2d<T>(gridSize, solution_with_gradient, oldToNew, N, offsets2d, edges);
    }
    if (debug) std::cout << "Extracted edges: " << edges.size() << "\n";
    print("Step 5: Extract edges", t5);

    // NaN/Inf 清理
    for (auto& p : valid_solution) {
        if (std::isnan(p.solution) || std::isinf(p.solution) ||
            std::isnan(p.variance)  || std::isinf(p.variance)) {
            p.solution = T(0);
            p.variance = T(1);
        }
    }
    for (auto& e : edges) {
        if (std::isnan(e.mean) || std::isinf(e.mean) ||
            std::isnan(e.variance) || std::isinf(e.variance)) {
            e.mean = T(0);
            e.variance = T(1);
        }
    }

    if (debug) {
        auto total_ms = duration_cast<microseconds>(high_resolution_clock::now() - t_start).count() / 1000.0;
        std::cout << "computeValidSolutionAndEdges total: " << total_ms << " ms\n";
    }

    return {std::move(valid_solution), std::move(edges)};
}
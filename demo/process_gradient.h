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

// ============ 2D 专用处理函数 ============
template<typename T, size_t DIM>
void processPoint2D2(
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
            if (cachesBalls[k_i].satisfyBallCondition(samplePts[j])) {
                computeContributionDifferences<T, DIM>(cachesBalls[k_i], samplePts[i].pt, samplePts[j].pt,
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

template<size_t DIM>
std::vector<size_t> get26NeighborIndices(size_t i, size_t gridRes) {
    // 1. 恢复中心点 i 的 (x, y, z) 坐标
    size_t z_center = i % gridRes;
    size_t y_center = (i / gridRes) % gridRes;
    size_t x_center = i / (gridRes * gridRes);

    std::vector<size_t> neighborIndices;

    // 2. 遍历所有 27 种可能的 (dz, dy, dx) 偏移
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                
                // 排除中心点自身 (dx=0, dy=0, dz=0)
                if (dx == 0 && dy == 0 && dz == 0) {
                    continue;
                }

                // 3. 计算邻居的 (x, y, z) 坐标
                int newX = static_cast<int>(x_center) + dx;
                int newY = static_cast<int>(y_center) + dy;
                int newZ = static_cast<int>(z_center) + dz;

                // 4. 边界检查：确保邻居在新网格范围内 [0, gridRes-1]
                if (newX < 0 || newX >= static_cast<int>(gridRes) ||
                    newY < 0 || newY >= static_cast<int>(gridRes) ||
                    newZ < 0 || newZ >= static_cast<int>(gridRes)) {
                    continue; // 邻居在边界之外
                }

                // 5. 将 3D 坐标转换回 1D 索引 j
                size_t j = (static_cast<size_t>(newX) * gridRes + newY) * gridRes + newZ;
                
                // 6. 添加到列表中
                neighborIndices.push_back(j);
            }
        }
    }

    return neighborIndices;
}

// ============ 3D 专用处理函数 ============
template<typename T, size_t DIM>
void processPoint3D(
    size_t i,
    const std::vector<size_t>& oldToNew,
    size_t gridRes,
    std::vector<std::array<int,3>>& dynamic_offsets,  // (dz, dy,  dx)
    bool solve_local,
    const std::vector<zombie::SamplePoint<T, DIM>>& samplePts,
    const std::vector<zombie::CachesBall<T, DIM>>& cachesBalls,
    const std::vector<size_t>& point_to_ball_indices,
    pcg32& sampler,
    const zombie::PDE<T, DIM>& pde,
    std::vector<std::vector<zombie::PointData<T, DIM>>>& solution_with_gradient, const std::string& solve_slice = "none")
{
    if (oldToNew[i] == std::numeric_limits<size_t>::max())
        return;
    size_t z = i % gridRes;
    size_t y = (i / gridRes) % gridRes;
    size_t x = i / (gridRes * gridRes);
    if(solve_slice == "xy"){
        z = 0;
        y = i  % gridRes;
        x = i / gridRes;
    }else if(solve_slice == "xz"){
        z = i % gridRes;
        y = 0;
        x = i / gridRes;
    }else if(solve_slice == "yz"){
        z = i % gridRes;
        y = i / gridRes;
        x = 0;
    }

    

    for (size_t d = 0; d < dynamic_offsets.size(); ++d) {
        const auto& [dz, dy, dx] = dynamic_offsets[d];
        int newZ = static_cast<int>(z) + dz;
        int newY = static_cast<int>(y) + dy;
        int newX = static_cast<int>(x) + dx;

        if (solve_local && newX != 0) {
            solution_with_gradient[i].push_back({T(0.0), std::numeric_limits<T>::infinity(), 0});
            continue;
        }

        if (newZ < 0 || newZ >= static_cast<int>(gridRes) ||
            newY < 0 || newY >= static_cast<int>(gridRes) ||
            newX < 0 || newX >= static_cast<int>(gridRes)) {
            solution_with_gradient[i].push_back({T(0.0), std::numeric_limits<T>::infinity(), 0});
            continue;
        }

        size_t j = (static_cast<size_t>(newX) * gridRes + newY) * gridRes + newZ;
        if(solve_slice == "xy"){
            j = newX * gridRes + newY;
        }else if(solve_slice == "xz"){
            j = newX * gridRes + newZ;
        }else if(solve_slice == "yz"){
            j = newY * gridRes + newZ;
        }
        if (oldToNew[j] == std::numeric_limits<size_t>::max()) {
            solution_with_gradient[i].push_back({T(0.0), std::numeric_limits<T>::infinity(), 0});
            continue;
        }

        // ===== 完全相同的核心逻辑（和上面一模一样）=====
        bool iSatisfies = (samplePts[i].estimationQuantity != zombie::EstimationQuantity::Skip);
        bool jSatisfies = (samplePts[j].estimationQuantity != zombie::EstimationQuantity::Skip);

        std::vector<size_t> i_neighbor_indices = get26NeighborIndices<DIM>(i, gridRes);

        // 2. 准备一个向量来存储邻居缓存球的引用或索引
        std::vector<size_t> neighbor_ball_indices;
        for (size_t n_idx : i_neighbor_indices) {
            if (oldToNew[n_idx] != std::numeric_limits<size_t>::max()) {
                neighbor_ball_indices.push_back(point_to_ball_indices[n_idx]);
            }
        }

        if (iSatisfies && jSatisfies) {
            T diffMean = T(0.0);
            T diffM2   = T(0.0);
            int point_count = 0;

            size_t k_i = point_to_ball_indices[i];
            if (cachesBalls[k_i].satisfyBallCondition(samplePts[j])) {
                
                computeContributionDifferences<T, DIM>(cachesBalls[k_i], samplePts[i].pt, samplePts[j].pt,
                    diffMean, diffM2, point_count, i, j, sampler, pde);
            }

            size_t k_j = point_to_ball_indices[j];
            if (cachesBalls[k_j].satisfyBallCondition(samplePts[i])) {
                computeContributionDifferences<T, DIM>(cachesBalls[k_j], samplePts[i].pt, samplePts[j].pt,
                    diffMean, diffM2, point_count, i, j, sampler, pde);
            }

            // for(size_t neighbor_ball_index : neighbor_ball_indices) {
            //     if (cachesBalls[neighbor_ball_index].satisfyBallCondition(samplePts[j]) && cachesBalls[neighbor_ball_index].satisfyBallCondition(samplePts[i])) {
            //         computeContributionDifferences<T, DIM>(cachesBalls[neighbor_ball_index], samplePts[i].pt, samplePts[j].pt,
            //                 diffMean, diffM2, point_count, i, j, sampler, pde);

            //     }
            // }

            if (point_count > 1) {
                T diffVariance = diffM2 / (point_count - 1);
                // if(diffVariance > 0.1 * samplePts[i].statistics.getEstimatedSolution() && i > 109600 && i < 109700){
                //     std::cout << i << " " << samplePts[i].statistics.getEstimatedSolution() << " " << diffVariance << std::endl;
                // }
                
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

// ============ 3D 专用处理函数 ============
template<typename T, size_t DIM>
void processPoint3DIrregular(
    size_t i,
    const std::vector<size_t>& oldToNew,
    size_t gridRes,
    bool solve_local,
    const std::vector<zombie::SamplePoint<T, DIM>>& samplePts,
    const std::vector<zombie::CachesBall<T, DIM>>& cachesBalls,
    const std::vector<size_t>& point_to_ball_indices,
    pcg32& sampler,
    const zombie::PDE<T, DIM>& pde,
    std::vector<std::vector<zombie::PointData<T, DIM>>>& solution_with_gradient, std::vector<std::vector<int>>& neighbors)
{
    if (oldToNew[i] == std::numeric_limits<size_t>::max())
        return;
    //std::cout << neighbors[i].size() << std::endl;
    for (int neigh : neighbors[i]) {
        size_t j = static_cast<size_t>(neigh);

        if (oldToNew[j] == std::numeric_limits<size_t>::max()) {
            solution_with_gradient[i].push_back({T(0.0), std::numeric_limits<T>::infinity(), 0});
            continue;
        }

        // ===== 完全相同的核心逻辑（和上面一模一样）=====
        bool iSatisfies = (samplePts[i].estimationQuantity != zombie::EstimationQuantity::Skip);
        bool jSatisfies = (samplePts[j].estimationQuantity != zombie::EstimationQuantity::Skip);

        // std::vector<size_t> i_neighbor_indices = get26NeighborIndices<DIM>(i, gridRes);

        // // 2. 准备一个向量来存储邻居缓存球的引用或索引
        // std::vector<size_t> neighbor_ball_indices;
        // for (size_t n_idx : i_neighbor_indices) {
        //     if (oldToNew[n_idx] != std::numeric_limits<size_t>::max()) {
        //         neighbor_ball_indices.push_back(point_to_ball_indices[n_idx]);
        //     }
        // }

        if (iSatisfies && jSatisfies) {
            T diffMean = T(0.0);
            T diffM2   = T(0.0);
            int point_count = 0;

            size_t k_i = point_to_ball_indices[i];
            if (cachesBalls[k_i].satisfyBallCondition(samplePts[j])) {
                
                computeContributionDifferences<T, DIM>(cachesBalls[k_i], samplePts[i].pt, samplePts[j].pt,
                    diffMean, diffM2, point_count, i, j, sampler, pde);
            }

            size_t k_j = point_to_ball_indices[j];
            if (cachesBalls[k_j].satisfyBallCondition(samplePts[i])) {
                computeContributionDifferences<T, DIM>(cachesBalls[k_j], samplePts[i].pt, samplePts[j].pt,
                    diffMean, diffM2, point_count, i, j, sampler, pde);
            }

            // for(size_t neighbor_ball_index : neighbor_ball_indices) {
            //     if (cachesBalls[neighbor_ball_index].satisfyBallCondition(samplePts[j]) && cachesBalls[neighbor_ball_index].satisfyBallCondition(samplePts[i])) {
            //         computeContributionDifferences<T, DIM>(cachesBalls[neighbor_ball_index], samplePts[i].pt, samplePts[j].pt,
            //                 diffMean, diffM2, point_count, i, j, sampler, pde);

            //     }
            // }

            if (point_count > 1) {
                T diffVariance = diffM2 / (point_count - 1);
                // if(diffVariance > 0.1 * samplePts[i].statistics.getEstimatedSolution() && i > 109600 && i < 109700){
                //     std::cout << i << " " << samplePts[i].statistics.getEstimatedSolution() << " " << diffVariance << std::endl;
                // }
                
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

template<typename T, size_t DIM>
void processPoint2DEnhanced(
    size_t i,
    const std::vector<size_t>& oldToNew,
    size_t gridSize,
    const std::vector<std::pair<int,int>>& offsets, // (dx, dy)
    bool solve_local, //以此保持和3D接口一致
    const std::vector<zombie::SamplePoint<T, DIM>>& samplePts,
    const std::vector<zombie::CachesBall<T, DIM>>& cachesBalls,
    const std::vector<size_t>& point_to_ball_indices,
    pcg32& sampler,
    const zombie::PDE<T, DIM>& pde,
    std::vector<std::vector<zombie::PointData<T, DIM>>>& solution_with_gradient,
    std::vector<std::vector<zombie::PointData<T, DIM>>>& solution_with_cov, 
    std::vector<std::vector<std::vector<zombie::PointData<T, DIM>>>>& cov)
{
    if (oldToNew[i] == std::numeric_limits<size_t>::max())
        return;

    size_t row = i / gridSize;
    size_t col = i % gridSize;

    // ============ 第一步：计算每个方向的梯度和单方向协方差 ============
    for (size_t d = 0; d < offsets.size(); ++d) {
        const auto& [dx, dy] = offsets[d];
        int newRow = static_cast<int>(row) + dx;
        int newCol = static_cast<int>(col) + dy;

        // 模仿3D逻辑的 solve_local 检查 (假设 row 对应 3D 中的 x 维度)
        if (solve_local && newRow != 0) {
            solution_with_gradient[i].push_back({T(0.0), std::numeric_limits<T>::infinity(), 0});
            solution_with_cov[i].push_back({T(0.0), std::numeric_limits<T>::infinity(), 0});
            continue;
        }

        if (newRow < 0 || newRow >= static_cast<int>(gridSize) ||
            newCol < 0 || newCol >= static_cast<int>(gridSize)) {
            solution_with_gradient[i].push_back({T(0.0), std::numeric_limits<T>::infinity(), 0});
            solution_with_cov[i].push_back({T(0.0), std::numeric_limits<T>::infinity(), 0});
            continue;
        }

        size_t j = static_cast<size_t>(newRow) * gridSize + newCol;
        if (oldToNew[j] == std::numeric_limits<size_t>::max()) {
            solution_with_gradient[i].push_back({T(0.0), std::numeric_limits<T>::infinity(), 0});
            solution_with_cov[i].push_back({T(0.0), std::numeric_limits<T>::infinity(), 0});
            continue;
        }

        // ===== 核心计算逻辑 (复用 3D Enhanced 版本) =====
        bool iSatisfies = (samplePts[i].estimationQuantity != zombie::EstimationQuantity::Skip);
        bool jSatisfies = (samplePts[j].estimationQuantity != zombie::EstimationQuantity::Skip);

        if (iSatisfies && jSatisfies) {
            T diffMean = T(0.0);
            T diffM2   = T(0.0);
            T JMean    = T(0.0);
            T JM2      = T(0.0);
            T iMean    = T(0.0);
            T iM2      = T(0.0);
            T cov_i_diff_M2 = T(0); 
            int point_count = 0;
            // int point_count2 = 0; // 如果需要启用 computeContributionDifferencesWithCov

            size_t k_i = point_to_ball_indices[i];
            if (cachesBalls[k_i].satisfyBallCondition(samplePts[j])) {
                computeContributionDifferencesEnhanced<T, DIM>(cachesBalls[k_i], samplePts[i].pt, samplePts[j].pt,
                    diffMean, diffM2, JMean, JM2, iMean, iM2, point_count, i, j, sampler, pde);
                
                // 如果需要单独计算协方差函数，可以取消注释
                // computeContributionDifferencesWithCov<T, DIM>(...);
            }

            if (point_count > 1) {
                T diffVariance = diffM2 / (point_count - 1);
                T JVariance = JM2 / (point_count - 1);
                solution_with_gradient[i].push_back({diffMean, diffVariance, point_count});

                // 计算协方差: Cov(X, Y) = (Var(X+Y) - Var(X) - Var(Y)) / 2 
                // 这里对应逻辑可能是推导 Cov(u_i, u_j - u_i)
                T cov_val = (JVariance - diffVariance - samplePts[i].statistics.getEstimatedSolutionVariance()) / 2;
                
                if(std::isinf(JVariance) || std::isinf(cov_val)){
                    std::cout << "inf covariance detected in 2D!" << std::endl;
                }

                solution_with_cov[i].push_back({0, cov_val, point_count}); // mean 设为 0，只存方差/协方差
            } else {
                // 样本不足时的回退逻辑
                diffMean = -samplePts[i].statistics.getEstimatedSolution() + samplePts[j].statistics.getEstimatedSolution();
                T diffVariance = samplePts[i].statistics.getEstimatedSolutionVariance() + samplePts[j].statistics.getEstimatedSolutionVariance();
                int pc = samplePts[i].statistics.getSolutionEstimateCount();
                
                solution_with_gradient[i].push_back({diffMean, diffVariance, pc});
                solution_with_cov[i].push_back({T(0.0), std::numeric_limits<T>::infinity(), 0});
            }
        } else {
            solution_with_gradient[i].push_back({T(0.0), std::numeric_limits<T>::infinity(), 0});
            solution_with_cov[i].push_back({T(0.0), std::numeric_limits<T>::infinity(), 0});
        }
    }

    // ============ 第二步：计算不同方向之间的交叉协方差 ============
    const size_t nOffsets = offsets.size();
    // 初始化 cov[i] 大小
    cov[i].assign(nOffsets, std::vector<zombie::PointData<T, DIM>>(nOffsets, {T(0), std::numeric_limits<T>::infinity(), 0}));

    size_t ball_idx = point_to_ball_indices[i];

    for (size_t d1 = 0; d1 < nOffsets; ++d1) {
        for (size_t d2 = d1 + 1; d2 < nOffsets; ++d2) {
            
            // 如果任一方向无效，则协方差无限大
            if (solution_with_cov[i][d1].count == 0 ||
                solution_with_cov[i][d2].count == 0) {
                cov[i][d1][d2].variance = std::numeric_limits<T>::infinity();
                cov[i][d2][d1].variance = std::numeric_limits<T>::infinity();
                continue;
            }

            // 计算邻居 j (对应 d1) 和 k (对应 d2)
            const auto& [dx1, dy1] = offsets[d1];
            const auto& [dx2, dy2] = offsets[d2];

            int nr1 = static_cast<int>(row) + dx1; int nc1 = static_cast<int>(col) + dy1;
            int nr2 = static_cast<int>(row) + dx2; int nc2 = static_cast<int>(col) + dy2;

            // 边界检查
            if (nr1 < 0 || nr1 >= static_cast<int>(gridSize) || nc1 < 0 || nc1 >= static_cast<int>(gridSize) ||
                nr2 < 0 || nr2 >= static_cast<int>(gridSize) || nc2 < 0 || nc2 >= static_cast<int>(gridSize)) {
                cov[i][d1][d2].variance = std::numeric_limits<T>::infinity();
                cov[i][d2][d1].variance = std::numeric_limits<T>::infinity();
                continue;
            }

            size_t j = static_cast<size_t>(nr1) * gridSize + nc1;
            size_t k = static_cast<size_t>(nr2) * gridSize + nc2;

            if (oldToNew[j] == std::numeric_limits<size_t>::max() ||
                oldToNew[k] == std::numeric_limits<size_t>::max()) {
                cov[i][d1][d2].variance = std::numeric_limits<T>::infinity();
                cov[i][d2][d1].variance = std::numeric_limits<T>::infinity();
                continue;
            }

            // 取出之前算好的两个方向的差值均值
            T mean_d1 = solution_with_gradient[i][d1].solution;   // E[Δu_{ij}]
            T mean_d2 = solution_with_gradient[i][d2].solution;   // E[Δu_{ik}]
            
            T cross_M2 = T(0);
            int sample_count = 0;

            if (cachesBalls[ball_idx].satisfyBallCondition(samplePts[i])) {
                computeCrossCovarianceBetweenTwoDifferences<T, DIM>(
                    cachesBalls[ball_idx],
                    samplePts[i].pt,
                    samplePts[j].pt,
                    samplePts[k].pt,
                    mean_d1,
                    mean_d2,
                    cross_M2,
                    sample_count,
                    i, j, k,
                    sampler,
                    pde
                );
            }

            T cross_cov_val = (sample_count > 1) ? (cross_M2 / (sample_count - 1)) : T(0);

            // 错误检查逻辑 (保持与 3D 版本一致)
            if(solution_with_gradient[i][d1].variance == 0 || solution_with_gradient[i][d2].variance == 0){
                if(cross_cov_val != 0){
                    std::cout << "cross covariance non-zero when one variance is zero (2D)!" << std::endl;
                    std::cout << cross_cov_val << " " << solution_with_gradient[i][d1].variance << " " << solution_with_gradient[i][d2].variance << std::endl;
                }
            }

            cov[i][d1][d2] = {T(0), cross_cov_val, sample_count};
            // 矩阵是对称的，虽然这里只填了上三角，但通常只需计算一次即可
        }
    }
}

// ============ 3D 专用处理函数 ============
template<typename T, size_t DIM>
void processPoint3DEnhanced(
    size_t i,
    const std::vector<size_t>& oldToNew,
    size_t gridRes,
    std::vector<std::array<int,3>>& dynamic_offsets,  // (dz, dy,  dx)
    bool solve_local,
    const std::vector<zombie::SamplePoint<T, DIM>>& samplePts,
    const std::vector<zombie::CachesBall<T, DIM>>& cachesBalls,
    const std::vector<size_t>& point_to_ball_indices,
    pcg32& sampler,
    const zombie::PDE<T, DIM>& pde,
    std::vector<std::vector<zombie::PointData<T, DIM>>>& solution_with_gradient,
std::vector<std::vector<zombie::PointData<T, DIM>>>& solution_with_cov, std::vector<std::vector<std::vector<zombie::PointData<T, DIM>>>>& cov)
{
    if (oldToNew[i] == std::numeric_limits<size_t>::max())
        return;

    size_t z = i % gridRes;
    size_t y = (i / gridRes) % gridRes;
    size_t x = i / (gridRes * gridRes);

    for (size_t d = 0; d < dynamic_offsets.size(); ++d) {
        const auto& [dz, dy, dx] = dynamic_offsets[d];
        int newZ = static_cast<int>(z) + dz;
        int newY = static_cast<int>(y) + dy;
        int newX = static_cast<int>(x) + dx;

        if (solve_local && newX != 0) {
            solution_with_gradient[i].push_back({T(0.0), std::numeric_limits<T>::infinity(), 0});
            solution_with_cov[i].push_back({T(0.0), std::numeric_limits<T>::infinity(), 0});
            continue;
        }

        if (newZ < 0 || newZ >= static_cast<int>(gridRes) ||
            newY < 0 || newY >= static_cast<int>(gridRes) ||
            newX < 0 || newX >= static_cast<int>(gridRes)) {
            solution_with_gradient[i].push_back({T(0.0), std::numeric_limits<T>::infinity(), 0});
            solution_with_cov[i].push_back({T(0.0), std::numeric_limits<T>::infinity(), 0});
            continue;
        }

        size_t j = (static_cast<size_t>(newX) * gridRes + newY) * gridRes + newZ;
        if (oldToNew[j] == std::numeric_limits<size_t>::max()) {
            solution_with_gradient[i].push_back({T(0.0), std::numeric_limits<T>::infinity(), 0});
            solution_with_cov[i].push_back({T(0.0), std::numeric_limits<T>::infinity(), 0});
            continue;
        }

        // ===== 完全相同的核心逻辑（和上面一模一样）=====
        bool iSatisfies = (samplePts[i].estimationQuantity != zombie::EstimationQuantity::Skip);
        bool jSatisfies = (samplePts[j].estimationQuantity != zombie::EstimationQuantity::Skip);

        if (iSatisfies && jSatisfies) {
            T diffMean = T(0.0);
            T diffM2   = T(0.0);
            T JMean = T(0.0);
            T JM2   = T(0.0);
            T iMean = T(0.0);
            T iM2   = T(0.0);
            T cov_i_diff_M2 = T(0);  // 关键新增
            int point_count = 0;
            int point_count2 = 0;
            size_t k_i = point_to_ball_indices[i];
            if (cachesBalls[k_i].satisfyBallCondition(samplePts[j])) {
                computeContributionDifferencesEnhanced<T, DIM>(cachesBalls[k_i], samplePts[i].pt, samplePts[j].pt,
                    diffMean, diffM2, JMean, JM2,iMean, iM2, point_count, i, j, sampler, pde);

                // computeContributionDifferencesWithCov<T, DIM>(
                //     cachesBalls[k_i], samplePts[i].pt, samplePts[j].pt,
                //     diffMean, diffM2,
                //     samplePts[i].statistics.getEstimatedSolution(), iM2,
                //     cov_i_diff_M2,
                //     point_count2, i, j, sampler, pde
                // );
            }

            if (point_count > 1) {
                T diffVariance = diffM2 / (point_count - 1);
                T JVariance = JM2 / (point_count - 1);
                solution_with_gradient[i].push_back({diffMean, diffVariance, point_count});

                T cov = (JVariance - diffVariance - samplePts[i].statistics.getEstimatedSolutionVariance()) / 2;
                if(std::isinf(JVariance) || std::isinf(cov)){
                    std::cout << "inf covariance detected!" << std::endl;
                    std::cout << "JVariance: " << JVariance << std::endl;
                }

                solution_with_cov[i].push_back({0, cov, point_count});
            } else {
                diffMean = -samplePts[i].statistics.getEstimatedSolution() + samplePts[j].statistics.getEstimatedSolution();
                T diffVariance = samplePts[i].statistics.getEstimatedSolutionVariance() + samplePts[j].statistics.getEstimatedSolutionVariance();
                int point_count = samplePts[i].statistics.getSolutionEstimateCount();
                solution_with_gradient[i].push_back({diffMean, diffVariance, point_count});
                //solution_with_gradient[i].push_back({T(0.0), std::numeric_limits<T>::infinity(), 0});
                solution_with_cov[i].push_back({T(0.0), std::numeric_limits<T>::infinity(), 0});
            }
        } else {
            solution_with_gradient[i].push_back({T(0.0), std::numeric_limits<T>::infinity(), 0});
            solution_with_cov[i].push_back({T(0.0), std::numeric_limits<T>::infinity(), 0});
        }
    }

    // ============ 计算不同方向之间的交叉协方差（最优方式）============
    const size_t nOffsets = dynamic_offsets.size();
    cov[i].assign(nOffsets, std::vector<zombie::PointData<T, DIM>>(nOffsets, {T(0), std::numeric_limits<T>::infinity(), 0}));

    size_t ball_idx = point_to_ball_indices[i];

    for (size_t d1 = 0; d1 < nOffsets; ++d1) {
        for (size_t d2 = d1 + 1; d2 < nOffsets; ++d2) {

            if (solution_with_cov[i][d1].count == 0 ||
                solution_with_cov[i][d2].count == 0) {
                cov[i][d1][d2].variance = std::numeric_limits<T>::infinity();
                cov[i][d2][d1].variance = std::numeric_limits<T>::infinity();
                continue;
            }

            // 计算 j 和 k
            const auto& [dz1, dy1, dx1] = dynamic_offsets[d1];
            const auto& [dz2, dy2, dx2] = dynamic_offsets[d2];

            int nz1 = static_cast<int>(z) + dz1; int ny1 = static_cast<int>(y) + dy1; int nx1 = static_cast<int>(x) + dx1;
            int nz2 = static_cast<int>(z) + dz2; int ny2 = static_cast<int>(y) + dy2; int nx2 = static_cast<int>(x) + dx2;

            if (nz1 < 0 || nz1 >= static_cast<int>(gridRes) || ny1 < 0 || ny1 >= static_cast<int>(gridRes) || nx1 < 0 || nx1 >= static_cast<int>(gridRes) ||
                nz2 < 0 || nz2 >= static_cast<int>(gridRes) || ny2 < 0 || ny2 >= static_cast<int>(gridRes) || nx2 < 0 || nx2 >= static_cast<int>(gridRes)) {
                cov[i][d1][d2].variance = std::numeric_limits<T>::infinity();
                cov[i][d2][d1].variance = std::numeric_limits<T>::infinity();
                continue;
            }

            size_t j = (static_cast<size_t>(nx1) * gridRes + ny1) * gridRes + nz1;
            size_t k = (static_cast<size_t>(nx2) * gridRes + ny2) * gridRes + nz2;

            if (oldToNew[j] == std::numeric_limits<size_t>::max() ||
                oldToNew[k] == std::numeric_limits<size_t>::max()) {
                cov[i][d1][d2].variance = std::numeric_limits<T>::infinity();
                cov[i][d2][d1].variance = std::numeric_limits<T>::infinity();
                continue;
            }

            // 取出之前算好的两个方向的差值均值
            T mean_d1 = solution_with_gradient[i][d1].solution;   // 这是 E[Δu_{ij}]
            T mean_d2 = solution_with_gradient[i][d2].solution;   // 这是 E[Δu_{ik}]
            int count_d1 = solution_with_gradient[i][d1].count;

            T cross_M2 = T(0);
            int sample_count = 0;

            if (cachesBalls[ball_idx].satisfyBallCondition(samplePts[i])) {
                computeCrossCovarianceBetweenTwoDifferences<T, DIM>(
                    cachesBalls[ball_idx],
                    samplePts[i].pt,
                    samplePts[j].pt,
                    samplePts[k].pt,
                    mean_d1,
                    mean_d2,
                    cross_M2,
                    sample_count,
                    i, j, k,
                    sampler,
                    pde
                );
            }

            T cross_cov = (sample_count > 1) ? (cross_M2 / (sample_count - 1)) : T(0);
            // if(solution_with_gradient[i][d1].variance < 1e-6 && solution_with_gradient[i][d2].variance < 1e-6 && solution_with_gradient[i][d2].variance != 0){
            //     std::cout << cross_cov  << " " << solution_with_gradient[i][d1].variance << " " << solution_with_gradient[i][d2].variance << std::endl;
            // }

            // if(abs(abs(cross_cov) - std::sqrt(solution_with_gradient[i][d1].variance * solution_with_gradient[i][d2].variance)) > 1e-8){
            //     std::cout << "test" << std::endl;
            //     std::cout << "Expected max: " << std::sqrt(solution_with_gradient[i][d1].variance * solution_with_gradient[i][d2].variance) << std::endl;
            //     std::cout << cross_cov  << " " << solution_with_gradient[i][d1].variance << " " << solution_with_gradient[i][d2].variance << std::endl;
            // }

            if(solution_with_gradient[i][d1].variance == 0 || solution_with_gradient[i][d2].variance == 0){
                if(cross_cov != 0){
                    std::cout << "cross covariance non-zero when one variance is zero!" << std::endl;
                    std::cout << cross_cov  << " " << solution_with_gradient[i][d1].variance << " " << solution_with_gradient[i][d2].variance << std::endl;
                }
            }

            // if(cross_cov < -1e-4 + std::sqrt(solution_with_gradient[i][d1].variance * solution_with_gradient[i][d2].variance)){
            //     std::cout << "cross covariance larger than expected!" << std::endl;
            //     std::cout << "Expected max: " << std::sqrt(solution_with_gradient[i][d1].variance * solution_with_gradient[i][d2].variance) << std::endl;
            //     std::cout << cross_cov  << " " << solution_with_gradient[i][d1].variance << " " << solution_with_gradient[i][d2].variance << std::endl;
            // }
            // if(abs(cross_cov / (std::sqrt(solution_with_gradient[i][d1].variance * solution_with_gradient[i][d2].variance))) > 0.99){
            //     std::cout << cross_cov / (std::sqrt(solution_with_gradient[i][d1].variance * solution_with_gradient[i][d2].variance)) << std::endl;
            // }
            
            cov[i][d1][d2] = {T(0), cross_cov, sample_count};
        }
    }
}

using Offset = std::array<int, 3>;
using OffsetsList = std::vector<Offset>;

OffsetsList generate_dynamic_offsets(int radius) {
    OffsetsList offsets;
    std::vector<int> range = {-2, -1, 0, 1, 2};
    // 范围 [-3, -2, -1, 0]
    if(radius == 1){
        range = {-1, 0, 1};
    }else if(radius == 2){
        range = {-2, -1, 0, 1, 2};
    }else if(radius ==3){
        range = {-3, -2, -1, 0, 1, 2, 3};
    }
    

    for (int dx : range) {
        for (int dy : range) {
            for (int dz : range) {
                if(dx < 0 || (dx == 0 && dy < 0) || (dx == 0 && dy == 0 && dz < 0)){
                    offsets.push_back({dz, dy, dx});
                }
            }
        }
    }
    return offsets;
}

OffsetsList generate_dynamic_offsets_plane(int radius, std::string plane) {
    OffsetsList offsets;
    std::vector<int> range = {-2, -1, 0, 1, 2};
    // 范围 [-3, -2, -1, 0]
    if(radius == 1){
        range = {-1, 0, 1};
    }else if(radius == 2){
        range = {-2, -1, 0, 1, 2};
    }else if(radius ==3){
        range = {-3, -2, -1, 0, 1, 2, 3};
    }
    

    for (int dx : range) {
        for (int dy : range) {
            for (int dz : range) {
                if(plane == "xy" && dz != 0){
                    continue;
                }
                if(plane == "xz" && dy != 0){
                    continue;
                }
                if(plane == "yz" && dx != 0){
                    continue;
                }
                if(dx < 0 || (dx == 0 && dy < 0) || (dx == 0 && dy == 0 && dz < 0)){
                    offsets.push_back({dz, dy, dx});
                }
            }
        }
    }
    return offsets;
}


template <typename T, size_t DIM>
std::pair<std::vector<zombie::PointData<T, DIM>>, std::vector<zombie::Edge<T>>>
computeValidSolutionAndEdges(
    const std::vector<zombie::SamplePoint<T, DIM>>& samplePts,
    const std::vector<zombie::CachesBall<T, DIM>>& cachesBalls,
    const zombie::PDE<T, DIM>& pde,
    size_t gridSize,
    bool solve_local,
    const std::string& solve_slice = "none",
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
    std::cout << cachesBalls.size() << std::endl;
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
    std::vector<std::array<int, 3>> offsets3d = {
        {-1,0,0},{1,0,0},{0,-1,0},{0,1,0},{0,0,-1},{0,0,1}
    };

    // if(neighbors_radius == 1){
    //     offsets3d = {
    //         {-1, 0, 0}, {0, -1, 0}, {0, 0, -1}, {-1, -1, 0}, {-1, 0, -1}, {0, -1, -1},
    //         {-1, 1, 0}, {-1, 0, 1}, {-1, 1, 1}, {0, -1, -1}, {0, -1, 1}, {-1,-1,-1}, {-1,-1,1}
    //     };
    // }else if(neighbors_radius == 2){
    //     offsets3d = generate_dynamic_offsets();
    // }
    std::cout << "Using neighbors radius: " << neighbors_radius << std::endl;
    if(neighbors_radius != 0){
        offsets3d = generate_dynamic_offsets(neighbors_radius);
    }
    


    // offsets3d = 
    if(solve_slice == "xy"){        
        offsets3d = {
            {0, -1, 0}, {0, 0, -1},
            {0, -1, -1},
         {0, -1, 1},
        };
        
    }else if(solve_slice == "xz"){
        offsets3d = {
            {-1, 0, 0}, {0, 0, -1}, {-1, 0, -1},
         {-1, 0, 1},
        };
    }else if(solve_slice == "yz"){
        offsets3d = {
            {-1, 0, 0}, {0, -1, 0}, {-1, -1, 0},
         {-1, 1, 0},
        };
    }

    if(neighbors_radius != 0){
        offsets3d = generate_dynamic_offsets_plane(neighbors_radius, solve_slice);
    }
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
        } else {
            processPoint3D<T, DIM>(i, oldToNew, gridSize, offsets3d, solve_local,
                                samplePts, cachesBalls, point_to_ball,
                                local_rng, pde, solution_with_gradient, solve_slice);
        }

        // // 你原来的进度报告方式（按块报告）
        // if (useMultithreading) {
        //     int tid = tbb::this_task_arena::current_thread_index();
        //     reportProgress(static_cast<int>(range.end() - range.begin()), tid);
        // }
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
    } else {
        smooth_valid_solution_3d(gridSize, valid_solution, oldToNew, N, offsets3d, solve_local, solve_slice, smooth_radius);
        print("Step 4a: Smoothing", t4);
        smooth_edges_3d(gridSize, solution_with_gradient, oldToNew, N, offsets3d, solve_local, solve_slice, smooth_radius);
    }
    print("Step 4b: Smoothing", t4);

    // Step 5: 提取 edges
    auto t5 = high_resolution_clock::now();
    std::vector<zombie::Edge<T>> edges;
    edges.reserve(N * 8);

    if constexpr (DIM == 2) {
        extract_edges_2d<T>(gridSize, solution_with_gradient, oldToNew, N, offsets2d, edges);
    } else {
        extract_edges_3d<T>(gridSize, solution_with_gradient, oldToNew, N, offsets3d, edges, solve_local, solve_slice);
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

template <typename T, size_t DIM>
std::pair<std::vector<zombie::PointData<T, DIM>>, std::vector<zombie::Edge<T>>>
computeValidSolutionAndEdgesIrregular(
    const std::vector<zombie::SamplePoint<T, DIM>>& samplePts,
    const std::vector<zombie::CachesBall<T, DIM>>& cachesBalls,
    const zombie::PDE<T, DIM>& pde,
    size_t gridSize,
    bool solve_local,
    std::vector<std::vector<int>> neighbors, 
    const std::string& solve_slice = "none",
    bool debug = true,
    bool useMultithreading = true,
    int neighbors_radius = 0, int smooth_radius = 0)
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

    
    ProgressBar pb(samplePts.size());
    std::function<void(int, int)> reportProgress = getReportProgressCallback(pb);

    pcg32 rng(duration_cast<nanoseconds>(high_resolution_clock::now().time_since_epoch()).count());
    auto process_task = [&](size_t i, const tbb::blocked_range<size_t>& range) {
        pcg32 local_rng = rng;
        local_rng.advance(i * 12345ULL);

        
            processPoint3DIrregular<T, DIM>(i, oldToNew, gridSize, solve_local,
                                samplePts, cachesBalls, point_to_ball,
                                local_rng, pde, solution_with_gradient, neighbors);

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
        std::cout << "error, not implemented" << std::endl;
    } else {
        smooth_valid_solution_3d_irregular(gridSize, valid_solution, oldToNew, N, neighbors, samplePts, solve_local, smooth_radius);
        print("Step 4a: Smoothing", t4);
        //smooth_edges_3d(gridSize, solution_with_gradient, oldToNew, N, offsets3d, solve_local, solve_slice, smooth_radius);
    }
    print("Step 4b: Smoothing", t4);

    // Step 5: 提取 edges
    auto t5 = high_resolution_clock::now();
    std::vector<zombie::Edge<T>> edges;
    edges.reserve(N * 8);

    if constexpr (DIM == 2) {
        std::cout << "error, not implemented" << std::endl;
    } else {
        extract_edges_3d_irregular<T>(gridSize, solution_with_gradient, oldToNew, N, neighbors, edges, solve_local );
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

template <typename T, size_t DIM>
std::pair<std::vector<zombie::PointData<T, DIM>>, std::vector<zombie::Edge<T>>>
computeValidSolutionAndEdgesSimple(
    const std::vector<zombie::SamplePoint<T, DIM>>& samplePts,
    const std::vector<zombie::CachesBall<T, DIM>>& cachesBalls,
    const zombie::PDE<T, DIM>& pde,
    size_t gridSize,
    bool solve_local,
    const std::string& solve_slice = "none",
    bool debug = true,
    bool useMultithreading = true,
    int neighbors_radius = 0)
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
    std::vector<std::array<int, 3>> offsets3d = {
        {-1,0,0},{1,0,0},{0,-1,0},{0,1,0},{0,0,-1},{0,0,1}
    };

    // if(neighbors_radius == 1){
    //     offsets3d = {
    //         {-1, 0, 0}, {0, -1, 0}, {0, 0, -1}, {-1, -1, 0}, {-1, 0, -1}, {0, -1, -1},
    //         {-1, 1, 0}, {-1, 0, 1}, {-1, 1, 1}, {0, -1, -1}, {0, -1, 1}, {-1,-1,-1}, {-1,-1,1}
    //     };
    // }else if(neighbors_radius == 2){
    //     offsets3d = generate_dynamic_offsets();
    // }
    std::cout << "Using neighbors radius: " << neighbors_radius << std::endl;
    if(neighbors_radius != 0){
        offsets3d = generate_dynamic_offsets(neighbors_radius);
    }
    


    // offsets3d = 
    if(solve_slice == "xy"){        
        offsets3d = {
            {0, -1, 0}, {0, 0, -1},
            {0, -1, -1},
         {0, -1, 1},
        };
        
    }else if(solve_slice == "xz"){
        offsets3d = {
            {-1, 0, 0}, {0, 0, -1}, {-1, 0, -1},
         {-1, 0, 1},
        };
    }else if(solve_slice == "yz"){
        offsets3d = {
            {-1, 0, 0}, {0, -1, 0}, {-1, -1, 0},
         {-1, 1, 0},
        };
    }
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
        } else {
            processPoint3D<T, DIM>(i, oldToNew, gridSize, offsets3d, solve_local,
                                samplePts, cachesBalls, point_to_ball,
                                local_rng, pde, solution_with_gradient, solve_slice);
        }

        // 你原来的进度报告方式（按块报告）
        if (useMultithreading) {
            int tid = tbb::this_task_arena::current_thread_index();
            reportProgress(static_cast<int>(range.end() - range.begin()), tid);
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

    // // Step 4: 平滑
    // auto t4 = high_resolution_clock::now();
    // if constexpr (DIM == 2) {
    //     smooth_valid_solution(gridSize, valid_solution, oldToNew, N, offsets2d);
    //     smooth_edges(gridSize, solution_with_gradient, oldToNew, N, offsets2d);
    // } else {
    //     smooth_valid_solution_3d(gridSize, valid_solution, oldToNew, N, offsets3d, solve_local, solve_slice);
    //     print("Step 4a: Smoothing", t4);
    //     smooth_edges_3d(gridSize, solution_with_gradient, oldToNew, N, offsets3d, solve_local, solve_slice);
    // }
    // print("Step 4b: Smoothing", t4);

    // Step 5: 提取 edges
    auto t5 = high_resolution_clock::now();
    std::vector<zombie::Edge<T>> edges;
    edges.reserve(N * 8);

    if constexpr (DIM == 2) {
        extract_edges_2d<T>(gridSize, solution_with_gradient, oldToNew, N, offsets2d, edges);
    } else {
        extract_edges_3d<T>(gridSize, solution_with_gradient, oldToNew, N, offsets3d, edges, solve_local, solve_slice);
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
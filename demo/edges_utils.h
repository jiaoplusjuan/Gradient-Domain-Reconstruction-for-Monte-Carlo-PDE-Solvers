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
    constexpr T sigma2 = T(2.0);  // 2 * sigma^2，避免每次计算
    const size_t GS = gridSize;
    const size_t total = GS * GS;

    // 扁平化存储 + 连续内存（TBB 最爱）
    int offsets_size = offsets.size();
    std::vector<T> default_raw_vec(offsets_size, std::numeric_limits<T>::signaling_NaN());
    std::vector<T> default_smooth_vec(offsets_size, T(0));

    // 2. 使用 std::vector<std::vector<T>> 构造函数
    std::vector<std::vector<T>> raw_vars(total, default_raw_vec);
    std::vector<std::vector<T>> smoothed(total, default_smooth_vec);

    // Step 1: 填充原始数据（单线程快，不并行也行）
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


// template <typename T, size_t DIM>
// void smooth_edges_3d(size_t gridRes, 
//                     std::vector<std::vector<zombie::PointData<T, DIM>>>& solution_with_gradient, 
//                     std::vector<size_t> oldToNew, 
//                     const size_t N, 
//                     const std::vector<std::array<int, 3>>& offsets, bool solve_local, const std::string& solve_slice = "none", const int radius = 3) {
//     // Gaussian kernel function
//     auto gaussian_kernel = [](T dist, T sigma = 1.0) -> T {
//         return std::exp(-dist * dist / (2 * sigma * sigma));
//     };
//       // Smoothing radius
//     const T sigma = 1.0;   // Gaussian kernel parameter

//     // Create 3D map for diff_var_maps with 8 channels
//     std::vector<std::vector<std::vector<std::vector<T>>>> diff_var_maps(offsets.size(), 
//         std::vector<std::vector<std::vector<T>>>(gridRes, 
//             std::vector<std::vector<T>>(gridRes, std::vector<T>(gridRes, std::numeric_limits<T>::quiet_NaN()))));

//     // Initialize diff_var_maps with correct indexing
//     for (size_t i = 0; i < N; ++i) {
//         if (oldToNew[i] == std::numeric_limits<size_t>::max()) continue;
//         size_t x = i / (gridRes * gridRes);  // x
//         size_t y = (i / gridRes) % gridRes;  // y
//         size_t z = i % gridRes;              // z
//         if(solve_slice == "xy"){
//             x = i / gridRes;
//             y = i % gridRes;
//             z = 0;
//         }
//         else if(solve_slice == "xz"){
//             x = i / (gridRes);
//             y = 0;
//             z = i % gridRes;
//         }
//         else if(solve_slice == "yz"){
//             x = 0;
//             y = i / (gridRes);
//             z = i % gridRes;
//         }
//         for (size_t d = 0; d < offsets.size(); ++d) {
//             if (solution_with_gradient[i].size() > d && solution_with_gradient[i][d].count > 0) {
//                 diff_var_maps[d][z][y][x] = solution_with_gradient[i][d].variance;
//             }
//         }
//     }

//     // Smooth diff_var_maps
//     std::vector<std::vector<std::vector<std::vector<T>>>> hat_diff_var_maps(offsets.size(), 
//         std::vector<std::vector<std::vector<T>>>(gridRes, 
//             std::vector<std::vector<T>>(gridRes, std::vector<T>(gridRes, std::numeric_limits<T>::quiet_NaN()))));
    
//     // TBB parallelization for smoothing
//     tbb::parallel_for(tbb::blocked_range<size_t>(0, offsets.size()), [&](const tbb::blocked_range<size_t>& r) {
//         for (size_t d = r.begin(); d < r.end(); ++d) {
//             const auto& [dz, dy, dx] = offsets[d]; // 3D offset
//             for (size_t z = 0; z < gridRes; ++z) {
//                 for (size_t y = 0; y < gridRes; ++y) {
//                     for (size_t x = 0; x < gridRes; ++x) {
//                         if (std::isnan(diff_var_maps[d][z][y][x])) continue;
//                         T sum_val = 0.0;
//                         T sum_w = 0.0;
//                         for (int dz_offset = -radius; dz_offset <= radius; ++dz_offset) {
//                             for (int dy_offset = -radius; dy_offset <= radius; ++dy_offset) {
//                                 for (int dx_offset = -radius; dx_offset <= radius; ++dx_offset) {
//                                     int nz = z + dz_offset;
//                                     int ny = y + dy_offset;
//                                     int nx = x + dx_offset;
//                                     int qz = nz + dz;
//                                     int qy = ny + dy;
//                                     int qx = nx + dx;
//                                     if(solve_slice == "xy" && qz != 0){
//                                         continue;
//                                     }else if(solve_slice == "xz" && qy != 0){
//                                         continue;
//                                     }else if(solve_slice == "yz" && qx != 0){
//                                         continue;
//                                     }
//                                     if (solve_local && qx != 0) {
//                                         continue;
//                                     } else if (nz >= 0 && nz < (int)gridRes && ny >= 0 && ny < (int)gridRes && nx >= 0 && nx < (int)gridRes &&
//                                         qz >= 0 && qz < (int)gridRes && qy >= 0 && qy < (int)gridRes && qx >= 0 && qx < (int)gridRes &&
//                                         !std::isnan(diff_var_maps[d][nz][ny][nx])) {
//                                         T dist = std::sqrt(static_cast<T>(dz_offset * dz_offset + dy_offset * dy_offset + dx_offset * dx_offset));
//                                         T wgt = gaussian_kernel(dist, sigma);
//                                         sum_val += wgt * diff_var_maps[d][nz][ny][nx];
//                                         sum_w += wgt;
//                                     }
//                                 }
//                             }
//                         }
//                         if(sum_w > 0){
//                             T tmp = sum_val / sum_w;
//                             hat_diff_var_maps[d][z][y][x] = tmp;
//                             //hat_diff_var_maps[d][z][y][x] = tmp + std::abs(diff_var_maps[d][z][y][x] - tmp) * T(1.0);
//                         }else{
//                             hat_diff_var_maps[d][z][y][x] = diff_var_maps[d][z][y][x];
//                         }
//                         //hat_diff_var_maps[d][z][y][x] = (sum_w > 0) ? sum_val / sum_w : diff_var_maps[d][z][y][x];
//                     }
//                 }
//             }
//         }
//     });

//     // Update solution_with_gradient with smoothed variances
//     for (size_t i = 0; i < N; ++i) {
//         if (oldToNew[i] == std::numeric_limits<size_t>::max()) continue;
//         size_t x = i / (gridRes * gridRes);  // x
//         size_t y = (i / gridRes) % gridRes;  // y
//         size_t z = i % gridRes;              // z
//         if(solve_slice == "xy"){
//             x = i / gridRes;
//             y = i % gridRes;
//             z = 0;
//         }
//         else if(solve_slice == "xz"){
//             x = i / (gridRes);
//             y = 0;
//             z = i % gridRes;
//         }
//         else if(solve_slice == "yz"){
//             x = 0;
//             y = i / (gridRes);
//             z = i % gridRes;
//         }
//         for (size_t d = 0; d < offsets.size(); ++d) {  // Use offsets.size() instead of 8
//             if (solution_with_gradient[i].size() > d && !std::isnan(hat_diff_var_maps[d][z][y][x])) {
//                 solution_with_gradient[i][d].variance = hat_diff_var_maps[d][z][y][x];
//             }
//         }
//     }
// }

// template <typename T, size_t DIM>
// void smooth_edges_3d(size_t gridRes, 
//                      std::vector<std::vector<zombie::PointData<T, DIM>>>& solution_with_gradient, 
//                      std::vector<size_t> oldToNew, 
//                      const size_t N, 
//                      const std::vector<std::array<int, 3>>& offsets, 
//                      bool solve_local, 
//                      const std::string& solve_slice = "none", 
//                      const int radius = 0) {
//     std::cout << "Smoothing radius: " << radius << std::endl;
//     // Gaussian kernel function
//     auto gaussian_kernel = [](T dist, T sigma = 1.0) -> T {
//         return std::exp(-dist * dist / (2 * sigma * sigma));
//     };
//     // Smoothing radius
//     const T sigma = 1.0;

//     // // Create 3D map for diff_var_maps with channels for each offset
//     // // 原始结构不变: diff_var_maps[d][z][y][x]
//     // std::vector<std::vector<std::vector<std::vector<T>>>> diff_var_maps(offsets.size(), 
//     //     std::vector<std::vector<std::vector<T>>>(gridRes, 
//     //         std::vector<std::vector<T>>(gridRes, std::vector<T>(gridRes, std::numeric_limits<T>::quiet_NaN()))));

//     // // Initialize diff_var_maps with correct indexing (此部分不变)
//     // for (size_t i = 0; i < N; ++i) {
//     //     if (oldToNew[i] == std::numeric_limits<size_t>::max()) continue;
//     //     size_t x = i / (gridRes * gridRes);
//     //     size_t y = (i / gridRes) % gridRes;
//     //     size_t z = i % gridRes;
//     //     if(solve_slice == "xy"){
//     //         x = i / gridRes;
//     //         y = i % gridRes;
//     //         z = 0;
//     //     }
//     //     else if(solve_slice == "xz"){
//     //         x = i / (gridRes);
//     //         y = 0;
//     //         z = i % gridRes;
//     //     }
//     //     else if(solve_slice == "yz"){
//     //         x = 0;
//     //         y = i / (gridRes);
//     //         z = i % gridRes;
//     //     }
//     //     for (size_t d = 0; d < offsets.size(); ++d) {
//     //         if (solution_with_gradient[i].size() > d && solution_with_gradient[i][d].count > 0) {
//     //             diff_var_maps[d][z][y][x] = solution_with_gradient[i][d].variance;
//     //         }
//     //     }
//     // }

//     // // Smooth diff_var_maps
//     // // 原始结构不变: hat_diff_var_maps[d][z][y][x]
//     // std::vector<std::vector<std::vector<std::vector<T>>>> hat_diff_var_maps(offsets.size(), 
//     //     std::vector<std::vector<std::vector<T>>>(gridRes, 
//     //         std::vector<std::vector<T>>(gridRes, std::vector<T>(gridRes, std::numeric_limits<T>::quiet_NaN()))));
    
//     // // TBB parallelization for smoothing
//     // // 核心修改: 将并行化从 offsets.size() 转移到 gridRes (z 维度)
//     // tbb::parallel_for(tbb::blocked_range<size_t>(0, gridRes), [&](const tbb::blocked_range<size_t>& r) {
//     //     // Z loop becomes the parallelized loop
//     //     for (size_t z = r.begin(); z < r.end(); ++z) {
//     //         // D loop moves inside the parallel region
//     //         for (size_t d = 0; d < offsets.size(); ++d) { 
//     //             const auto& [dz, dy, dx] = offsets[d]; // 3D offset
                
//     //             for (size_t y = 0; y < gridRes; ++y) {
//     //                 for (size_t x = 0; x < gridRes; ++x) {
//     //                     if (std::isnan(diff_var_maps[d][z][y][x])) continue;
//     //                     T sum_val = 0.0;
//     //                     T sum_w = 0.0;
                        
//     //                     // Inner smoothing window loops (unchanged)
//     //                     for (int dz_offset = -radius; dz_offset <= radius; ++dz_offset) {
//     //                         for (int dy_offset = -radius; dy_offset <= radius; ++dy_offset) {
//     //                             for (int dx_offset = -radius; dx_offset <= radius; ++dx_offset) {
//     //                                 int nz = z + dz_offset;
//     //                                 int ny = y + dy_offset;
//     //                                 int nx = x + dx_offset;
//     //                                 int qz = nz + dz;
//     //                                 int qy = ny + dy;
//     //                                 int qx = nx + dx;
                                    
//     //                                 // Slice checks (unchanged)
//     //                                 if(solve_slice == "xy" && qz != 0){
//     //                                     continue;
//     //                                 }else if(solve_slice == "xz" && qy != 0){
//     //                                     continue;
//     //                                 }else if(solve_slice == "yz" && qx != 0){
//     //                                     continue;
//     //                                 }
                                    
//     //                                 // Local check (unchanged)
//     //                                 if (solve_local && qx != 0) {
//     //                                     continue;
//     //                                 } else if (nz >= 0 && nz < (int)gridRes && ny >= 0 && ny < (int)gridRes && nx >= 0 && nx < (int)gridRes &&
//     //                                             qz >= 0 && qz < (int)gridRes && qy >= 0 && qy < (int)gridRes && qx >= 0 && qx < (int)gridRes &&
//     //                                             !std::isnan(diff_var_maps[d][nz][ny][nx])) {
                                        
//     //                                     // Gaussian kernel calculation (unchanged)
//     //                                     T dist = std::sqrt(static_cast<T>(dz_offset * dz_offset + dy_offset * dy_offset + dx_offset * dx_offset));
//     //                                     T wgt = gaussian_kernel(dist, sigma);
                                        
//     //                                     sum_val += wgt * diff_var_maps[d][nz][ny][nx];
//     //                                     sum_w += wgt;
//     //                                 }
//     //                             }
//     //                         }
//     //                     }
                        
//     //                     // Update result (unchanged)
//     //                     if(sum_w > 0){
//     //                         T tmp = sum_val / sum_w;
//     //                         hat_diff_var_maps[d][z][y][x] = tmp;
//     //                     }else{
//     //                         hat_diff_var_maps[d][z][y][x] = diff_var_maps[d][z][y][x];
//     //                     }
//     //                 }
//     //             }
//     //         }
//     //     }
//     // });

//     // // Update solution_with_gradient with smoothed variances (此部分不变)
//     // for (size_t i = 0; i < N; ++i) {
//     //     if (oldToNew[i] == std::numeric_limits<size_t>::max()) continue;
//     //     size_t x = i / (gridRes * gridRes);
//     //     size_t y = (i / gridRes) % gridRes;
//     //     size_t z = i % gridRes;
//     //     if(solve_slice == "xy"){
//     //         x = i / gridRes;
//     //         y = i % gridRes;
//     //         z = 0;
//     //     }
//     //     else if(solve_slice == "xz"){
//     //         x = i / (gridRes);
//     //         y = 0;
//     //         z = i % gridRes;
//     //     }
//     //     else if(solve_slice == "yz"){
//     //         x = 0;
//     //         y = i / (gridRes);
//     //         z = i % gridRes;
//     //     }
//     //     for (size_t d = 0; d < offsets.size(); ++d) {
//     //         if (solution_with_gradient[i].size() > d && !std::isnan(hat_diff_var_maps[d][z][y][x])) {
//     //             solution_with_gradient[i][d].variance = hat_diff_var_maps[d][z][y][x];
//     //         }
//     //     }
//     // }
// }

// template <typename T, size_t DIM>
// void smooth_edges_3d(size_t gridRes, 
//                      std::vector<std::vector<zombie::PointData<T, DIM>>>& solution_with_gradient, 
//                      std::vector<size_t> oldToNew, 
//                      const size_t N, 
//                      const std::vector<std::array<int, 3>>& offsets, 
//                      bool solve_local, 
//                      const std::string& solve_slice = "none", 
//                      const int radius = 1) {
    
//     std::cout << "Smoothing radius: " << radius << std::endl;
    
//     // Gaussian kernel function
//     auto gaussian_kernel = [](T dist, T sigma = 1.0) -> T {
//         return std::exp(-dist * dist / (2 * sigma * sigma));
//     };
    
//     const T sigma = 1.0;
//     const size_t offsets_count = offsets.size();
    
//     // 预计算常量
//     const size_t grid_sq = gridRes * gridRes;
//     const size_t grid_cube = grid_sq * gridRes;
//     const size_t grid_dim_1d = gridRes; // 对于切片模式，i 的递增步长

//     // --------------------------------------------------------
//     // 核心修改：使用拷贝构造函数创建完整的原始数据副本 (双缓冲)
//     // 避免了复杂的四维数组/向量构造，且保证线程安全地读取原始数据。
//     // --------------------------------------------------------
//     std::vector<std::vector<zombie::PointData<T, DIM>>> 
//         solution_with_gradient_original = solution_with_gradient; 
    
    
//     // // --------------------------------------------------------
//     // // TBB 平滑计算 (读取 solution_with_gradient_original, 写入 solution_with_gradient)
//     // // --------------------------------------------------------
//     // tbb::parallel_for(tbb::blocked_range<size_t>(0, gridRes), [&](const tbb::blocked_range<size_t>& r) {
//     //     for (size_t z = r.begin(); z < r.end(); ++z) {
//     //         for (size_t d = 0; d < offsets_count; ++d) { 
//     //             const auto& [dz_main, dy_main, dx_main] = offsets[d]; 
                
//     //             for (size_t y = 0; y < gridRes; ++y) {
//     //                 for (size_t x = 0; x < gridRes; ++x) {
                        
//     //                     // --- 1. 获取当前点 P 的索引 ---
//     //                     // P 的 1D 索引 (i_p) 用于访问 solution_with_gradient
//     //                     size_t i_p;
//     //                     if (solve_slice == "xy") {
//     //                         i_p = x * grid_dim_1d + y; 
//     //                     }
//     //                     else if(solve_slice == "xz"){
//     //                         i_p = x * grid_dim_1d + z; 
//     //                     }
//     //                     else if(solve_slice == "yz"){
//     //                         i_p = y * grid_dim_1d + z; 
//     //                     }
//     //                     else { // 3D case: i = x*gridRes^2 + y*gridRes + z
//     //                         i_p = x * grid_sq + y * gridRes + z;
//     //                     }

//     //                     // 检查 P 点是否有原始有效数据
//     //                     if (i_p >= N || oldToNew[i_p] == std::numeric_limits<size_t>::max() || 
//     //                         solution_with_gradient_original[i_p].size() <= d || solution_with_gradient_original[i_p][d].count == 0) {
//     //                         continue;
//     //                     }
                        
//     //                     // 从原始副本读取 P 点的方差
//     //                     // T current_variance = solution_with_gradient_original[i_p][d].variance;

//     //                     T sum_val = 0.0;
//     //                     T sum_w = 0.0;
                        
//     //                     // --- 2. 局部平滑窗口 ---
//     //                     for (int dz_offset = -radius; dz_offset <= radius; ++dz_offset) {
//     //                         for (int dy_offset = -radius; dy_offset <= radius; ++dy_offset) {
//     //                             for (int dx_offset = -radius; dx_offset <= radius; ++dx_offset) {
                                    
//     //                                 int nz = z + dz_offset; // 邻居 N 的 z 坐标
//     //                                 int ny = y + dy_offset; // 邻居 N 的 y 坐标
//     //                                 int nx = x + dx_offset; // 邻居 N 的 x 坐标

//     //                                 // 检查 N 是否在网格内
//     //                                 if (nz < 0 || nz >= (int)gridRes || ny < 0 || ny >= (int)gridRes || nx < 0 || nx >= (int)gridRes) {
//     //                                     continue;
//     //                                 }

//     //                                 // Q点（目标点）的坐标，用于 slice/local 限制检查
//     //                                 int qz = nz + dz_main;
//     //                                 int qy = ny + dy_main;
//     //                                 int qx = nx + dx_main;
                                    
//     //                                 // Slice 限制检查 (保留原有分支逻辑)
//     //                                 if(solve_slice == "xy" && qz != 0){ continue; }
//     //                                 if(solve_slice == "xz" && qy != 0){ continue; }
//     //                                 if(solve_slice == "yz" && qx != 0){ continue; }
                                    
//     //                                 // Local 限制检查 (保留原有分支逻辑)
//     //                                 if (solve_local && qx != 0) { continue; } 
                                    
//     //                                 // 检查 Q 点是否在边界内 
//     //                                 if (qz < 0 || qz >= (int)gridRes || qy < 0 || qy >= (int)gridRes || qx < 0 || qx >= (int)gridRes) { continue; }
                                    
//     //                                 // 获取邻居 N 的 1D 索引 (i_n)
//     //                                 size_t i_n;
//     //                                 if (solve_slice == "xy") {
//     //                                     i_n = nx * grid_dim_1d + ny;
//     //                                 }
//     //                                 else if(solve_slice == "xz"){
//     //                                     i_n = nx * grid_dim_1d + nz;
//     //                                 }
//     //                                 else if(solve_slice == "yz"){
//     //                                     i_n = ny * grid_dim_1d + nz;
//     //                                 }
//     //                                 else { // 3D case
//     //                                     i_n = nx * grid_sq + ny * gridRes + nz;
//     //                                 }

//     //                                 // 检查邻居 N 是否有有效方差数据
//     //                                 // **注意：此处必须读取原始副本 solution_with_gradient_original**
//     //                                 if (i_n < N && oldToNew[i_n] != std::numeric_limits<size_t>::max() && 
//     //                                     solution_with_gradient_original[i_n].size() > d && solution_with_gradient_original[i_n][d].count > 0) {
                                        
//     //                                     // 从原始副本读取邻居的原始方差 V(N)
//     //                                     const T neighbor_variance = solution_with_gradient_original[i_n][d].variance;
                                        
//     //                                     // 高斯核计算
//     //                                     T dist = std::sqrt(static_cast<T>(dz_offset * dz_offset + dy_offset * dy_offset + dx_offset * dx_offset));
//     //                                     T wgt = gaussian_kernel(dist, sigma);
                                        
//     //                                     sum_val += wgt * neighbor_variance;
//     //                                     sum_w += wgt;
//     //                                 }
//     //                             }
//     //                         }
//     //                     }
                        
//     //                     // --- 3. 写入平滑结果 ---
//     //                     if(sum_w > 0){
//     //                         T tmp = sum_val / sum_w;
//     //                         // **写入原容器 solution_with_gradient**
//     //                         solution_with_gradient[i_p][d].variance = tmp;
//     //                     }
//     //                 }
//     //             }
//     //         }
//     //     }
//     // });
// }

template <typename T, size_t DIM>
void smooth_edges_3d(size_t gridRes, 
                     std::vector<std::vector<zombie::PointData<T, DIM>>>& solution_with_gradient, 
                     std::vector<size_t> oldToNew, 
                     const size_t N, 
                     const std::vector<std::array<int, 3>>& offsets, 
                     bool solve_local, 
                     const std::string& solve_slice = "none", 
                     const int radius = 3) {
    
    std::cout << "Smoothing radius: " << radius << std::endl;
    
    // Gaussian kernel function
    auto gaussian_kernel = [](T dist, T sigma = 1.0) -> T {
        return std::exp(-dist * dist / (2 * sigma * sigma));
    };
    
    const T sigma = 1.0;
    const size_t offsets_count = offsets.size();
    
    // 预计算常量
    const size_t grid_sq = gridRes * gridRes;
    const size_t grid_dim_1d = gridRes; // 对于切片模式，i 的递增步长

    // --------------------------------------------------------
    // 核心修改：使用拷贝构造函数创建完整的原始数据副本 (双缓冲)
    // --------------------------------------------------------
    std::vector<std::vector<zombie::PointData<T, DIM>>> 
        solution_with_gradient_original = solution_with_gradient; 
    
    
    // --------------------------------------------------------
    // TBB 优化：基于 1D 索引 [0, N) 划分，确保负载均衡
    // --------------------------------------------------------
    tbb::parallel_for(tbb::blocked_range<size_t>(0, N), 
        [&](const tbb::blocked_range<size_t>& r) {
        
        // 外部循环现在是 TBB 并行划分的 1D 索引 i_p
        for (size_t i_p = r.begin(); i_p < r.end(); ++i_p) {
            
            // 检查 P 点是否有原始有效数据
            if (oldToNew[i_p] == std::numeric_limits<size_t>::max()) {
                continue;
            }

            // --- 1. 从 1D 索引 i_p 反推出 3D 坐标 (x, y, z) ---
            size_t x, y, z;
            if (solve_slice == "xy") {
                // 如果是切片，i_p 仅代表 2D 平面内的索引
                x = i_p / grid_dim_1d; 
                y = i_p % grid_dim_1d; 
                z = 0; // z 被固定
            }
            else if(solve_slice == "xz"){
                x = i_p / grid_dim_1d; 
                y = 0; // y 被固定
                z = i_p % grid_dim_1d; 
            }
            else if(solve_slice == "yz"){
                x = 0; // x 被固定
                y = i_p / grid_dim_1d; 
                z = i_p % grid_dim_1d; 
            }
            else { // 3D case: i = x*gridRes^2 + y*gridRes + z
                x = i_p / grid_sq; 
                y = (i_p / gridRes) % gridRes;
                z = i_p % gridRes; 
            }
            
            // --- 2. 遍历所有梯度方向 d ---
            for (size_t d = 0; d < offsets_count; ++d) { 
                const auto& [dz_main, dy_main, dx_main] = offsets[d]; 
                
                // 检查 P 点在方向 d 上是否有有效数据
                if (solution_with_gradient_original[i_p].size() <= d || 
                    solution_with_gradient_original[i_p][d].count == 0 ||
                    std::isnan(solution_with_gradient_original[i_p][d].variance)) {
                    continue;
                }
                
                T sum_val = 0.0;
                T sum_w = 0.0;
                
                // --- 3. 局部平滑窗口 (dz, dy, dx) ---
                for (int dz_offset = -radius; dz_offset <= radius; ++dz_offset) {
                    for (int dy_offset = -radius; dy_offset <= radius; ++dy_offset) {
                        for (int dx_offset = -radius; dx_offset <= radius; ++dx_offset) {
                            
                            int nz = z + dz_offset; // 邻居 N 的 z 坐标
                            int ny = y + dy_offset; // 邻居 N 的 y 坐标
                            int nx = x + dx_offset; // 邻居 N 的 x 坐标

                            // 检查 N 是否在网格内
                            if (nz < 0 || nz >= (int)gridRes || ny < 0 || ny >= (int)gridRes || nx < 0 || nx >= (int)gridRes) {
                                continue;
                            }

                            // Q点（目标点）的坐标，用于 slice/local 限制检查
                            int qz = nz + dz_main;
                            int qy = ny + dy_main;
                            int qx = nx + dx_main;
                            
                            // Slice 限制检查 (保持原有分支逻辑)
                            if(solve_slice == "xy" && qz != 0){ continue; }
                            if(solve_slice == "xz" && qy != 0){ continue; }
                            if(solve_slice == "yz" && qx != 0){ continue; }
                            
                            // Local 限制检查 (保持原有分支逻辑)
                            if (solve_local && qx != 0) { continue; } 
                            
                            // 检查 Q 点是否在边界内 
                            if (qz < 0 || qz >= (int)gridRes || qy < 0 || qy >= (int)gridRes || qx < 0 || qx >= (int)gridRes) { continue; }
                            
                            // --- 4. 获取邻居 N 的 1D 索引 (i_n) ---
                            // N 的 3D 坐标 (nx, ny, nz) 到 1D 索引 i_n 的映射
                            size_t i_n;
                            if (solve_slice == "xy") {
                                i_n = nx * grid_dim_1d + ny;
                            }
                            else if(solve_slice == "xz"){
                                i_n = nx * grid_dim_1d + nz;
                            }
                            else if(solve_slice == "yz"){
                                i_n = ny * grid_dim_1d + nz;
                            }
                            else { // 3D case
                                i_n = nx * grid_sq + ny * gridRes + nz;
                            }

                            // 检查邻居 N 是否有有效方差数据 (读取原始副本)
                            if (i_n < N && oldToNew[i_n] != std::numeric_limits<size_t>::max() && 
                                solution_with_gradient_original[i_n].size() > d && 
                                solution_with_gradient_original[i_n][d].count > 0 &&
                                !std::isnan(solution_with_gradient_original[i_n][d].variance)) {
                                
                                const T neighbor_variance = solution_with_gradient_original[i_n][d].variance;
                                
                                // 高斯核计算
                                T dist = std::sqrt(static_cast<T>(dz_offset * dz_offset + dy_offset * dy_offset + dx_offset * dx_offset));
                                T wgt = gaussian_kernel(dist, sigma);
                                
                                sum_val += wgt * neighbor_variance;
                                sum_w += wgt;
                            }
                        }
                    }
                }
                
                // --- 5. 写入平滑结果 ---
                if(sum_w > 0){
                    T tmp = sum_val / sum_w;
                    solution_with_gradient[i_p][d].variance = tmp;
                }
            }
        } 
    });
}

template <typename T, size_t DIM>
void smooth_covariance_matrices_3d_inplace(
    size_t gridRes,
    std::vector<std::vector<std::vector<zombie::PointData<T, DIM>>>>& cov,  // 直接写回！
    const std::vector<size_t>& oldToNew,
    const size_t N,
    const std::vector<std::array<int, 3>>& offsets,
    bool solve_local,
    int radius = 3)
{
    const size_t nDirs = offsets.size();
    const T sigma = T(1.0);

    auto gaussian = [](T d) -> T {
        return std::exp(-d * d / T(2));
    };

    // Step 1: 先把 cov 转成 5D 纯 T 数组（只取 variance）
    std::vector<std::vector<std::vector<std::vector<std::vector<T>>>>> maps(
        nDirs, std::vector<std::vector<std::vector<std::vector<T>>>>(
            nDirs, std::vector<std::vector<std::vector<T>>>(
                gridRes, std::vector<std::vector<T>>(
                    gridRes, std::vector<T>(gridRes, std::numeric_limits<T>::quiet_NaN())))));

    for (size_t i = 0; i < N; ++i) {
        if (oldToNew[i] == std::numeric_limits<size_t>::max()) continue;
        size_t x = i / (gridRes * gridRes);
        size_t y = (i / gridRes) % gridRes;
        size_t z = i % gridRes;

        for (size_t d1 = 0; d1 < nDirs; ++d1)
            for (size_t d2 = 0; d2 < nDirs; ++d2)
                if (cov[i][d1][d2].count > 0 && !std::isinf(cov[i][d1][d2].variance))
                    maps[d1][d2][z][y][x] = cov[i][d1][d2].variance;
    }

    // Step 2: 并行高斯平滑（直接写回 maps）
    tbb::parallel_for(size_t(0), nDirs * nDirs, [&](size_t flat) {
        size_t d1 = flat / nDirs;
        size_t d2 = flat % nDirs;

        for (size_t z = 0; z < gridRes; ++z)
        for (size_t y = 0; y < gridRes; ++y)
        for (size_t x = 0; x < gridRes; ++x) {
            if (std::isnan(maps[d1][d2][z][y][x])) continue;

            T sum_val = T(0), sum_w = T(0);

            for (int dz = -radius; dz <= radius; ++dz)
            for (int dy = -radius; dy <= radius; ++dy)
            for (int dx = -radius; dx <= radius; ++dx) {
                int nz = static_cast<int>(z) + dz;
                int ny = static_cast<int>(y) + dy;
                int nx = static_cast<int>(x) + dx;

                if (nz >= 0 && nz < (int)gridRes &&
                    ny >= 0 && ny < (int)gridRes &&
                    nx >= 0 && nx < (int)gridRes &&
                    !std::isnan(maps[d1][d2][nz][ny][nx])) {

                    T dist = std::sqrt(T(dx*dx + dy*dy + dz*dz));
                    T w = gaussian(dist);
                    sum_val += w * maps[d1][d2][nz][ny][nx];
                    sum_w   += w;
                }
            }

            if (sum_w > T(0))
                maps[d1][d2][z][y][x] = sum_val / sum_w;
        }
    });

    // Step 3: 直接写回原 cov（只更新 variance，count 保持不变）
    for (size_t i = 0; i < N; ++i) {
        if (oldToNew[i] == std::numeric_limits<size_t>::max()) continue;
        size_t x = i / (gridRes * gridRes);
        size_t y = (i / gridRes) % gridRes;
        size_t z = i % gridRes;

        for (size_t d1 = 0; d1 < nDirs; ++d1)
            for (size_t d2 = 0; d2 < nDirs; ++d2) {
                T val = maps[d1][d2][z][y][x];
                if (!std::isnan(val) && cov[i][d1][d2].count > 0)
                    cov[i][d1][d2].variance = val;
            }
    }
}

template <typename T, size_t DIM>
void smooth_covariance_matrices_2d_inplace(
    size_t gridRes,
    std::vector<std::vector<std::vector<zombie::PointData<T, DIM>>>>& cov, // 直接写回！
    const std::vector<size_t>& oldToNew,
    const size_t N,
    const std::vector<std::pair<int, int>>& offsets, // 2D offsets
    bool solve_local,
    int radius = 3)
{
    // 注: N 预期等于 gridRes * gridRes
    const size_t nDirs = offsets.size();
    const T sigma = T(1.0);

    auto gaussian = [](T d) -> T {
        return std::exp(-d * d / T(2));
    };

    // Step 1: 先把 cov 转成 4D 纯 T 数组（只取 variance）
    // 维度: d1, d2, y, x
    // gridRes x gridRes
    std::vector<std::vector<std::vector<std::vector<T>>>> maps(
        nDirs, std::vector<std::vector<std::vector<T>>>(
            nDirs, std::vector<std::vector<T>>(
                gridRes, std::vector<T>(gridRes, std::numeric_limits<T>::quiet_NaN()))));

    for (size_t i = 0; i < N; ++i) {
        if (oldToNew[i] == std::numeric_limits<size_t>::max()) continue;

        // 2D 坐标映射: (x, y)
        size_t x = i / gridRes;
        size_t y = i % gridRes;

        for (size_t d1 = 0; d1 < nDirs; ++d1)
            for (size_t d2 = 0; d2 < nDirs; ++d2)
                // 注意: cov[i][d1][d2] 是原始的 1D 扁平索引
                if (cov[i][d1][d2].count > 0 && !std::isinf(cov[i][d1][d2].variance))
                    maps[d1][d2][y][x] = cov[i][d1][d2].variance;
    }

    // ------------------------------------------------------------------
    // Step 2: 并行高斯平滑（直接写回 maps）
    // ------------------------------------------------------------------
    tbb::parallel_for(size_t(0), nDirs * nDirs, [&](size_t flat) {
        size_t d1 = flat / nDirs;
        size_t d2 = flat % nDirs;

        for (size_t y = 0; y < gridRes; ++y)
        for (size_t x = 0; x < gridRes; ++x) {
            // 注意 maps 的维度是 maps[d1][d2][y][x]
            if (std::isnan(maps[d1][d2][y][x])) continue;

            T sum_val = T(0), sum_w = T(0);

            // 2D 邻域循环: dy, dx
            for (int dy = -radius; dy <= radius; ++dy)
            for (int dx = -radius; dx <= radius; ++dx) {
                
                int ny = static_cast<int>(y) + dy;
                int nx = static_cast<int>(x) + dx;

                // 2D 边界检查
                if (ny >= 0 && ny < (int)gridRes &&
                    nx >= 0 && nx < (int)gridRes &&
                    !std::isnan(maps[d1][d2][ny][nx])) {

                    // 2D 距离计算: 移除了 dz*dz
                    T dist = std::sqrt(T(dx*dx + dy*dy));
                    T w = gaussian(dist);
                    sum_val += w * maps[d1][d2][ny][nx];
                    sum_w   += w;
                }
            }

            if (sum_w > T(0))
                maps[d1][d2][y][x] = sum_val / sum_w;
        }
    });

    // ------------------------------------------------------------------
    // Step 3: 直接写回原 cov（只更新 variance，count 保持不变）
    // ------------------------------------------------------------------
    for (size_t i = 0; i < N; ++i) {
        if (oldToNew[i] == std::numeric_limits<size_t>::max()) continue;

        // 2D 坐标映射 (与 Step 1 保持一致)
        size_t x = i / gridRes;
        size_t y = i % gridRes;

        for (size_t d1 = 0; d1 < nDirs; ++d1)
            for (size_t d2 = 0; d2 < nDirs; ++d2) {
                T val = maps[d1][d2][y][x];
                if (!std::isnan(val) && cov[i][d1][d2].count > 0)
                    cov[i][d1][d2].variance = val;
            }
    }
}

#include <tbb/parallel_for.h>
#include <tbb/blocked_range.h>

// template <typename T, size_t DIM>
// void smooth_valid_solution_3d(size_t gridRes, 
//                              std::vector<zombie::PointData<T, DIM>>& valid_solution, 
//                              std::vector<size_t> oldToNew, 
//                              const size_t N, 
//                              const std::vector<std::array<int, 3>>& offsets, bool solve_local, const std::string& solve_slice = "none") {
//     // Gaussian kernel function
//     auto gaussian_kernel = [](T dist, T sigma = 1.0) -> T {
//         return std::exp(-dist * dist / (2 * sigma * sigma));
//     };

//     const int radius = 1;  // Smoothing radius
//     const T sigma = 1.0;   // Gaussian kernel parameter

//     // Create 3D map for valid_solution variances
//     std::vector<std::vector<std::vector<T>>> var_map(gridRes, 
//         std::vector<std::vector<T>>(gridRes, std::vector<T>(gridRes, std::numeric_limits<T>::quiet_NaN())));
    
//     // Initialize var_map with correct indexing
//     for (size_t i = 0; i < N; ++i) {
//         if (oldToNew[i] != std::numeric_limits<size_t>::max()) {
//             size_t x = i / (gridRes * gridRes);  // x
//             size_t y = (i / gridRes) % gridRes;  // y
//             size_t z = i % gridRes;              // z
//             if(solve_slice == "xy"){
//                 x = i / gridRes;
//                 y = i % gridRes;
//                 z = 0;
//             }else if(solve_slice == "xz"){
//                 x = i / (gridRes);
//                 y = 0;
//                 z = i % gridRes;
//             }else if(solve_slice == "yz"){  
//                 x = 0;
//                 y = i / gridRes;
//                 z = i % gridRes;
//             }
//             var_map[z][y][x] = valid_solution[oldToNew[i]].variance;
//         }
//     }

//     // Smooth var_map
//     std::vector<std::vector<std::vector<T>>> hat_var_map(gridRes, 
//         std::vector<std::vector<T>>(gridRes, std::vector<T>(gridRes, std::numeric_limits<T>::quiet_NaN())));
    
//     // TBB parallelization for smoothing
//     tbb::parallel_for(tbb::blocked_range<size_t>(0, gridRes), [&](const tbb::blocked_range<size_t>& r) {
//         for (size_t z = r.begin(); z < r.end(); ++z) {
//             for (size_t y = 0; y < gridRes; ++y) {
//                 for (size_t x = 0; x < gridRes; ++x) {
//                     if (std::isnan(var_map[z][y][x])) continue;
//                     T sum_val = 0.0;
//                     T sum_w = 0.0;
//                     for (int dz = -radius; dz <= radius; ++dz) {
//                         for (int dy = -radius; dy <= radius; ++dy) {
//                             for (int dx = -radius; dx <= radius; ++dx) {
//                                 int nz = z + dz;
//                                 int ny = y + dy;
//                                 int nx = x + dx;
//                                 if(solve_slice == "xy" && nz != 0){
//                                     continue;
//                                 }else if(solve_slice == "xz" && ny != 0){
//                                     continue;
//                                 }else if(solve_slice == "yz" && nx != 0){
//                                     continue;
//                                 }
//                                 if(solve_local && nx != 0){
//                                     continue;
//                                 }else if (nz >= 0 && nz < (int)gridRes && ny >= 0 && ny < (int)gridRes && nx >= 0 && nx < (int)gridRes &&
//                                     !std::isnan(var_map[nz][ny][nx])) {
//                                     T dist = std::sqrt(static_cast<T>(dz * dz + dy * dy + dx * dx));
//                                     T wgt = gaussian_kernel(dist, sigma);
//                                     sum_val += wgt * var_map[nz][ny][nx];
//                                     sum_w += wgt;
//                                 }
//                             }
//                         }
//                     }
//                     if (sum_w > 0) {
//                         hat_var_map[z][y][x] = sum_val / sum_w;
//                         // hat_var_map[z][y][x] = sum_val / sum_w + std::abs(var_map[z][y][x] - sum_val / sum_w) * T(1.0);
//                     } else {
//                         hat_var_map[z][y][x] = var_map[z][y][x];
//                     }
//                 }
//             }
//         }
//     });

//     // Update valid_solution with smoothed variances
//     for (size_t i = 0; i < N; ++i) {
//         if (oldToNew[i] != std::numeric_limits<size_t>::max()) {
//             size_t x = i / (gridRes * gridRes);  // x
//             size_t y = (i / gridRes) % gridRes;  // y
//             size_t z = i % gridRes;              // z
//             if(solve_slice == "xy"){
//                 x = i / gridRes;
//                 y = i % gridRes;
//                 z = 0;
//             }else if(solve_slice == "xz"){
//                 x = i / (gridRes);
//                 y = 0;
//                 z = i % gridRes;
//             }else if(solve_slice == "yz"){
//                 x = 0;
//                 y = i / gridRes;
//                 z = i % gridRes;
//             }
//             if (!std::isnan(hat_var_map[z][y][x])) {
//                 valid_solution[oldToNew[i]].variance = hat_var_map[z][y][x];
//             }
//         }
//     }
// }

// #include <vector>
// #include <array>
// #include <cmath>
// #include <limits>
// #include <string>
// #include <tbb/tbb.h> 
// #include <iostream>
// #include <algorithm> 

// // 假设 zombie::PointData 结构体的定义
// namespace zombie {
//     template <typename T, size_t DIM>
//     struct PointData {
//         T value[DIM];
//         T variance;
//         int count = 0; 
//     };
// }


template <typename T, size_t DIM>
void smooth_valid_solution_3d_irregular(size_t gridRes, 
                              std::vector<zombie::PointData<T, DIM>>& valid_solution, 
                              std::vector<size_t> oldToNew, 
                              const size_t N, 
                              std::vector<std::vector<int>> neighbors, 
                              const std::vector<zombie::SamplePoint<T, DIM>>& samplePts,
                              bool solve_local, 
                              int smooth_radius = 3) {
    
    // Gaussian kernel function
    auto gaussian_kernel = [](T dist, T sigma = 1.0) -> T {
        return std::exp(-dist * dist / (2 * sigma * sigma));
    };

    // Precompute average neighbor distance for sigma scaling
    T total_dist = T(0.0);
    size_t edge_count = 0;

    // tbb::parallel_reduce(tbb::blocked_range<size_t>(0, N), std::make_pair(T(0.0), size_t(0)),
    //                      [&](const tbb::blocked_range<size_t>& r, std::pair<T, size_t> local) {
    //                          T local_dist = T(0.0);
    //                          size_t local_count = 0;
    //                          for (size_t i = r.begin(); i < r.end(); ++i) {
    //                              if (oldToNew[i] == std::numeric_limits<size_t>::max()) continue;
    //                              for (int neigh : neighbors[i]) {
    //                                  size_t j = static_cast<size_t>(neigh);
    //                                  if (i < j && oldToNew[j] != std::numeric_limits<size_t>::max()) {  // Avoid double-counting
    //                                      local_dist += (samplePts[i].pt - samplePts[j].pt).norm();
    //                                      ++local_count;
    //                                  }
    //                              }
    //                          }
    //                          local.first += local_dist;
    //                          local.second += local_count;
    //                          return local;
    //                      },
    //                      [](std::pair<T, size_t> a, std::pair<T, size_t> b) {
    //                          return std::make_pair(a.first + b.first, a.second + b.second);
    //                      });

    // T avg_dist = (edge_count > 0) ? total_dist / static_cast<T>(edge_count) : T(1.0);
    // const T sigma = avg_dist * static_cast<T>(smooth_radius);
    const T sigma = 0.02;
    // Create copy of original solutions
    std::vector<zombie::PointData<T, DIM>> valid_solution_original = valid_solution; 
    
    // Parallel smoothing
    tbb::parallel_for(tbb::blocked_range<size_t>(0, N), [&](const tbb::blocked_range<size_t>& r) {
        for (size_t i = r.begin(); i < r.end(); ++i) {
            if (oldToNew[i] == std::numeric_limits<size_t>::max()) {
                continue;
            }
            const size_t mapped_idx = oldToNew[i];

            if (valid_solution_original[mapped_idx].count == 0 || 
                std::isnan(valid_solution_original[mapped_idx].variance)) {
                continue;
            }
            
            T sum_val = T(0.0);
            T sum_w = T(0.0);
            
            // Include self
            T w_self = gaussian_kernel(T(0.0), sigma);
            sum_val += w_self * valid_solution_original[mapped_idx].variance;
            sum_w += w_self;
            
            // Include direct neighbors
            for (int neigh : neighbors[i]) {
                size_t j = static_cast<size_t>(neigh);
                if (j >= N || oldToNew[j] == std::numeric_limits<size_t>::max()) {
                    continue;
                }
                const size_t mapped_j = oldToNew[j];
                if (valid_solution_original[mapped_j].count > 0 && 
                    !std::isnan(valid_solution_original[mapped_j].variance)) {
                    
                    T dist = (samplePts[i].pt - samplePts[j].pt).norm();
                    T wgt = gaussian_kernel(dist, sigma);
                    sum_val += wgt * valid_solution_original[mapped_j].variance;
                    sum_w += wgt;
                }
            }
            
            if (sum_w > T(0.0)) {
                valid_solution[mapped_idx].variance = sum_val / sum_w;
            }
        }
    });
}
template <typename T, size_t DIM>
void smooth_valid_solution_3d(size_t gridRes, 
                              std::vector<zombie::PointData<T, DIM>>& valid_solution, 
                              std::vector<size_t> oldToNew, 
                              const size_t N, 
                              const std::vector<std::array<int, 3>>& offsets, 
                              bool solve_local, 
                              const std::string& solve_slice = "none", int smooth_radius = 3) {
    
    // Gaussian kernel function
    auto gaussian_kernel = [](T dist, T sigma = 1.0) -> T {
        return std::exp(-dist * dist / (2 * sigma * sigma));
    };

    const int radius = 3;
    const T sigma = 1.0;
    
    // 预计算常量
    const size_t grid_sq = gridRes * gridRes;
    const size_t grid_dim_1d = gridRes; // 对于切片模式，i 的递增步长

    // --------------------------------------------------------
    // 核心修改：使用拷贝构造函数创建完整的原始数据副本 (双缓冲)
    // 这是最高效、最符合 C++ 惯例的复制方法，避免了手动内存管理和多层嵌套构造。
    // --------------------------------------------------------
    std::vector<zombie::PointData<T, DIM>> 
        valid_solution_original = valid_solution; 
    
    // --------------------------------------------------------
    // TBB 平滑计算 (读取 valid_solution_original, 写入 valid_solution)
    // --------------------------------------------------------
    // TBB 并行化仍然基于 Z 维度循环，以保持高效性
    tbb::parallel_for(tbb::blocked_range<size_t>(0, gridRes), [&](const tbb::blocked_range<size_t>& r) {
        for (size_t z = r.begin(); z < r.end(); ++z) {
            for (size_t y = 0; y < gridRes; ++y) {
                for (size_t x = 0; x < gridRes; ++x) {
                    
                    // --- 1. 获取当前点 P 的 1D 索引 ---
                    // 必须根据 (x, y, z) 和 slice 逻辑，反推出其在 N 长度数组中的 1D 索引 i_p
                    size_t i_p;
                    if (solve_slice == "xy") {
                        i_p = x * grid_dim_1d + y; 
                        if (z != 0) continue; // 仅处理 Z=0 平面
                    }
                    else if(solve_slice == "xz"){
                        i_p = x * grid_dim_1d + z; 
                        if (y != 0) continue; // 仅处理 Y=0 平面
                    }
                    else if(solve_slice == "yz"){
                        i_p = y * grid_dim_1d + z; 
                        if (x != 0) continue; // 仅处理 X=0 平面
                    }
                    else { // 3D case: i = x*gridRes^2 + y*gridRes + z
                        i_p = x * grid_sq + y * gridRes + z;
                    }

                    // 检查 P 点是否有有效数据（即 oldToNew[i_p] 是否映射到一个有效索引）
                    if (i_p >= N || oldToNew[i_p] == std::numeric_limits<size_t>::max()) {
                        continue;
                    }
                    
                    // 映射到 valid_solution 上的实际索引
                    const size_t mapped_idx_p = oldToNew[i_p];

                    // 从原始副本检查方差的有效性
                    if (valid_solution_original[mapped_idx_p].count == 0 || 
                        std::isnan(valid_solution_original[mapped_idx_p].variance)) {
                        continue;
                    }
                    
                    T sum_val = 0.0;
                    T sum_w = 0.0;
                    
                    // --- 2. 局部平滑窗口 ---
                    for (int dz = -radius; dz <= radius; ++dz) {
                        for (int dy = -radius; dy <= radius; ++dy) {
                            for (int dx = -radius; dx <= radius; ++dx) {
                                
                                int nz = z + dz; 
                                int ny = y + dy; 
                                int nx = x + dx; 

                                // 边界检查
                                if (nz < 0 || nz >= (int)gridRes || ny < 0 || ny >= (int)gridRes || nx < 0 || nx >= (int)gridRes) {
                                    continue;
                                }
                                
                                // Slice 限制检查 (保持原逻辑)
                                if(solve_slice == "xy" && nz != 0){ continue; }
                                if(solve_slice == "xz" && ny != 0){ continue; }
                                if(solve_slice == "yz" && nx != 0){ continue; }
                                
                                // Local 限制检查 (保持原逻辑)
                                if(solve_local && nx != 0){ continue; }
                                
                                // 获取邻居 N 的 1D 索引 (i_n)
                                size_t i_n;
                                if (solve_slice == "xy") {
                                    i_n = nx * grid_dim_1d + ny;
                                }
                                else if(solve_slice == "xz"){
                                    i_n = nx * grid_dim_1d + nz;
                                }
                                else if(solve_slice == "yz"){
                                    i_n = ny * grid_dim_1d + nz;
                                }
                                else { // 3D case
                                    i_n = nx * grid_sq + ny * gridRes + nz;
                                }
                                
                                // 检查邻居 N 是否有有效数据
                                if (i_n < N && oldToNew[i_n] != std::numeric_limits<size_t>::max()) {
                                    const size_t mapped_idx_n = oldToNew[i_n];

                                    // 检查邻居的方差是否有效 (读取原始副本)
                                    if (valid_solution_original[mapped_idx_n].count > 0 && 
                                        !std::isnan(valid_solution_original[mapped_idx_n].variance)) {
                                        
                                        const T neighbor_variance = valid_solution_original[mapped_idx_n].variance;
                                        
                                        // 高斯核计算
                                        T dist = std::sqrt(static_cast<T>(dz * dz + dy * dy + dx * dx));
                                        T wgt = gaussian_kernel(dist, sigma);
                                        
                                        sum_val += wgt * neighbor_variance;
                                        sum_w += wgt;
                                    }
                                }
                            }
                        }
                    }
                    
                    // --- 3. 写入平滑结果 ---
                    if (sum_w > 0) {
                        T tmp = sum_val / sum_w;
                        // 写入原容器 valid_solution
                        valid_solution[mapped_idx_p].variance = tmp;
                    } else {
                        // 如果周围没有有效点，则保持原值。
                        // 由于 valid_solution 在开始时和副本内容相同，这里无需操作，除非原值是 NaN。
                        // 但在 main 循环开始时我们已经排除了 NaN，所以这里保持不动即可。
                    }
                }
            }
        }
    });

    // 结束：valid_solution_original 副本自动销毁。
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

template <typename T, size_t DIM>
void extract_edges_2d2(size_t gridSize,
                     const std::vector<std::vector<zombie::PointData<T, DIM>>>& solution_with_gradient,
                     const std::vector<size_t>& oldToNew,
                     const size_t N,
                     const std::vector<std::pair<int, int>>& offsets,
                     std::vector<zombie::Edge<T>>& edges) {
    auto step5_start = std::chrono::high_resolution_clock::now();
    edges.clear();  // 清空现有 edges
    edges.reserve(N * 8);  // 预分配空间，假设最多 N*8 条边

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


template <typename T, size_t DIM>
void extract_edges_3d(size_t gridRes,
                     const std::vector<std::vector<zombie::PointData<T, DIM>>>& solution_with_gradient,
                     const std::vector<size_t>& oldToNew,
                     const size_t N,
                     const std::vector<std::array<int, 3>>& offsets,
                     std::vector<zombie::Edge<T>>& edges, bool solve_local, const std::string& solve_slice = "none", bool ignore_reverse = true) {
    auto step5_start = std::chrono::high_resolution_clock::now();
    edges.clear();  // 清空现有 edges
    int size = offsets.size();
    edges.reserve(N * size);  // 预分配空间，假设最多 N*6 条边（3D 6 邻居）

    for (size_t i = 0; i < N; ++i) {
        if (oldToNew[i] == std::numeric_limits<size_t>::max()) {
            continue;
        }
        size_t x = i / (gridRes * gridRes);  // x
        size_t y = (i / gridRes) % gridRes;  // y
        size_t z = i % gridRes;              // z
        if(solve_slice == "xy"){
            x = i / gridRes;
            y = i % gridRes;
            z = 0;
        }else if(solve_slice == "xz"){
            x = i / gridRes;
            z = i % gridRes;
            y = 0;
        }else if(solve_slice == "yz"){
            y = i / gridRes;
            z = i % gridRes;
            x = 0;
        }
        for (size_t d = 0; d < offsets.size(); ++d) {
            const auto& [dz, dy, dx] = offsets[d];
            int newX = x + dx;
            int newY = y + dy;
            int newZ = z + dz;
            if(solve_slice == "xy" && newZ != 0){
                continue;
            }else if(solve_slice == "xz" && newY != 0){
                continue;
            }else if(solve_slice == "yz" && newX != 0){
                continue;
            }
            if(solve_local && newX != 0){
                continue;
            }else if (newX >= 0 && newX < (int)gridRes && newY >= 0 && newY < (int)gridRes && newZ >= 0 && newZ < (int)gridRes) {
                size_t j = (newX * gridRes + newY) * gridRes + newZ;  // Correct index calculation
                if(solve_slice == "xy"){
                    j = newX * gridRes + newY;
                }else if(solve_slice == "xz"){
                    j = newX * gridRes + newZ;
                }else if(solve_slice == "yz"){
                    j = newY * gridRes + newZ;
                }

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

template <typename T, size_t DIM>
void extract_edges_3d_irregular(size_t gridRes,
                     const std::vector<std::vector<zombie::PointData<T, DIM>>>& solution_with_gradient,
                     const std::vector<size_t>& oldToNew,
                     const size_t N,
                     std::vector<std::vector<int>> neighbors, 
                     std::vector<zombie::Edge<T>>& edges, bool solve_local, bool ignore_reverse = true) {
    auto step5_start = std::chrono::high_resolution_clock::now();
    edges.clear();  // 清空现有 edges

    for (size_t i = 0; i < N; ++i) {
        if (oldToNew[i] == std::numeric_limits<size_t>::max()) {
            continue;
        }
        for (size_t d = 0; d < neighbors[i].size(); ++d) {
            size_t j = static_cast<size_t>(neighbors[i][d]);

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

template <typename T, size_t DIM>
void extract_edges_3d_enhanced(size_t gridRes,
                     const std::vector<std::vector<zombie::PointData<T, DIM>>>& solution_with_gradient,
                     const std::vector<size_t>& oldToNew,
                     const size_t N,
                     const std::vector<std::array<int, 3>>& offsets,
                     std::vector<zombie::Edge<T>>& edges, bool solve_local,
                    const std::vector<std::vector<zombie::PointData<T, DIM>>>& solution_with_cov,
                std::vector<std::vector<std::vector<zombie::PointData<T, DIM>>>> cov) {
    auto step5_start = std::chrono::high_resolution_clock::now();
    edges.clear();  // 清空现有 edges
    edges.reserve(N * 6);  // 预分配空间，假设最多 N*6 条边（3D 6 邻居）

    for (size_t i = 0; i < N; ++i) {
        if (oldToNew[i] == std::numeric_limits<size_t>::max()) {
            continue;
        }
        size_t x = i / (gridRes * gridRes);  // x
        size_t y = (i / gridRes) % gridRes;  // y
        size_t z = i % gridRes;              // z
        for (size_t d = 0; d < offsets.size(); ++d) {
            const auto& [dz, dy, dx] = offsets[d];
            int newX = x + dx;
            int newY = y + dy;
            int newZ = z + dz;
            if(solve_local && newX != 0){
                continue;
            }else if (newX >= 0 && newX < (int)gridRes && newY >= 0 && newY < (int)gridRes && newZ >= 0 && newZ < (int)gridRes) {
                size_t j = (newX * gridRes + newY) * gridRes + newZ;  // Correct index calculation
                if (oldToNew[j] == std::numeric_limits<size_t>::max()) {
                    continue;
                }
                if (solution_with_gradient[i].size() > d && solution_with_gradient[i][d].count > 0) {
                    T covariance = 0;
                    if(solution_with_gradient[i][d].count > 0){
                        covariance = solution_with_cov[i][d].variance;
                    }
                    std::vector<T> covariance_matrix;
                    for(int j = 0; j < cov[i][d].size(); ++j){
                        if(cov[i][d][j].count > 0){
                            covariance_matrix.push_back(cov[i][d][j].variance);
                        }else{
                            covariance_matrix.push_back(0);
                        }
                    }
                    // if(solution_with_gradient[i][d].variance == 0){
                    //     for(int j = 0; j < cov[i][d].size(); ++j){
                    //     if(cov[i][d][j].variance != 0 && cov[i][d][j].count > 0){
                    //         std::cout << "error variance zero but covariance not zero" << std::endl;
                    //         std::cout  << cov[i][d][j].variance << std::endl;
                    //     }
                    //     if(cov[i][j][d].variance != 0 && cov[i][j][d].count > 0){
                    //         std::cout << "error variance zero but covariance not zero" << std::endl;
                    //         std::cout  << cov[i][j][d].variance << std::endl;
                    //     }
                    // }
                    // }
                    edges.push_back({oldToNew[i], oldToNew[j],
                                    solution_with_gradient[i][d].solution,
                                    solution_with_gradient[i][d].variance,
                                    solution_with_gradient[i][d].count,
                                    covariance, covariance_matrix, d});
                }
            }
        }
    }
}

template <typename T, size_t DIM>
void extract_edges_2d_enhanced(
    size_t gridRes,
    const std::vector<std::vector<zombie::PointData<T, DIM>>>& solution_with_gradient,
    const std::vector<size_t>& oldToNew,
    const size_t N,
    const std::vector<std::pair<int, int>>& offsets, // 2D offsets: [dy, dx]
    std::vector<zombie::Edge<T>>& edges, 
    bool solve_local,
    const std::vector<std::vector<zombie::PointData<T, DIM>>>& solution_with_cov,
    std::vector<std::vector<std::vector<zombie::PointData<T, DIM>>>> cov) 
{
    // 注: N 预期等于 gridRes * gridRes
    // auto step5_start = std::chrono::high_resolution_clock::now(); // C++计时器已移除，如果需要请手动添加
    edges.clear();
    edges.reserve(N * 8);

    for (size_t i = 0; i < N; ++i) {
        if (oldToNew[i] == std::numeric_limits<size_t>::max()) {
            continue;
        }
        
        // 2D 坐标映射 (假设 i = x * gridRes + y, 其中 x 是慢变轴)
        size_t x = i / gridRes;
        size_t y = i % gridRes;
        
        for (size_t d = 0; d < offsets.size(); ++d) {
            // 假设 offsets 顺序为 [dy, dx] 或 [dx, dy]。为了与 3D 的 [dz, dy, dx] 保持一致，我们使用 [dy, dx]。
            const auto& [dx, dy] = offsets[d]; 
            
            int newX = static_cast<int>(x) + dx;
            int newY = static_cast<int>(y) + dy;
            
            // 局部求解约束 (沿用 3D 的逻辑，仅处理 x=0 所在的行/列)
            if(solve_local && newX != 0){
                continue;
            }
            // 2D 边界检查
            else if (newX >= 0 && newX < (int)gridRes && 
                     newY >= 0 && newY < (int)gridRes) {
                
                // 2D 邻居 1D 索引计算
                size_t j = newX * gridRes + newY; 
                
                if (oldToNew[j] == std::numeric_limits<size_t>::max()) {
                    continue;
                }
                
                // 检查梯度数据有效性
                if (solution_with_gradient[i].size() > d && solution_with_gradient[i][d].count > 0) {
                    
                    T covariance = 0;
                    if(solution_with_gradient[i][d].count > 0){
                        covariance = solution_with_cov[i][d].variance;
                    }
                    
                    // 构造协方差矩阵（从 3D 协方差张量中提取）
                    // 在 2D 中，协方差矩阵是 2x2 或 nDirs x nDirs，这里的逻辑保持不变，
                    // 即从 cov[i][d] (d1) 的所有 d2 方向上提取 variance。
                    std::vector<T> covariance_matrix;
                    for(int k = 0; k < cov[i][d].size(); ++k){ // k 对应 d2
                        if(cov[i][d][k].count > 0){
                            covariance_matrix.push_back(cov[i][d][k].variance);
                        }else{
                            covariance_matrix.push_back(0);
                        }
                    }
                    
                    // 构造 Edge 并推入
                    edges.push_back({
                        oldToNew[i], 
                        oldToNew[j],
                        solution_with_gradient[i][d].solution,
                        solution_with_gradient[i][d].variance,
                        solution_with_gradient[i][d].count,
                        covariance, 
                        covariance_matrix, 
                        d
                    });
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
    const auto& neumannPoints = ball.neumannPoints;
    const auto& sourcePoints = ball.sourcePoints;
    size_t num_points = points.size();

    if (num_points <= 1) return; // Skip if insufficient points

    for (size_t l = 0; l < num_points; ++l) {
        if (is_nan_inf(points[l].jacobi)) {
            continue; // Skip points with invalid jacobi
        }

        double contrib_i = 0.0, contrib_j = 0.0;

        // // Neumann points contribution
        // if (neumannPoints[l].isValid) {
        //     std::cout << "error" << std::endl;
        //     contrib_i += ball.greenFunctionG(pt_i, neumannPoints[l].point, DIM) * neumannPoints[l].jacobi;
        //     contrib_j += ball.greenFunctionG(pt_j, neumannPoints[l].point, DIM) * neumannPoints[l].jacobi;
        // }

        // Source points contribution
        if (sourcePoints[l].isValid) {
            contrib_i += sourcePoints[l].jacobi * ball.greenFunctionG(pt_i, sourcePoints[l].point, DIM);
            contrib_j += sourcePoints[l].jacobi * ball.greenFunctionG(pt_j, sourcePoints[l].point, DIM);
        }

        // // 3. 源点的贡献
        // zombie::Vector<DIM> direction = zombie::SphereSampler<DIM>::sampleUnitSphereUniform(sampler);
        // double t0 = ball.computeRayCircleIntersectionDistance(pt_i, direction);
        // double sourcePdf = 0;
        // double sourceRadius = 0;
        // zombie::Vector<DIM> sourcePt = ball.sampleVolumeNew(direction, sampler, sourceRadius, sourcePdf, pt_i, t0);
        
        // if((sourcePt - pt_i).norm() < 1e-6){
        //     contrib_i += pde.source(sourcePt) * ball.norm(t0);
        // }else{
        //     contrib_i += pde.source(sourcePt) / sourcePdf* ball.greenFunctionG(pt_i, sourcePt, DIM);
        // }
        

        // direction = zombie::SphereSampler<DIM>::sampleUnitSphereUniform(sampler);
        // t0 = ball.computeRayCircleIntersectionDistance(pt_j, direction);
        // sourcePdf = 0;
        // sourceRadius = 0;
        // sourcePt = ball.sampleVolumeNew(direction, sampler, sourceRadius, sourcePdf, pt_j, t0);
        // if((sourcePt - pt_j).norm() < 1e-6){
        //     contrib_j += pde.source(sourcePt) * ball.norm(t0);
        // }else{
        //     contrib_j += pde.source(sourcePt) / sourcePdf* ball.greenFunctionG(pt_j, sourcePt, DIM);
        //}

        // Dirichlet points contribution (Poisson kernel)
        // contrib_i += points[l].value * ball.getPossionKernel2(pt_i, l) * points[l].jacobi * (2.0 * M_PI);
        // contrib_j += points[l].value * ball.getPossionKernel2(pt_j, l) * points[l].jacobi * (2.0 * M_PI);

        contrib_i += points[l].value * ball.getPossionKernelFinal(pt_i, l);
        contrib_j += points[l].value * ball.getPossionKernelFinal(pt_j, l);

        // Compute difference and update running statistics
        T diff_contrib = static_cast<T>(contrib_j - contrib_i);

        // Debugging for NaN or infinity
        if (is_nan(diff_contrib)) {
            std::cout << "error" << (i == j ? "i" : "j") << std::endl;
            std::cout << points[l].point << std::endl;
            std::cout << ball.center << std::endl;
            std::cout << ball.radius << std::endl;
            std::cout << pt_i << std::endl;
            std::cout << pt_j << std::endl;
            std::cout << "variance" << std::endl;
            std::cout << points[l].jacobi << std::endl;
            std::cout << sourcePoints[l].jacobi << std::endl;
            if (neumannPoints[l].isValid) {
                std::cout << "neumann" << neumannPoints[l].point << neumannPoints[l].isValid << std::endl;
                std::cout << neumannPoints[l].jacobi << std::endl;
                std::cout << ball.greenFunctionG(pt_i, neumannPoints[l].point, DIM) << std::endl;
                std::cout << ball.greenFunctionG(pt_j, neumannPoints[l].point, DIM) << std::endl;
            }
            // std::cout << ball.getPossionKernel(pt_i, l) << std::endl;
            // std::cout << ball.getPossionKernel(pt_j, l) << std::endl;
            std::cout << "green" << std::endl;
            std::cout << ball.greenFunctionG(pt_i, sourcePoints[l].point, DIM) << std::endl;
            std::cout << ball.greenFunctionG(pt_j, sourcePoints[l].point, DIM) << std::endl;
            std::cout << sourcePoints[l].jacobi << std::endl;
            // std::cout << sourcePoints[l].jacobi * ball.greenFunctionG(pt_j, sourcePoints[l].point, DIM) /
            //                 ball.greenFunctionG(pt_i, sourcePoints[l].point, DIM) << std::endl;
        }

        // Update running mean and M2 using Welford's algorithm
        point_count += 1;
        T delta = diff_contrib - diffMean;
        diffMean += delta / point_count;
        T delta2 = diff_contrib - diffMean;
        diffM2 += delta * delta2;
    }
    // std::cout << diffMean <<" " << diffM2<< std::endl;
}

template<typename T, size_t DIM>
void computeContributionDifferencesWithCov(
    const zombie::CachesBall<T, DIM>& ball,
    const zombie::Vector<DIM>& pt_i,
    const zombie::Vector<DIM>& pt_j,
    // --- 差值统计 ---
    T diffMean,      // E[uⱼ − uᵢ]
    T diffM2,        // 用于 Var[uⱼ − uᵢ]
    // --- u_i 单独统计 ---
    T iMean,         // E[uᵢ]
    T iM2,           // 用于 Var[uᵢ]
    // --- Cov(uᵢ, uⱼ−uᵢ) 交叉项统计 ---
    T& cov_i_diff_M2, // 专门用于计算 Cov(uᵢ, uⱼ−uᵢ)
    int& point_count,
    size_t i, size_t j,
    pcg32& sampler,
    const zombie::PDE<T, DIM>& pde
) {
    const auto& points = ball.points;
    const auto& neumannPoints = ball.neumannPoints;
    const auto& sourcePoints = ball.sourcePoints;
    size_t num_points = points.size();

    if (num_points <= 1) return;

    for (size_t l = 0; l < num_points; ++l) {
        if (is_nan_inf(points[l].jacobi)) continue;

        T contrib_i = T(0);
        T contrib_j = T(0);

        // Neumann
        if (neumannPoints[l].isValid) {
            T g_i = ball.greenFunctionG(pt_i, neumannPoints[l].point, DIM);
            T g_j = ball.greenFunctionG(pt_j, neumannPoints[l].point, DIM);
            T jac = neumannPoints[l].jacobi;
            contrib_i += g_i * jac;
            contrib_j += g_j * jac;
        }

        // Source
        if (sourcePoints[l].isValid) {
            T g_i = ball.greenFunctionG(pt_i, sourcePoints[l].point, DIM);
            T g_j = ball.greenFunctionG(pt_j, sourcePoints[l].point, DIM);
            T jac = sourcePoints[l].jacobi;
            contrib_i += g_i * jac;
            contrib_j += g_j * jac;
        }

        // Dirichlet (Poisson kernel)
        {
            T pk_i = ball.getPossionKernel2(pt_i, l);
            T pk_j = ball.getPossionKernel2(pt_j, l);
            T val = points[l].value;
            T jac = points[l].jacobi;
            T weight = T(2.0 * M_PI);
            contrib_i += val * pk_i * jac * weight;
            contrib_j += val * pk_j * jac * weight;
        }

        T diff_contrib = contrib_j - contrib_i;

        if (is_nan(diff_contrib) || is_nan(contrib_i)) continue;

        point_count++;

        // 3. 更新 Cov(uᵢ, uⱼ−uᵢ) = E[(uᵢ−μᵢ)( (uⱼ−uᵢ) − μ_diff )]
        // std::cout << contrib_i << " " << diff_contrib << std::endl;
        // std::cout << iMean << " " << diffMean << std::endl; 
        T delta_cov = (contrib_i - iMean) * (diff_contrib - diffMean);
        cov_i_diff_M2 += delta_cov;
    }
}

template<typename T, size_t DIM>
void computeContributionDifferencesEnhanced(
    const zombie::CachesBall<T, DIM>& ball,
    // 注意：建议改为 const & 提高性能
    const zombie::Vector<DIM>& pt_i,
    const zombie::Vector<DIM>& pt_j,
    // --- 差值统计 ---
    T& diffMean,          // E[u_j - u_i]
    T& diffM2,            // 用于计算 Var[u_j - u_i]
    // --- 单独 u_j 统计 ---
    T& contribjMean,      // E[u_j]    ← 新增
    T& contribjM2,        // 用于计算 Var[u_j] ← 新增
        T& iMean,         
    T& iM2,
    int& point_count,     // 总样本数（共享）
    size_t i, size_t j,
    pcg32& sampler,
    const zombie::PDE<T, DIM>& pde
) {
    const auto& points = ball.points;
    const auto& neumannPoints = ball.neumannPoints;
    ball.neumannPoints;
    const auto& sourcePoints = ball.sourcePoints;
    size_t num_points = points.size();

    if (num_points <= 1) return;

    for (size_t l = 0; l < num_points; ++l) {
        if (is_nan_inf(points[l].jacobi)) {
            continue;
        }

        T contrib_i = T(0);
        T contrib_j = T(0);

        // Neumann
        if (neumannPoints[l].isValid) {
            T g_i = ball.greenFunctionG(pt_i, neumannPoints[l].point, DIM);
            T g_j = ball.greenFunctionG(pt_j, neumannPoints[l].point, DIM);
            T jac = neumannPoints[l].jacobi;
            contrib_i += g_i * jac;
            contrib_j += g_j * jac;
        }

        // Source
        if (sourcePoints[l].isValid) {
            T g_i = ball.greenFunctionG(pt_i, sourcePoints[l].point, DIM);
            T g_j = ball.greenFunctionG(pt_j, sourcePoints[l].point, DIM);
            T jac = sourcePoints[l].jacobi;
            contrib_i += g_i * jac;
            contrib_j += g_j * jac;
        }

        // Dirichlet (Poisson kernel)
        {
            T pk_i = ball.getPossionKernel2(pt_i, l);
            T pk_j = ball.getPossionKernel2(pt_j, l);
            T val = points[l].value;
            T jac = points[l].jacobi;
            T weight = T(2.0 * M_PI);
            contrib_i += val * pk_i * jac * weight;
            contrib_j += val * pk_j * jac * weight;
        }

        T diff_contrib = contrib_j - contrib_i;

        // NaN 检测（保留你原来的调试）
        if (is_nan(diff_contrib) || is_nan(contrib_j)) {
            std::cout << "NaN detected in contrib! i=" << i << " j=" << j << " l=" << l << std::endl;
            continue;
        }

        // === 更新统计量（Welford 在线算法）===
        point_count++;

        // 1. 更新 diff = u_j - u_i
        T delta_diff = diff_contrib - diffMean;
        diffMean += delta_diff / point_count;
        T delta_diff2 = diff_contrib - diffMean;
        diffM2 += delta_diff * delta_diff2;

        // 2. 更新 u_j 本身
        T delta_j = contrib_j - contribjMean;
        contribjMean += delta_j / point_count;
        T delta_j2 = contrib_j - contribjMean;
        contribjM2 += delta_j * delta_j2;

        // 2. 更新 u_j 本身
        T delta_i = contrib_i - iMean;
        iMean += delta_i / point_count;
        T delta_i2 = contrib_i - iMean;
        iM2 += delta_i * delta_i2;
    }
}

// template <typename T, size_t DIM>
// std::vector<size_t> getNeighborBallIndices(const typename zombie::SamplePoint<T, DIM>& point,
//                                         int i,
//                                           size_t gridRes,
//                                           T neighborDistance, const std::string& solve_slice = "none") {
//     std::vector<size_t> neighborIndices;

//     // 将连续坐标映射到网格索引
//     T gridStep = T(2.0) / gridRes; // 网格步长，假设坐标范围 [0, 1]
//     size_t z = i % gridRes;
//     size_t y = (i / gridRes) % gridRes;
//     size_t x = i / (gridRes * gridRes);            

//     // 边界检查
//     z = std::min(z, gridRes - 1);
//     y = std::min(y, gridRes - 1);
//     x = std::min(x, gridRes - 1);
//     z = std::max(z, size_t(0));
//     y = std::max(y, size_t(0));
//     x = std::max(x, size_t(0));

//     // 计算邻居范围，基于 neighborDistance
//     int radius = static_cast<int>(neighborDistance / gridStep) + 1; // 邻居半径
//     for (int dz = -radius; dz <= radius; ++dz) {
//         for (int dy = -radius; dy <= radius; ++dy) {
//             for (int dx = -radius; dx <= radius; ++dx) {
//                 int nz = z + dz;
//                 int ny = y + dy;
//                 int nx = x + dx;
//                 if (nz >= 0 && nz < (int)gridRes && ny >= 0 && ny < (int)gridRes && nx >= 0 && nx < (int)gridRes) {
//                     size_t index = nx * gridRes * gridRes + ny * gridRes + nz;
//                     //std::cout << radius << " " << index << std::endl;
//                     neighborIndices.push_back(index);
//                 }
//             }
//         }
//     }

//     return neighborIndices;
// }

template <typename T, size_t DIM>
std::vector<size_t> getNeighborBallIndices(const typename zombie::SamplePoint<T, DIM>& point,
                                         int i,
                                         size_t gridRes,
                                         T neighborDistance, const std::string& solve_slice = "none") {
    std::vector<size_t> neighborIndices;

    // 将连续坐标映射到网格索引
    T gridStep = T(2.0) / gridRes; 
    size_t z = i % gridRes;
    size_t y = (i / gridRes) % gridRes;
    size_t x = i / (gridRes * gridRes);

    if(solve_slice == "xy"){
        z = 0;
        y = i % gridRes;
        x = i / (gridRes);
    }else if(solve_slice == "xz"){
        z = i % gridRes;
        y = 0;
        x = i / (gridRes);
    }else if(solve_slice == "yz"){
        z = i % gridRes;
        y = i / (gridRes);
        x = 0;
    }

    // 计算邻居范围半径
    int radius = static_cast<int>(neighborDistance / gridStep) + 1;

    // 根据 solve_slice 确定每个维度的搜索区间
    // 默认全维度搜索 [-radius, radius]
    int r_dx_min = -radius, r_dx_max = radius;
    int r_dy_min = -radius, r_dy_max = radius;
    int r_dz_min = -radius, r_dz_max = radius;

    // 根据切片模式“冻结”不相关的维度
    if (solve_slice == "xy") {
        r_dz_min = 0; r_dz_max = 0; // 只在当前 z 层搜索
    } else if (solve_slice == "xz") {
        r_dy_min = 0; r_dy_max = 0; // 只在当前 y 层搜索
    } else if (solve_slice == "yz") {
        r_dx_min = 0; r_dx_max = 0; // 只在当前 x 层搜索
    }

    // 遍历确定的范围
    for (int dx = r_dx_min; dx <= r_dx_max; ++dx) {
        int nx = static_cast<int>(x) + dx;
        if (nx < 0 || nx >= (int)gridRes) continue;

        for (int dy = r_dy_min; dy <= r_dy_max; ++dy) {
            int ny = static_cast<int>(y) + dy;
            if (ny < 0 || ny >= (int)gridRes) continue;

            for (int dz = r_dz_min; dz <= r_dz_max; ++dz) {
                int nz = static_cast<int>(z) + dz;
                if (nz >= 0 && nz < (int)gridRes) {
                    // 重新映射回线性索引
                    size_t index = (size_t)nx * gridRes * gridRes + (size_t)ny * gridRes + (size_t)nz;
                    if(solve_slice == "xy"){
                        index = (size_t)nx * gridRes + (size_t)ny;
                    }else if(solve_slice == "xz"){
                        index = (size_t)nx * gridRes + (size_t)nz;
                    }else if(solve_slice == "yz"){
                        index = (size_t)ny * gridRes + (size_t)nz;
                    }
                    
                    neighborIndices.push_back(index);
                }
            }
        }
    }

    return neighborIndices;
}

template <typename T, size_t DIM>
std::vector<size_t> getNeighborBallIndices2D(const typename zombie::SamplePoint<T, DIM>& point,
                                            size_t i,
                                            size_t gridRes,
                                            T neighborDistance) {
    std::vector<size_t> neighborIndices;

    // 将连续坐标映射到网格索引
    T gridStep = T(1.0) / gridRes; // 网格步长，假设坐标范围 [0, 1]
    size_t y = i % gridRes;
    size_t x = i / gridRes;

    // 边界检查
    x = std::min(x, gridRes - 1);
    y = std::min(y, gridRes - 1);
    x = std::max(x, size_t(0));
    y = std::max(y, size_t(0));

    // 计算邻居范围，基于 neighborDistance
    int radius = static_cast<int>(neighborDistance / gridStep) + 1; // 邻居半径
    for (int dy = -radius; dy <= radius; ++dy) {
        for (int dx = -radius; dx <= radius; ++dx) {
            int nx = x + dx;
            int ny = y + dy;
            if (nx >= 0 && nx < (int)gridRes && ny >= 0 && ny < (int)gridRes) {
                size_t index = nx * gridRes + ny;
                neighborIndices.push_back(index);
            }
        }
    }

    return neighborIndices;
}

template<typename T, size_t DIM>
void computeCrossCovarianceBetweenTwoDifferences(
    const zombie::CachesBall<T, DIM>& ball,
    const zombie::Vector<DIM>& pt_i,
    const zombie::Vector<DIM>& pt_j,
    const zombie::Vector<DIM>& pt_k,
    // 已知两个方向的差值均值（从之前单方向计算得到）
    T diffMean_j,   // E[uⱼ − uᵢ]
    T diffMean_k,   // E[uₖ − uᵢ]
    // 输出：Cov(Δu_{ij}, Δu_{ik}) 的在线统计量
    T& cross_M2,
    int& sample_count,      // 必须和之前单方向计算时的 point_count 一致！
    size_t i, size_t j, size_t k,
    pcg32& sampler,
    const zombie::PDE<T, DIM>& pde
)
{
    const auto& points = ball.points;
    const auto& neumannPoints = ball.neumannPoints;
    const auto& sourcePoints = ball.sourcePoints;
    size_t num_points = points.size();

    if (num_points <= 1) return;

    sample_count = 0;
    cross_M2 = T(0);

    for (size_t l = 0; l < num_points; ++l) {
        if (is_nan_inf(points[l].jacobi)) continue;

        T contrib_i = T(0);
        T contrib_j = T(0);
        T contrib_k = T(0);

        // Neumann 边界
        if (neumannPoints[l].isValid) {
            T g_i = ball.greenFunctionG(pt_i, neumannPoints[l].point, DIM);
            T g_j = ball.greenFunctionG(pt_j, neumannPoints[l].point, DIM);
            T g_k = ball.greenFunctionG(pt_k, neumannPoints[l].point, DIM);
            T jac = neumannPoints[l].jacobi;
            contrib_i += g_i * jac;
            contrib_j += g_j * jac;
            contrib_k += g_k * jac;
        }

        // Source 项
        if (sourcePoints[l].isValid) {
            T g_i = ball.greenFunctionG(pt_i, sourcePoints[l].point, DIM);
            T g_j = ball.greenFunctionG(pt_j, sourcePoints[l].point, DIM);
            T g_k = ball.greenFunctionG(pt_k, sourcePoints[l].point, DIM);
            T jac = sourcePoints[l].jacobi;
            contrib_i += g_i * jac;
            contrib_j += g_j * jac;
            contrib_k += g_k * jac;
        }

        // Dirichlet (Poisson kernel)
        {
            T pk_i = ball.getPossionKernel2(pt_i, l);
            T pk_j = ball.getPossionKernel2(pt_j, l);
            T pk_k = ball.getPossionKernel2(pt_k, l);
            T val = points[l].value;
            T jac = points[l].jacobi;
            T weight = T(2.0 * M_PI);
            contrib_i += val * pk_i * jac * weight;
            contrib_j += val * pk_j * jac * weight;
            contrib_k += val * pk_k * jac * weight;
        }

        T diff_j = contrib_j - contrib_i;
        T diff_k = contrib_k - contrib_i;

        if (is_nan(diff_j) || is_nan(diff_k)) continue;

        sample_count++;

        // 在线更新 Cov(Δu_{ij}, Δu_{ik}) = E[ (Δu_{ij} - μ_j)(Δu_{ik} - μ_k) ]
        T deviation_j = diff_j - diffMean_j;
        T deviation_k = diff_k - diffMean_k;
        cross_M2 += deviation_j * deviation_k;
    }
}


#include <Eigen/Eigen>

#pragma once
#include <Eigen/Sparse>
#include <Eigen/SparseCore>
#include <fstream>

#include <fstream>
    #include <iomanip>
#include <fstream>
#include <Eigen/SparseCore>


// 保存稀疏矩阵到CSV: row,col,value 格式
void save_sparse_to_csv(const Eigen::SparseMatrix<float>& mat, const std::string& filename) {
    std::ofstream out(filename);
    if (!out) {
        throw std::runtime_error("Cannot open file: " + filename);
    }
    out << "row,col,value\n";  // 头部

    // 遍历非零元素
    for (int k = 0; k < mat.outerSize(); ++k) {
        for (Eigen::SparseMatrix<float>::InnerIterator it(mat, k); it; ++it) {
            out << it.row() << "," << it.col() << "," << it.value() << "\n";
        }
    }
    out.close();
}

// 从CSV读取稀疏矩阵
void load_sparse_from_csv(Eigen::SparseMatrix<float>& mat, const std::string& filename, int rows, int cols) {
    std::ifstream in(filename);
    if (!in) {
        throw std::runtime_error("Cannot open file: " + filename);
    }

    std::vector<Eigen::Triplet<float>> triplets;
    std::string line;
    std::getline(in, line);  // 跳过头部

    while (std::getline(in, line)) {
        std::stringstream ss(line);
        std::string token;
        int row, col;
        float value;

        std::getline(ss, token, ','); row = std::stoi(token);
        std::getline(ss, token, ','); col = std::stoi(token);
        std::getline(ss, token, ','); value = std::stof(token);

        triplets.emplace_back(row, col, value);
    }
    in.close();

    mat.resize(rows, cols);
    mat.setFromTriplets(triplets.begin(), triplets.end());
    mat.makeCompressed();
}

namespace zombie {
using SMat = Eigen::SparseMatrix<float>;
using DMat = Eigen::MatrixXf;
using SMat_D = Eigen::SparseMatrix<double>;
using DMat_D = Eigen::MatrixXd;

template <typename T, size_t DIM>
class GradientSolver {
private:
    SMat F;  // Diagonal matrix (N_valid + M) x (N_valid + M)
    SMat S;  // Matrix N_valid x (N_valid + M)
    DMat v;  // Vector (N_valid + M) x 1

    // Convert a DMat column vector to a diagonal sparse matrix
    SMat as_diagonal(const DMat& mat) {
        assert(mat.cols() == 1);
        SMat diagonal;
        diagonal.resize(mat.rows(), mat.rows());
        for (int i = 0; i < mat.rows(); i++) {
            diagonal.insert(i, i) = mat(i, 0);
        }
        return diagonal;
    }

public:


bool is_nan_inf(double value) {
    static_assert(std::is_floating_point_v<double>, 
                  "is_nan can only be used with floating point types");
    return (std::isnan(value) || std::isinf(value));
}

    // Build matrices F, S, and vector v for the Poisson system
    void build_matrix(const std::vector<PointData<T, DIM>>& solution,
                     const std::vector<Edge<T>>& edges) {
        size_t N_valid = solution.size();
        size_t M = edges.size();
        size_t total_size = N_valid + M;

        // Initialize F: (N_valid + M) x (N_valid + M) diagonal matrix
        std::vector<Eigen::Triplet<T>> F_triplets;
        F_triplets.reserve(total_size);
        double clamp = 1e-8;
        for (size_t i = 0; i < N_valid; ++i) {
            T var = solution[i].variance < clamp ? clamp : solution[i].variance;
            F_triplets.emplace_back(i, i, var);
        }
        for (size_t i = 0; i < M; ++i) {
            T var = edges[i].variance < clamp ? clamp : edges[i].variance;
            F_triplets.emplace_back(N_valid + i, N_valid + i, var);
        }
        F.resize(total_size, total_size);
        F.setFromTriplets(F_triplets.begin(), F_triplets.end());
        F.makeCompressed();

        // Initialize S: N_valid x (N_valid + M)
        std::vector<Eigen::Triplet<T>> S_triplets;
        S_triplets.reserve(N_valid + 2 * M); // N_valid for identity, 2*M for edges
        // First N_valid columns: identity matrix for α_i
        for (size_t i = 0; i < N_valid; ++i) {
            S_triplets.emplace_back(i, i, 1.0);
        }
        // Last M columns: -1 at i, +1 at j for β_ij
        for (size_t e = 0; e < M; ++e) {
            size_t i = edges[e].id1;
            size_t j = edges[e].id2;
            S_triplets.emplace_back(i, N_valid + e, -1.0);
            S_triplets.emplace_back(j, N_valid + e, 1.0);
        }
        S.resize(N_valid, total_size);
        S.setFromTriplets(S_triplets.begin(), S_triplets.end());
        S.makeCompressed();
    }

    // Build matrices F, S, and vector v for the Poisson system
    void build_v(const std::vector<PointData<T, DIM>>& solution,
                     const std::vector<Edge<T>>& edges) {
        size_t N_valid = solution.size();
        size_t M = edges.size();
        size_t total_size = N_valid + M;

        // Initialize v: (N_valid + M) x 1
        v.resize(total_size, 1);
        // First N_valid elements: pixel intensity estimates I_i
        for (size_t i = 0; i < N_valid; ++i) {
            v(i, 0) = solution[i].solution;
        }
        // Last M elements: gradient estimates Δ_ij
        for (size_t e = 0; e < M; ++e) {
            v(N_valid + e, 0) = edges[e].mean;
        }
    }

    // Solve the Poisson system using conjugate gradient
    std::vector<PointData<T, DIM>> solve_poisson(const std::vector<PointData<T, DIM>>& solution,
                                                const std::vector<Edge<T>>& edges,
                                                bool debug,
                                                size_t max_iter = 100000,
                                                T tol = 1e-16) {
                                                    std::cout << "test";
        if (solution.empty()) {
            std::cout << "No valid points provided, returning empty vector." << std::endl;
            return std::vector<PointData<T, DIM>>();
        }
        if(debug){
            std::cout << "Solving global system with " << solution.size() << " valid points." << std::endl;
        }

        // // Build matrices and vector
        // build_matrix(solution, edges);

        // Compute F^{-1} (diagonal matrix, so invert elements)
        SMat F_inv(F.rows(), F.cols());
        std::vector<Eigen::Triplet<T>> F_inv_triplets;
        F_inv_triplets.reserve(F.nonZeros());
        for (int k = 0; k < F.outerSize(); ++k) {
            for (typename SMat::InnerIterator it(F, k); it; ++it) {
                F_inv_triplets.emplace_back(it.row(), it.col(), 1.0 / it.value());
            }
        }
        F_inv.setFromTriplets(F_inv_triplets.begin(), F_inv_triplets.end());
        F_inv.makeCompressed();

        //save_sparse_to_csv(F_inv, "f_inv_sparse_simple_3.csv");

        //load_sparse_from_csv(F_inv, "f_inv_sparse_simple.csv", F_inv.rows(), F_inv.cols());

        // Compute A = S F^{-1} S^T
        SMat A = S * F_inv * S.transpose();

        // Compute b = S F^{-1} v
        DMat b = S * (F_inv * v);
        Eigen::initParallel();
        // Solve A u = b using conjugate gradient
        Eigen::ConjugateGradient<SMat, Eigen::Lower|Eigen::Upper> cg;
        cg.setMaxIterations(max_iter);
        cg.setTolerance(tol);
        cg.compute(A);
        DMat u = cg.solve(b);


        if(debug){
            std::cout << "CG solver info: " << cg.info() << std::endl;
            if (cg.info() == Eigen::Success) {
                std::cout << "CG converged after " << cg.iterations() << " iterations." << std::endl;
            } else if (cg.info() == Eigen::NoConvergence) {
                std::cout << "CG did not converge within " << max_iter << " iterations." << std::endl;
            } else {
                std::cout << "CG encountered an error." << std::endl;
            }
        }


        // Create new valid_solution with updated solution values
        std::vector<PointData<T, DIM>> valid_solution = solution;
        for (size_t i = 0; i < valid_solution.size(); ++i) {
            valid_solution[i].solution = u(i, 0);  // Update solution with solved u
        }

        return valid_solution;
    }
};

template <typename T, size_t DIM>
class StandardPoissonSolver2D {
public:
    // using DVec = Eigen::Matrix<T, Eigen::Dynamic, 1>;

private:
    SMat A;  // 系统矩阵 (N x N)
    DMat b;  // 右端向量 (N x 1)

    size_t N = 0;           // 像素数量
    T current_alpha = T(0); // 当前使用的 alpha

public:
    // 构造矩阵 A 和向量 b
    void build(
        const std::vector<PointData<T, DIM>>& solution,
        const std::vector<Edge<T>>& edges,
        T alpha = T(2.0))  // 屏蔽参数，可调
    {
        N = solution.size();
        // if (N == 0) {
        //     A.resize(0, 0);
        //     b.resize(0);
        //     return;
        // }

        current_alpha = alpha;

        // 可选：复制并排序 edges，提高缓存效率（不修改原 edges）
        std::vector<Edge<T>> edges_sorted = edges;
        std::sort(edges_sorted.begin(), edges_sorted.end(),
                  [](const Edge<T>& a, const Edge<T>& b) {
                      return a.id1 < b.id1 || (a.id1 == b.id1 && a.id2 < b.id2);
                  });

        std::vector<Eigen::Triplet<T>> triplets;
        triplets.reserve(N + 4 * edges.size());  // 粗略预估非零元数量

        b.resize(N, 1);
        b.setZero();

        // 1. 数据保真项：α ||I - I0||²
        for (size_t i = 0; i < N; ++i) {
            triplets.emplace_back(i, i, alpha);
            b(i) += alpha * solution[i].solution;
        }

        // 2. 梯度保真项：对每条边 (i→j, g) 添加 (I_j - I_i - g)²
        for (const auto& e : edges_sorted) {
            size_t i = e.id1;
            size_t j = e.id2;
            T g = e.mean;

            if (i >= N || j >= N) continue;

            triplets.emplace_back(i, i, T(1));
            triplets.emplace_back(j, j, T(1));
            triplets.emplace_back(i, j, T(-1));
            triplets.emplace_back(j, i, T(-1));

            b(i) -= g;
            b(j) += g;
        }

        // 构建稀疏矩阵 A
        A.resize(N, N);
        A.setFromTriplets(triplets.begin(), triplets.end());
        A.makeCompressed();
    }

    // 求解 Ax = b，返回重建图像
    std::vector<PointData<T, DIM>> solve_poisson(
        const std::vector<PointData<T, DIM>>& solution,
        const std::vector<Edge<T>>& edges,
        bool debug = false,
        size_t max_iter = 100000,
        T tol = T(1e-16))
    {
        if (solution.empty()) {
            return {};
        }

        // 第一次调用时自动 build（使用默认 alpha=0.1）
        //if (A.rows() == 0 || N != solution.size()) {
            build(solution, edges, T(2.0));
        //}

        if (debug) {
            std::cout << "Solving Poisson system: " << N << " variables, "
                      << A.nonZeros() << " non-zeros, alpha = " << current_alpha << "\n";
        }

        // 使用对称正定的共轭梯度求解器
        Eigen::ConjugateGradient<SMat, Eigen::Lower | Eigen::Upper> cg;
        cg.setMaxIterations(max_iter);
        cg.setTolerance(tol);
        cg.compute(A);

        if (cg.info() != Eigen::Success) {
            std::cerr << "CG decomposition failed!\n";
            return solution;  // 返回原图
        }

        DMat x = cg.solve(b);

        if (debug) {
            std::cout << "CG converged in " << cg.iterations()
                      << " iterations, final error = " << cg.error() << "\n";
        }

        // 更新结果
        std::vector<PointData<T, DIM>> result = solution;
        for (size_t i = 0; i < N; ++i) {
            result[i].solution = x(i);
        }

        return result;
    }
};

template <typename T, size_t DIM>
class GradientSolverEnhanced {
private:
    SMat F;  // Diagonal matrix (N_valid + M) x (N_valid + M)
    SMat S;  // Matrix N_valid x (N_valid + M)
    DMat v;  // Vector (N_valid + M) x 1
    SMat F_inv;
    SMat F_inv_transpose;

    // Convert a DMat column vector to a diagonal sparse matrix
    SMat as_diagonal(const DMat& mat) {
        assert(mat.cols() == 1);
        SMat diagonal;
        diagonal.resize(mat.rows(), mat.rows());
        for (int i = 0; i < mat.rows(); i++) {
            diagonal.insert(i, i) = mat(i, 0);
        }
        return diagonal;
    }

public:


    bool is_nan_inf(double value) {
        static_assert(std::is_floating_point_v<double>, 
                    "is_nan can only be used with floating point types");
        return (std::isnan(value) || std::isinf(value));
    }

void build_matrix(const std::vector<PointData<T, DIM>>& solution,
                  std::vector<Edge<T>> edges, 
                  bool debug, 
                  std::function<void(int, int)> reportProgress)
{
    const size_t N = solution.size();
    const size_t M = edges.size();

    // Step 1: 排序（必须）
    std::sort(edges.begin(), edges.end(), [](const Edge<T>& a, const Edge<T>& b) {
        return a.id1 < b.id1 || (a.id1 == b.id1 && a.id2 < b.id2);
    });

    // Step 2: 计算每个 block 的起始位置和大小
    std::vector<size_t> block_start(N + 1);
    std::vector<size_t> block_size(N);
    size_t idx = 0, e = 0;
    for (size_t i = 0; i < N; ++i) {
        block_start[i] = idx;
        size_t start_e = e;
        while (e < M && edges[e].id1 == i) ++e;
        block_size[i] = 1 + (e - start_e);
        idx += block_size[i];
    }
    block_start[N] = idx;
    const size_t total_size = idx;

    const T clamp = T(1e-8);
    const T clamp2 = T(1e8);
    // ==================== 终极方案：预分配 block 逆矩阵数组 ====================
    // 每个点一个 block 的逆矩阵（bs x bs）
    std::vector<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>> block_inverses(N);

    // 预分配内存，避免动态扩展
    for (size_t i = 0; i < N; ++i) {
        const size_t bs = block_size[i];
        block_inverses[i].resize(bs, bs);
        // 不需要 setZero()，后面会全覆盖
    }

    int count =0;

const bool use_multithreading = false;

auto build_block_preconditioner_lambda = [&](const tbb::blocked_range<size_t>& range)
{
    size_t local_e = 0;  // 每个线程独立扫描 edges

    for (size_t i = range.begin(); i < range.end(); ++i)
    {
        // 快进到当前点
        while (local_e < M && edges[local_e].id1 < i) ++local_e;

        const size_t bs = block_size[i];
        const size_t k = bs - 1;
        auto& A_inv = block_inverses[i];

        if (bs == 1)
        {
            T var = solution[i].variance < clamp ? clamp : solution[i].variance;
            A_inv(0,0) = T(1) / var;
            continue;
        }

        size_t edge_start_idx = local_e;
        while (local_e < M && edges[local_e].id1 == i) ++local_e;

        // ========== 构建局部协方差矩阵 A ==========
        Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> A(bs, bs);
        A.setZero();
        A(0,0) = solution[i].variance < clamp ? clamp : solution[i].variance;

        std::unordered_map<size_t, size_t> direction_to_position;
        for (size_t j = 0; j < k; ++j)
        {
            const auto& ed = edges[edge_start_idx + j];
            direction_to_position[ed.direction] = j;

            T var_e = ed.variance < clamp ? clamp : ed.variance;
            A(1+j, 1+j) = var_e;

            if (ed.covariance != T(0) && !is_nan_inf(static_cast<double>(ed.covariance)))
            {
                T cov = ed.covariance;
                if(cov >= 0 && cov < clamp){
                    cov = clamp;
                }else if(cov < 0 && cov > -clamp){
                    cov = -clamp;
                }
                // < clamp ? clamp : ed.covariance
                A(0, 1+j) = cov;
                A(1+j, 0) = cov;
            }
        }

        for (size_t j = 0; j < k; ++j)
        {
            const auto& ed = edges[edge_start_idx + j];
            for (size_t w = 0; w < ed.covariance_matrix.size(); ++w)
            {
                if (ed.covariance_matrix[w] == T(0)) continue;

                auto it = direction_to_position.find(w);
                if (it == direction_to_position.end()) continue;

                T cov_ij = ed.covariance_matrix[w];
                if(cov_ij >= 0 && cov_ij < clamp){
                    cov_ij = clamp;
                }else if(cov_ij < 0 && cov_ij > -clamp){
                    cov_ij = -clamp;
                }
                // < clamp ? clamp : ed.covariance_matrix[w];
                size_t pos_w = it->second;
                if(pos_w == j){
                    std::cout << "error covariance matrix diagonal element" << std::endl;
                }

                A(1 + j, 1 + pos_w) = cov_ij;
                A(1 + pos_w, 1 + j) = cov_ij;
            }
        }

        const T diag_epsilon = T(0.5);
        // 给A的对角元加上一个微小值，提升数值稳定性
        for (int d = 0; d < A.rows(); ++d)
        {
            A(d, d) += diag_epsilon * A(d, d);
        }

        // // 检测A是否有小于0的特征值
        // Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_check(A);
        // if (es_check.info() == Eigen::Success && es_check.eigenvalues().minCoeff() < 0)
        // {   
        //     std::cout << "Block " << i << " has negative eigenvalues before inversion:" << std::endl;
        //     std::cout << es_check.eigenvalues().minCoeff() << std::endl;
        //     std::cout << A << std::endl;
        // }
        // if(i > 950 && i < 1000){
        //            std::cout << "Block " << i << " A matrix:\n" << A << std::endl; 
        // }


        // ========== 求逆 ==========
        if (bs <= 8)
        {
            A_inv = A.template selfadjointView<Eigen::Lower>()
                           .llt()
                           .solve(Eigen::Matrix<T,Eigen::Dynamic,Eigen::Dynamic>::Identity(bs, bs));
            if (!A_inv.allFinite()) {
                    A_inv = A.colPivHouseholderQr().inverse();
                }
        }
        else
        {
            Eigen::LDLT<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>> ldlt(A);
            if (ldlt.info() == Eigen::Success && ldlt.isPositive())
                A_inv = ldlt.solve(Eigen::Matrix<T,Eigen::Dynamic,Eigen::Dynamic>::Identity(bs, bs));
            else
                A_inv = A.partialPivLu().inverse();
        }
        // if(i > 950 && i < 1000){
        //     std::cout << "Block " << i << " A_inv matrix:\n" << A_inv << std::endl;
        // }


        // 数值裁剪
        for (int r = 0; r < A_inv.rows(); ++r)
            for (int c = 0; c < A_inv.cols(); ++c)
            {
                T& val = A_inv(r, c);
                if (!std::isfinite(val)) val = T(0);
                if (val > clamp2) val = clamp2;
                else if (val < -clamp2) val = -clamp2;
            }

        // 负特征值退化处理
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(A_inv);
        // if(i > 950 && i < 1000){
        //     std::cout << es.eigenvalues().minCoeff() << " " << es.eigenvalues().maxCoeff() << std::endl;
        // }
        
        if (es.info() == Eigen::Success && (es.eigenvalues().minCoeff() < 1e-10 || es.eigenvalues().maxCoeff() > 1e10))
        {   
            // if(es.eigenvalues().minCoeff() < 0){
            //     std::cout << "errorrrrrr" << std::endl;
            // }
            // std::cout << "A before correction:" << std::endl;
            // std::cout << A << std::endl;
            // std::cout << "A_inv" << std::endl;
            // std::cout << A_inv << std::endl;
            //if(i > 0 && i < 10){
                //std::cout << es.eigenvalues().minCoeff() << std::endl;
            //}
            A_inv.setZero();
            A_inv(0,0) = T(1) / (solution[i].variance < clamp ? clamp : solution[i].variance);
            for (size_t j = 0; j < k; ++j)
            {
                const auto& ed = edges[edge_start_idx + j];
                T var_e = ed.variance < clamp ? clamp : ed.variance;
                A_inv(1+j, 1+j) = T(1) / var_e;
            }
            #pragma omp atomic
            count += 1;
        }

        if (reportProgress && (i + 1) % 1024 == 0)
            reportProgress(1024, tbb::this_task_arena::current_thread_index());
    }
};

auto start = std::chrono::high_resolution_clock::now();

// ====================== 真正执行的地方 ======================
if (use_multithreading)
{
    std::cout << "[Preconditioner] Using MULTI-threaded mode\n";
    tbb::parallel_for(tbb::blocked_range<size_t>(0, N, 512),
                      build_block_preconditioner_lambda);
}
else
{
    std::cout << "[Preconditioner] Using SINGLE-threaded mode (perfect for debugging)\n";
    // 直接调用 lambda，强制单线程
    build_block_preconditioner_lambda(tbb::blocked_range<size_t>(0, N));
}
auto end = std::chrono::high_resolution_clock::now();
std::chrono::duration<double, std::milli> elapsed = end - start;

std::cout << "[Preconditioner] Build time: " 
          << elapsed.count() << " ms\n";
    // ==================== 最后一次性组装全局 F_inv（单线程，极快） ====================
    F_inv.resize(total_size, total_size);
    
    // 预估非零元数量（每个 block 最多 bs*bs）
    size_t estimated_nnz = 0;
    for (size_t i = 0; i < N; ++i) {
        estimated_nnz += block_size[i] * block_size[i];
    }
    F_inv.reserve(std::min(estimated_nnz, total_size * 10));  // 安全上限

    std::vector<Eigen::Triplet<T>> triplets;
    triplets.reserve(estimated_nnz);

    for (size_t i = 0; i < N; ++i) {
        const auto& A_inv = block_inverses[i];
        const size_t start = block_start[i];
        const size_t bs = block_size[i];

        for (size_t p = 0; p < bs; ++p) {
            for (size_t q = 0; q < bs; ++q) {
                T val = A_inv(p, q);
                if (std::abs(val) > T(1e-12)) {
                    triplets.emplace_back(start + p, start + q, val);
                }
            }
        }
        // std::cout << "A" << std::endl;
        // std::cout << A_inv << std::endl;
    }

    F_inv.setFromTriplets(triplets.begin(), triplets.end());
    F_inv.makeCompressed();
    //save_sparse_to_csv(F_inv, "f_inv_sparse_3.csv");

//load_sparse_from_csv(F_inv, "f_inv_sparse.csv", F_inv.rows(), F_inv.cols());

    std::cout << "Number of blocks with negative eigenvalues corrected: " << count << " out of " << N << std::endl;
    // （可选）F_inv_transpose = F_inv.transpose(); 更高效的做法
    F_inv_transpose = F_inv.transpose();
    F_inv_transpose.makeCompressed();

    // ==================== 后续构建 edge_col / S / v （保持不变） ====================
    std::vector<size_t> edge_col(M);
    e = 0;
    for (size_t i = 0; i < N; ++i) {
        size_t base = block_start[i];
        size_t local_idx = 0;
        while (e < M && edges[e].id1 == i) {
            edge_col[e] = base + 1 + local_idx++;
            ++e;
        }
    }

    std::vector<Eigen::Triplet<T>> S_triplets;
    S_triplets.reserve(N + 2 * M);
    e = 0;
    for (size_t i = 0; i < N; ++i) {
        S_triplets.emplace_back(i, block_start[i], T(1));
        while (e < M && edges[e].id1 == i) {
            size_t j = edges[e].id2;
            size_t col = edge_col[e];
            S_triplets.emplace_back(i, col, T(-1));
            S_triplets.emplace_back(j, col, T(1));
            ++e;
        }
    }
    S.resize(N, total_size);
    S.setFromTriplets(S_triplets.begin(), S_triplets.end());
    S.makeCompressed();

    v.resize(total_size, 1);
    v.setZero();
    e = 0;
    for (size_t i = 0; i < N; ++i) {
        v.coeffRef(block_start[i], 0) = solution[i].solution;
        while (e < M && edges[e].id1 == i) {
            v.coeffRef(edge_col[e], 0) = edges[e].mean;
            ++e;
        }
    }

    if (debug) {
        std::cout << "build_matrix done! F_inv: " << F_inv.rows() << "x" << F_inv.cols()
                  << " nnz=" << F_inv.nonZeros() << ", total_size=" << total_size << std::endl;
    }
}

    // Solve the Poisson system using conjugate gradient
    std::vector<PointData<T, DIM>> solve_poisson(const std::vector<PointData<T, DIM>>& solution,
                                                const std::vector<Edge<T>>& edges,
                                                bool debug,std::function<void(int, int)> reportProgress,
                                                size_t max_iter = 8000,
                                                T tol = 1e-16) {
        if (solution.empty()) {
            std::cout << "No valid points provided, returning empty vector." << std::endl;
            return std::vector<PointData<T, DIM>>();
        }
        if(debug){
            std::cout << "Solving global system with " << solution.size() << " valid points." << std::endl;
        }

        // Build matrices and vector
        build_matrix(solution, edges, debug, reportProgress);

        SMat A = S * F_inv * S.transpose();

        // Compute b = S F^{-1} v
        DMat b = S * (F_inv * v);
        Eigen::initParallel();

        // 注意：这里直接把 IncompleteCholesky 作为第2个模板参数
        using CG_t = Eigen::ConjugateGradient<SMat, Eigen::Lower|Eigen::Upper, 
                                            Eigen::IncompleteCholesky<float>>;

        CG_t cg;
        cg.setMaxIterations(max_iter);
        cg.setTolerance(tol);
        cg.compute(A);
        cg.preconditioner().compute(A);    // 手动触发 IC 分解
        DMat u = cg.solve(b);

        if(debug){
            std::cout << "CG solver info: " << cg.info() << std::endl;
            if (cg.info() == Eigen::Success) {
                std::cout << "CG converged after " << cg.iterations() << " iterations." << std::endl;
            } else if (cg.info() == Eigen::NoConvergence) {
                std::cout << "CG did not converge within " << max_iter << " iterations." << std::endl;
            } else {
                std::cout << "CG encountered an error." << std::endl;
            }
        }


        // Create new valid_solution with updated solution values
        std::vector<PointData<T, DIM>> valid_solution = solution;
        for (size_t i = 0; i < valid_solution.size(); ++i) {
            valid_solution[i].solution = u(i, 0);  // Update solution with solved u
        }

        return valid_solution;
    }
};

template <typename T, size_t DIM>
class GradientSolverEnhanced2 {
private:
    SMat F;  // Diagonal matrix (N_valid + M) x (N_valid + M)
    SMat S;  // Matrix N_valid x (N_valid + M)
    DMat v;  // Vector (N_valid + M) x 1
    SMat F_inv;
    SMat F_inv_transpose;

    // Convert a DMat column vector to a diagonal sparse matrix
    SMat as_diagonal(const DMat& mat) {
        assert(mat.cols() == 1);
        SMat diagonal;
        diagonal.resize(mat.rows(), mat.rows());
        for (int i = 0; i < mat.rows(); i++) {
            diagonal.insert(i, i) = mat(i, 0);
        }
        return diagonal;
    }

public:


    bool is_nan_inf(double value) {
        static_assert(std::is_floating_point_v<double>, 
                    "is_nan can only be used with floating point types");
        return (std::isnan(value) || std::isinf(value));
    }

void build_matrix(const std::vector<PointData<T, DIM>>& solution,
                  std::vector<Edge<T>> edges, 
                  bool debug, 
                  std::function<void(int, int)> reportProgress)
{
    const size_t N = solution.size();
    const size_t M = edges.size();

    // Step 1: 排序（必须）
    std::sort(edges.begin(), edges.end(), [](const Edge<T>& a, const Edge<T>& b) {
        return a.id1 < b.id1 || (a.id1 == b.id1 && a.id2 < b.id2);
    });

    // Step 2: 计算每个 block 的起始位置和大小
    std::vector<size_t> block_start(N + 1);
    std::vector<size_t> block_size(N);
    size_t idx = 0, e = 0;
    for (size_t i = 0; i < N; ++i) {
        block_start[i] = idx;
        size_t start_e = e;
        while (e < M && edges[e].id1 == i) ++e;
        block_size[i] = 1 + (e - start_e);
        idx += block_size[i];
    }
    block_start[N] = idx;
    const size_t total_size = idx;

    const T clamp = T(1e-8);
    const T clamp2 = T(1e8);
    // ==================== 终极方案：预分配 block 逆矩阵数组 ====================
    // 每个点一个 block 的逆矩阵（bs x bs）
    std::vector<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>> block_inverses(N);

    // 预分配内存，避免动态扩展
    for (size_t i = 0; i < N; ++i) {
        const size_t bs = block_size[i];
        block_inverses[i].resize(bs, bs);
        // 不需要 setZero()，后面会全覆盖
    }

    int count =0;

const bool use_multithreading = true;

auto build_block_preconditioner_lambda = [&](const tbb::blocked_range<size_t>& range)
{
    size_t local_e = 0;  // 每个线程独立扫描 edges

    for (size_t i = range.begin(); i < range.end(); ++i)
    {
        // 快进到当前点
        while (local_e < M && edges[local_e].id1 < i) ++local_e;

        const size_t bs = block_size[i];
        const size_t k = bs - 1;
        auto& A_inv = block_inverses[i];

        if (bs == 1)
        {
            T var = solution[i].variance < clamp ? clamp : solution[i].variance;
            A_inv(0,0) = T(1) / var;
            continue;
        }

        size_t edge_start_idx = local_e;
        while (local_e < M && edges[local_e].id1 == i) ++local_e;

        // ========== 构建局部协方差矩阵 A ==========
        Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> A(bs, bs);
        A.setZero();
        A(0,0) = solution[i].variance < clamp ? clamp : solution[i].variance;

        std::unordered_map<size_t, size_t> direction_to_position;
        for (size_t j = 0; j < k; ++j)
        {
            const auto& ed = edges[edge_start_idx + j];
            direction_to_position[ed.direction] = j;

            T var_e = ed.variance < clamp ? clamp : ed.variance;
            A(1+j, 1+j) = var_e;

            if (ed.covariance != T(0) && !is_nan_inf(static_cast<double>(ed.covariance)))
            {
                T cov = ed.covariance;
                if(cov >= 0 && cov < clamp){
                    cov = clamp;
                }else if(cov < 0 && cov > -clamp){
                    cov = -clamp;
                }
                // < clamp ? clamp : ed.covariance
                A(0, 1+j) = cov;
                A(1+j, 0) = cov;
            }
        }

        for (size_t j = 0; j < k; ++j)
        {
            const auto& ed = edges[edge_start_idx + j];
            for (size_t w = 0; w < ed.covariance_matrix.size(); ++w)
            {
                if (ed.covariance_matrix[w] == T(0)) continue;

                auto it = direction_to_position.find(w);
                if (it == direction_to_position.end()) continue;

                T cov_ij = ed.covariance_matrix[w];
                if(cov_ij >= 0 && cov_ij < clamp){
                    cov_ij = clamp;
                }else if(cov_ij < 0 && cov_ij > -clamp){
                    cov_ij = -clamp;
                }
                // < clamp ? clamp : ed.covariance_matrix[w];
                size_t pos_w = it->second;
                if(pos_w == j){
                    std::cout << "error covariance matrix diagonal element" << std::endl;
                }

                A(1 + j, 1 + pos_w) = cov_ij;
                A(1 + pos_w, 1 + j) = cov_ij;
            }
        }

        const T diag_epsilon = T(0.5);
        // 给A的对角元加上一个微小值，提升数值稳定性
        for (int d = 0; d < A.rows(); ++d)
        {
            A(d, d) += diag_epsilon * A(d, d);
        }

        // // 检测A是否有小于0的特征值
        // Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_check(A);
        // if (es_check.info() == Eigen::Success && es_check.eigenvalues().minCoeff() < 0)
        // {   
        //     std::cout << "Block " << i << " has negative eigenvalues before inversion:" << std::endl;
        //     std::cout << es_check.eigenvalues().minCoeff() << std::endl;
        //     std::cout << A << std::endl;
        // }
        // if(i > 950 && i < 1000){
        //            std::cout << "Block " << i << " A matrix:\n" << A << std::endl; 
        // }


        // ========== 求逆 ==========
        if (bs <= 8)
        {
            A_inv = A.template selfadjointView<Eigen::Lower>()
                           .llt()
                           .solve(Eigen::Matrix<T,Eigen::Dynamic,Eigen::Dynamic>::Identity(bs, bs));
            if (!A_inv.allFinite()) {
                    A_inv = A.colPivHouseholderQr().inverse();
                }
        }
        else
        {
            Eigen::LDLT<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>> ldlt(A);
            if (ldlt.info() == Eigen::Success && ldlt.isPositive())
                A_inv = ldlt.solve(Eigen::Matrix<T,Eigen::Dynamic,Eigen::Dynamic>::Identity(bs, bs));
            else
                A_inv = A.partialPivLu().inverse();
        }
        // if(i > 950 && i < 1000){
        //     std::cout << "Block " << i << " A_inv matrix:\n" << A_inv << std::endl;
        // }


        // 数值裁剪
        for (int r = 0; r < A_inv.rows(); ++r)
            for (int c = 0; c < A_inv.cols(); ++c)
            {
                T& val = A_inv(r, c);
                if (!std::isfinite(val)) val = T(0);
                if (val > clamp2) val = clamp2;
                else if (val < -clamp2) val = -clamp2;
            }

        // 负特征值退化处理
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(A_inv);
        // if(i > 950 && i < 1000){
        //     std::cout << es.eigenvalues().minCoeff() << " " << es.eigenvalues().maxCoeff() << std::endl;
        // }
        
        if (es.info() == Eigen::Success && (es.eigenvalues().minCoeff() < 1e-10 || es.eigenvalues().maxCoeff() > 1e10))
        {   
            // if(es.eigenvalues().minCoeff() < 0){
            //     std::cout << "errorrrrrr" << std::endl;
            // }
            // std::cout << "A before correction:" << std::endl;
            // std::cout << A << std::endl;
            // std::cout << "A_inv" << std::endl;
            // std::cout << A_inv << std::endl;
            //if(i > 0 && i < 10){
                //std::cout << es.eigenvalues().minCoeff() << std::endl;
            //}
            A_inv.setZero();
            A_inv(0,0) = T(1) / (solution[i].variance < clamp ? clamp : solution[i].variance);
            for (size_t j = 0; j < k; ++j)
            {
                const auto& ed = edges[edge_start_idx + j];
                T var_e = ed.variance < clamp ? clamp : ed.variance;
                A_inv(1+j, 1+j) = T(1) / var_e;
            }
            #pragma omp atomic
            count += 1;
        }

        if (reportProgress && (i + 1) % 1024 == 0)
            reportProgress(1024, tbb::this_task_arena::current_thread_index());
    }
};

auto start = std::chrono::high_resolution_clock::now();

// ====================== 真正执行的地方 ======================
if (use_multithreading)
{
    std::cout << "[Preconditioner] Using MULTI-threaded mode\n";
    tbb::parallel_for(tbb::blocked_range<size_t>(0, N, 512),
                      build_block_preconditioner_lambda);
}
else
{
    std::cout << "[Preconditioner] Using SINGLE-threaded mode (perfect for debugging)\n";
    // 直接调用 lambda，强制单线程
    build_block_preconditioner_lambda(tbb::blocked_range<size_t>(0, N));
}
auto end = std::chrono::high_resolution_clock::now();
std::chrono::duration<double, std::milli> elapsed = end - start;

std::cout << "[Preconditioner] Build time: " 
          << elapsed.count() << " ms\n";
    // ==================== 最后一次性组装全局 F_inv（单线程，极快） ====================
    F_inv.resize(total_size, total_size);
    
    // 预估非零元数量（每个 block 最多 bs*bs）
    size_t estimated_nnz = 0;
    for (size_t i = 0; i < N; ++i) {
        estimated_nnz += block_size[i] * block_size[i];
    }
    F_inv.reserve(std::min(estimated_nnz, total_size * 10));  // 安全上限

    std::vector<Eigen::Triplet<T>> triplets;
    triplets.reserve(estimated_nnz);

    for (size_t i = 0; i < N; ++i) {
        const auto& A_inv = block_inverses[i];
        const size_t start = block_start[i];
        const size_t bs = block_size[i];

        for (size_t p = 0; p < bs; ++p) {
            for (size_t q = 0; q < bs; ++q) {
                T val = A_inv(p, q);
                if (std::abs(val) > T(1e-12)) {
                    triplets.emplace_back(start + p, start + q, val);
                }
            }
        }
        // std::cout << "A" << std::endl;
        // std::cout << A_inv << std::endl;
    }

    F_inv.setFromTriplets(triplets.begin(), triplets.end());
    F_inv.makeCompressed();
    //save_sparse_to_csv(F_inv, "f_inv_sparse_3.csv");

//load_sparse_from_csv(F_inv, "f_inv_sparse.csv", F_inv.rows(), F_inv.cols());

    std::cout << "Number of blocks with negative eigenvalues corrected: " << count << " out of " << N << std::endl;
    // （可选）F_inv_transpose = F_inv.transpose(); 更高效的做法
    F_inv_transpose = F_inv.transpose();
    F_inv_transpose.makeCompressed();

    // ==================== 后续构建 edge_col / S / v （保持不变） ====================
    std::vector<size_t> edge_col(M);
    e = 0;
    for (size_t i = 0; i < N; ++i) {
        size_t base = block_start[i];
        size_t local_idx = 0;
        while (e < M && edges[e].id1 == i) {
            edge_col[e] = base + 1 + local_idx++;
            ++e;
        }
    }

    std::vector<Eigen::Triplet<T>> S_triplets;
    S_triplets.reserve(N + 2 * M);
    e = 0;
    for (size_t i = 0; i < N; ++i) {
        S_triplets.emplace_back(i, block_start[i], T(1));
        while (e < M && edges[e].id1 == i) {
            size_t j = edges[e].id2;
            size_t col = edge_col[e];
            S_triplets.emplace_back(i, col, T(-1));
            S_triplets.emplace_back(j, col, T(1));
            ++e;
        }
    }
    S.resize(N, total_size);
    S.setFromTriplets(S_triplets.begin(), S_triplets.end());
    S.makeCompressed();

    v.resize(total_size, 1);
    v.setZero();
    e = 0;
    for (size_t i = 0; i < N; ++i) {
        v.coeffRef(block_start[i], 0) = solution[i].solution;
        while (e < M && edges[e].id1 == i) {
            v.coeffRef(edge_col[e], 0) = edges[e].mean;
            ++e;
        }
    }

    if (debug) {
        std::cout << "build_matrix done! F_inv: " << F_inv.rows() << "x" << F_inv.cols()
                  << " nnz=" << F_inv.nonZeros() << ", total_size=" << total_size << std::endl;
    }
}

    // Solve the Poisson system using conjugate gradient
    std::vector<PointData<T, DIM>> solve_poisson(const std::vector<PointData<T, DIM>>& solution,
                                                const std::vector<Edge<T>>& edges,
                                                bool debug,std::function<void(int, int)> reportProgress,
                                                size_t max_iter = 8000,
                                                T tol = 1e-16) {
        if (solution.empty()) {
            std::cout << "No valid points provided, returning empty vector." << std::endl;
            return std::vector<PointData<T, DIM>>();
        }
        if(debug){
            std::cout << "Solving global system with " << solution.size() << " valid points." << std::endl;
        }

        // Build matrices and vector
        build_matrix(solution, edges, debug, reportProgress);

        SMat A = S * F_inv * S.transpose();

        // Compute b = S F^{-1} v
        DMat b = S * (F_inv * v);
        Eigen::initParallel();

        // 注意：这里直接把 IncompleteCholesky 作为第2个模板参数
        using CG_t = Eigen::ConjugateGradient<SMat, Eigen::Lower|Eigen::Upper, 
                                            Eigen::IncompleteCholesky<float>>;

        CG_t cg;
        cg.setMaxIterations(max_iter);
        cg.setTolerance(tol);
        cg.compute(A);
        cg.preconditioner().compute(A);    // 手动触发 IC 分解
        DMat u = cg.solve(b);

        if(debug){
            std::cout << "CG solver info: " << cg.info() << std::endl;
            if (cg.info() == Eigen::Success) {
                std::cout << "CG converged after " << cg.iterations() << " iterations." << std::endl;
            } else if (cg.info() == Eigen::NoConvergence) {
                std::cout << "CG did not converge within " << max_iter << " iterations." << std::endl;
            } else {
                std::cout << "CG encountered an error." << std::endl;
            }
        }


        // Create new valid_solution with updated solution values
        std::vector<PointData<T, DIM>> valid_solution = solution;
        for (size_t i = 0; i < valid_solution.size(); ++i) {
            valid_solution[i].solution = u(i, 0);  // Update solution with solved u
        }

        return valid_solution;
    }
};

} // zombie

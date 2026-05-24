#include <Eigen/Eigen>

#pragma once
#include <Eigen/Sparse>
#include <Eigen/SparseCore>
#include <fstream>

#include <fstream>
    #include <iomanip>
#include <fstream>
#include <Eigen/SparseCore>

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

} // zombie

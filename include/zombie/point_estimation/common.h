// This file provides various convenience structs and enums to specify settings
// and extract outputs from the algorithms implemented in Zombie. Specifically, in
// addition to the PDE and GeometricQueries interfaces, the user should populate, via
// their constructors, the WalkSettings and SamplePoint structs for the walk-on-spheres
// and walk-on-stars algorithms. For each SamplePoint where the PDE is to be solved,
// the SampleStatistics struct can be used to query the estimated solution, gradient,
// and other statistics.

#pragma once

#include <zombie/core/pde.h>
#include <zombie/core/geometric_queries.h>
#include <zombie/core/distributions.h>

#define RADIUS_SHRINK_PERCENTAGE 0.99f

namespace zombie {

struct WalkSettings {
    // constructors
    WalkSettings(float epsilonShellForAbsorbingBoundary_,
                 float epsilonShellForReflectingBoundary_,
                 int maxWalkLength_, bool solveDoubleSided_):
                 epsilonShellForAbsorbingBoundary(epsilonShellForAbsorbingBoundary_),
                 epsilonShellForReflectingBoundary(epsilonShellForReflectingBoundary_),
                 silhouettePrecision(1e-3f),
                 russianRouletteThreshold(0.0f),
                 splittingThreshold(std::numeric_limits<float>::max()),
                 maxWalkLength(maxWalkLength_),
                 stepsBeforeApplyingTikhonov(maxWalkLength_),
                 stepsBeforeUsingMaximalSpheres(maxWalkLength_),
                 solveDoubleSided(solveDoubleSided_),
                 useGradientControlVariates(true),
                 useGradientAntitheticVariates(true),
                 useCosineSamplingForDerivatives(false),
                 ignoreAbsorbingBoundaryContribution(false),
                 ignoreReflectingBoundaryContribution(false),
                 ignoreSourceContribution(false),
                 printLogs(false) {}
    WalkSettings(float epsilonShellForAbsorbingBoundary_,
                 float epsilonShellForReflectingBoundary_,
                 float silhouettePrecision_, float russianRouletteThreshold_,
                 float splittingThreshold_, int maxWalkLength_,
                 int stepsBeforeApplyingTikhonov_, int stepsBeforeUsingMaximalSpheres_,
                 bool solveDoubleSided_, bool useGradientControlVariates_,
                 bool useGradientAntitheticVariates_, bool useCosineSamplingForDerivatives_,
                 bool ignoreAbsorbingBoundaryContribution_, bool ignoreReflectingBoundaryContribution_,
                 bool ignoreSourceContribution_, bool printLogs_):
                 epsilonShellForAbsorbingBoundary(epsilonShellForAbsorbingBoundary_),
                 epsilonShellForReflectingBoundary(epsilonShellForReflectingBoundary_),
                 silhouettePrecision(silhouettePrecision_),
                 russianRouletteThreshold(russianRouletteThreshold_),
                 splittingThreshold(splittingThreshold_),
                 maxWalkLength(maxWalkLength_),
                 stepsBeforeApplyingTikhonov(stepsBeforeApplyingTikhonov_),
                 stepsBeforeUsingMaximalSpheres(stepsBeforeUsingMaximalSpheres_),
                 solveDoubleSided(solveDoubleSided_),
                 useGradientControlVariates(useGradientControlVariates_),
                 useGradientAntitheticVariates(useGradientAntitheticVariates_),
                 useCosineSamplingForDerivatives(useCosineSamplingForDerivatives_),
                 ignoreAbsorbingBoundaryContribution(ignoreAbsorbingBoundaryContribution_),
                 ignoreReflectingBoundaryContribution(ignoreReflectingBoundaryContribution_),
                 ignoreSourceContribution(ignoreSourceContribution_),
                 printLogs(printLogs_) {}

    // members
    float epsilonShellForAbsorbingBoundary;
    float epsilonShellForReflectingBoundary;
    float silhouettePrecision;
    float russianRouletteThreshold;
    float splittingThreshold;
    int maxWalkLength;
    int stepsBeforeApplyingTikhonov;
    int stepsBeforeUsingMaximalSpheres;
    bool solveDoubleSided; // NOTE: this flag should be set to true if the domain is not watertight
    bool useGradientControlVariates;
    bool useGradientAntitheticVariates;
    bool useCosineSamplingForDerivatives;
    bool ignoreAbsorbingBoundaryContribution;
    bool ignoreReflectingBoundaryContribution;
    bool ignoreSourceContribution;
    bool printLogs;
};

template <typename T, size_t DIM>
struct WalkState {
    // constructors
    WalkState(): greensFn(nullptr),
                 totalReflectingBoundaryContribution(0.0f),
                 totalSourceContribution(0.0f),
                 firstReflectingBoundaryContribution(0.0f),
                 firstSourceContribution(0.0f),
                 currentPt(Vector<DIM>::Zero()),
                 currentNormal(Vector<DIM>::Zero()),
                 prevDirection(Vector<DIM>::Zero()),
                 prevDistance(0.0f), throughput(1.0f),
                 walkLength(0), onReflectingBoundary(false) {}
    WalkState(const Vector<DIM>& currentPt_, const Vector<DIM>& currentNormal_,
              const Vector<DIM>& prevDirection_, float prevDistance_, float throughput_,
              int walkLength_, bool onReflectingBoundary_):
              greensFn(nullptr),
              totalReflectingBoundaryContribution(0.0f),
              totalSourceContribution(0.0f),
            firstReflectingBoundaryContribution(0.0f),
                firstSourceContribution(0.0f),
              currentPt(currentPt_),
              currentNormal(currentNormal_),
              prevDirection(prevDirection_),
              prevDistance(prevDistance_),
              throughput(throughput_),
              walkLength(walkLength_),
              onReflectingBoundary(onReflectingBoundary_) {}

    // members
    std::shared_ptr<GreensFnBall<DIM>> greensFn;
    T totalReflectingBoundaryContribution;
    T totalSourceContribution;
    T firstReflectingBoundaryContribution;
    T firstSourceContribution;
    Vector<DIM> currentPt;
    Vector<DIM> currentNormal;
    Vector<DIM> prevDirection;
    float prevDistance;
    float throughput;
    int walkLength;
    bool onReflectingBoundary;
};

enum class WalkCompletionCode {
    ReachedAbsorbingBoundary,
    TerminatedWithRussianRoulette,
    ExceededMaxWalkLength,
    EscapedDomain
};

// NOTE: For data with multiple channels (e.g., 2D or 3D positions, rgb etc.),
// use Eigen::Array<float, CHANNELS, 1> (in place of Eigen::Matrix<float, CHANNELS, 1>)
// as it supports component wise operations
template <typename T, size_t DIM>
class SampleStatistics {
public:
    // constructor
    SampleStatistics() {
        reset();
    }

    // resets statistics
    void reset() {
        solutionMean = T(0.0f);
        solutionM2 = T(0.0f);
        for (int i = 0; i < DIM; i++) {
            gradientMean[i] = T(0.0f);
            gradientM2[i] = T(0.0f);
        }
        totalFirstSourceContribution = T(0.0f);
        totalDerivativeContribution = T(0.0f);
        nSolutionEstimates = 0;
        nGradientEstimates = 0;
        totalWalkLength = 0;
        totalSplits = 0;
    }

    // adds solution estimate to running sum
    void addSolutionEstimate(const T& estimate) {
        nSolutionEstimates += 1;
        update(estimate, solutionMean, solutionM2, nSolutionEstimates);
    }

    // adds gradient estimate to running sum
    void addGradientEstimate(const T *boundaryEstimate, const T *sourceEstimate) {
        nGradientEstimates += 1;
        for (int i = 0; i < DIM; i++) {
            update(boundaryEstimate[i] + sourceEstimate[i], gradientMean[i],
                   gradientM2[i], nGradientEstimates);
        }
    }

    // adds gradient estimate to running sum
    void addGradientEstimate(const T *estimate) {
        nGradientEstimates += 1;
        for (int i = 0; i < DIM; i++) {
            update(estimate[i], gradientMean[i], gradientM2[i], nGradientEstimates);
        }
    }

    // adds source contribution for the first step to running sum
    void addFirstSourceContribution(const T& contribution) {
        totalFirstSourceContribution += contribution;
    }

    // adds derivative contribution to running sum
    void addDerivativeContribution(const T& contribution) {
        totalDerivativeContribution += contribution;
    }

    // adds walk length to running sum
    void addWalkLength(int length) {
        totalWalkLength += length;
    }

    // adds walk length to running sum
	void addSplits(int nSplits) {
		totalSplits += nSplits;
	}

    // merges two statistics
    void merge(const SampleStatistics<T, DIM>& other) {
        if (other.nSolutionEstimates > 0) {
            int N1 = nSolutionEstimates;
            int N2 = other.nSolutionEstimates;
            int N = N1 + N2;

            if (N1 == 0) {
                solutionMean = other.solutionMean;
                solutionM2 = other.solutionM2;

            } else {
                T delta = other.solutionMean - solutionMean;
                solutionMean = solutionMean + delta*((float)N2/N);
                solutionM2 = solutionM2 + other.solutionM2 + delta*delta*((float)(N1*N2)/N);
            }
            nSolutionEstimates = N;
        }

        if (other.nGradientEstimates > 0) {
            int N1 = nGradientEstimates;
            int N2 = other.nGradientEstimates;
            int N = N1 + N2;
            for (int i = 0; i < DIM; i++) {
                if (N1 == 0) {
                    gradientMean[i] = other.gradientMean[i];
                    gradientM2[i] = other.gradientM2[i];

                } else {
                    T delta = other.gradientMean[i] - gradientMean[i];
                    gradientMean[i] = gradientMean[i] + delta*((float)N2/N);
                    gradientM2[i] = gradientM2[i] + other.gradientM2[i] + delta*delta*((float)(N1*N2)/N);
                }
            }
            nGradientEstimates = N;
        }

        totalFirstSourceContribution = totalFirstSourceContribution + other.totalFirstSourceContribution;
        totalDerivativeContribution = totalDerivativeContribution + other.totalDerivativeContribution;
        totalWalkLength += other.totalWalkLength;
        totalSplits += other.totalSplits;
    }

    // returns estimated solution
    T getEstimatedSolution() const {
        return solutionMean;
    }

    // returns variance of estimated solution
    T getEstimatedSolutionVariance() const {
        int N = std::max(1, nSolutionEstimates - 1);
        return solutionM2/N;
    }

    // returns estimated gradient
    const T* getEstimatedGradient() const {
        return gradientMean;
    }

    // returns estimated gradient for specified channel
    T getEstimatedGradient(int channel) const {
        return gradientMean[channel];
    }

    // returns variance of estimated gradient
    std::vector<T> getEstimatedGradientVariance() const {
        int N = std::max(1, nGradientEstimates - 1);
        std::vector<T> variance(DIM);

        for (int i = 0; i < DIM; i++) {
            variance[i] = gradientM2[i]/N;
        }

        return variance;
    }

    // returns mean source contribution for the first step
    T getMeanFirstSourceContribution() const {
        int N = std::max(1, nSolutionEstimates);
        return totalFirstSourceContribution/N;
    }

    // returns estimated derivative
    T getEstimatedDerivative() const {
        int N = std::max(1, nSolutionEstimates);
        return totalDerivativeContribution/N;
    }

    // returns number of solution estimates
    int getSolutionEstimateCount() const {
        return nSolutionEstimates;
    }

    // returns number of gradient estimates
    int getGradientEstimateCount() const {
        return nGradientEstimates;
    }

    // returns mean walk length
    float getMeanWalkLength() const {
        int N = std::max(1, nSolutionEstimates);
        return (float)totalWalkLength/N;
    }

    // returns mean splits performed per walk
	float getMeanSplits() const {
        int N = std::max(1, nSolutionEstimates);
		return (float)totalSplits/N;
	}

protected:
    // updates statistics
    void update(const T& estimate, T& mean, T& M2, int N) {
        T delta = estimate - mean;
        mean += delta/N;
        T delta2 = estimate - mean;
        M2 += delta*delta2;
    }

    // members
    T solutionMean, solutionM2;
    T gradientMean[DIM], gradientM2[DIM];
    T totalFirstSourceContribution;
    T totalDerivativeContribution;
    int nSolutionEstimates, nGradientEstimates;
    int totalWalkLength, totalSplits;
};

enum class SampleType {
    InDomain, // applies to both interior and exterior sample points for watertight domains
    OnAbsorbingBoundary,
    OnReflectingBoundary
};

enum class EstimationQuantity {
    Solution,
    SolutionAndGradient,
    Skip
};

template <typename T, size_t DIM>
struct SamplePoint {
    // constructor
    SamplePoint(const Vector<DIM>& pt_, const Vector<DIM>& normal_,
                SampleType type_, EstimationQuantity estimationQuantity_,
                float pdf_, float distToAbsorbingBoundary_, float distToReflectingBoundary_):
                pt(pt_), normal(normal_), type(type_),
                estimationQuantity(estimationQuantity_), pdf(pdf_),
                distToAbsorbingBoundary(distToAbsorbingBoundary_),
                distToReflectingBoundary(distToReflectingBoundary_),
                estimateBoundaryNormalAligned(false) {
        directionForDerivative = Vector<DIM>::Zero();
        directionForDerivative(0) = 1.0f;
        reset();
    }

    // resets solution data
    void reset() {
        auto now = std::chrono::high_resolution_clock::now();
        uint64_t seed = std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count();
        rng = pcg32(seed);
        firstSphereRadius = 0.0f;
        robinCoeff = 0.0f;
        solution = T(0.0f);
        normalDerivative = T(0.0f);
        contribution = T(0.0f);
    }

    // members
    pcg32 sampler;
    SampleStatistics<T, DIM> statistics; 
    pcg32 rng;
    Vector<DIM> pt;
    Vector<DIM> normal;
    Vector<DIM> directionForDerivative;          // needed only for computing directional derivatives
    SampleType type;
    EstimationQuantity estimationQuantity;
    float pdf;
    float distToAbsorbingBoundary;
    float distToReflectingBoundary;
    float firstSphereRadius;                     // populated by WoSt
    float robinCoeff;                            // not populated by WoSt, but available for downstream use (e.g. BVC, RWS)
    T solution, normalDerivative, contribution;  // not populated by WoSt, but available for downstream use (e.g. BVC, RWS)
    bool estimateBoundaryNormalAligned;
};

template <typename T, size_t DIM>
struct CachesPoint{
   Vector<DIM> point;
   T value = 0.0f;
   T jacobi = 0.0f;
   bool initialized = false;
};

template <typename T, size_t DIM>
struct CachesSourcePoint{
   Vector<DIM> point;
   T jacobi = 0.0;
//    T pdf;
//    T contribution = 0.0;
//    T sourceRadius;
//    Vector<DIM> center;
//    std::shared_ptr<GreensFnBall<DIM>> ball;
   bool isValid = false;
//    T radius;
};

template <typename T, size_t DIM>
struct CachesNeumannPoint{
   Vector<DIM> point;
   T jacobi;
   T radius;
   bool isValid = false;
};

template <typename T, size_t DIM>
struct CachesBall {
    Vector<DIM> center;
    T radius;
    int index;
    std::vector<CachesPoint<T, DIM>> points; 
    std::vector<CachesNeumannPoint<T, DIM>> neumannPoints;  
    std::vector<CachesSourcePoint<T, DIM>> sourcePoints;  
    CachesBall(const Vector<DIM>& center, T radius, int index)
        : center(center), radius(radius) , index(index){}

    CachesBall(){}

    // 修正点3：参数类型显式声明
    void addPoint(const Vector<DIM>& point, T value, 
                 const Vector<DIM>& normal,
                 float direction_normal = 0.0f,
                 bool isOnNeumann = false,
                 T jacobi = 0.0f) {
        points.push_back({point, value, normal, direction_normal, isOnNeumann, jacobi});
    }

    void addPoint(const CachesPoint<T, DIM>& point) {
        points.push_back(point);
    }

    void addSourcePoint(const CachesSourcePoint<T, DIM>& point) {
        sourcePoints.push_back(point);
    }

    // void addSourcePoint(const Vector<DIM>& point, T value, bool flag) {
    //     sourcePoints.push_back({point, value, flag});
    // }

    void addNeumannPoint(const CachesNeumannPoint<T, DIM>& point) {
        neumannPoints.push_back(point);
    }

    // void addNeumannPoint(const Vector<DIM>& point, T value, bool flag) {
    //     neumannPoints.push_back({point, value, flag});
    // }

    bool satisfyBallCondition(const zombie::SamplePoint<T, DIM> samplePt) const {
        Vector<DIM> point = samplePt.pt;
        // if(samplePt.distToAbsorbingBoundary < 0.01 || samplePt.distToReflectingBoundary < 0.01){
        //     return false;
        // }
        // for(int i = 0; i < sourcePoints.size(); i++){
        //     if(sourcePoints[i].isValid){
        //         if((samplePt.pt - sourcePoints[i].point).norm() < 1e-5){
        //             return false;
        //         }
        //     }

        //     if((samplePt.pt - points[i].point).norm() < 1e-5){
        //         return false;
        //     }
        // }
        double distance = (point - center).dot(point - center);
        distance = sqrt(distance);
        bool inside = distance <= radius;
        return inside;
    }

    bool satisfyBallCondition2(const Vector<DIM>& point) const {
        
        double distance = (point - center).dot(point - center);
        distance = sqrt(distance);
        bool inside = distance <= 0.5 * radius;
        return inside;
    }

    bool satisfyBallConditionDebug(const Vector<DIM>& point) const {
        // double distance = (point - center).dot(point - center);
        // distance = sqrt(distance);
        // // std::cout << "POINT";
        // // std::cout << point - center << " " << distance << std::endl;
        // bool inside = distance <= radius;
        // if(distance == 0){
        //     return true;
        // }
        // if (inside) {
        //     if(distance >= 0.5 * radius) {
        //         return false;
        //     }
        //     return true;
        // }
        return true;
    }

    // double getPossionKernel(const Vector<DIM>& point, 
    //                         int k)const {
    //     int dim = point.size();
    //     if(dim == 2){
    //         double const_num = 1 / (2 * M_PI);
    //         // 计算new_x
    //         CachesPoint y = points[k];

    //         if(point == center){
    //             return getPossionKernelForCenter(point, k);
    //         }
            
    //         Vector<DIM> new_x = (point - center) * radius * radius/ ((point - center).dot(point -center)) + center;

    //         Vector<DIM> new_point = (y.point - new_x) / ((y.point - new_x).dot(y.point - new_x)) - (y.point - point) / ((y.point - point).dot(y.point - point));
            
    //         double dot_product = new_point.dot(y.normal);
    //         //std::cout << "point" << new_point << " " << y.normal<<  " " << center << " " << radius << std::endl;
    //         //std::cout  << "value2" << ((y.point - new_x) / ((y.point - new_x).dot(y.point - new_x))).dot(y.normal) << " " << ((y.point - point) / ((y.point - point).dot(y.point - point))).dot(y.normal) << std::endl;

    //         return -1 * const_num * dot_product;
    //     }else{
    //         std::cout << "NOT IMPLEMENTED" << std::endl;
    //         return 0;
    //     }
    // }

    // double getPossionKernelForCenter(const Vector<DIM>& point, 
    //                         int k)const {
    //     int dim = point.size();
    //     if(dim == 2){
    //         double const_num = 1 / (2 * M_PI);
    //         // 计算new_x
    //         CachesPoint y = points[k];
            
    //         Vector<DIM> new_point = (y.point - point) / ((y.point - point).dot(y.point - point));
    //         // std::cout << "new_point: " << new_point << std::endl;
    //         // std::cout << "y.normal: " << y.normal << std::endl;
    //         double dot_product = new_point.dot(y.normal);
    //         return const_num * dot_product;
    //     }else{
    //         std::cout << "NOT IMPLEMENTED" << std::endl;
    //         return 0;
    //     }
    // }

    double getPossionKernel2(const Vector<DIM>& point, 
                            const int k)const {
        int dim = point.size();
        if(dim == 2){
            CachesPoint y = points[k];
            return (radius * radius - ((point - center).dot(point -center))) / (2 * M_PI * radius * (y.point - point).dot(y.point - point));
        }else if(dim == 3){
            
            CachesPoint y = points[k];
            return (radius * radius - ((point - center).dot(point -center))) / (4 * M_PI * radius * (y.point - point).norm()* (y.point - point).norm()* (y.point - point).norm());
        }else{
            std::cout << "NOT IMPLEMENTED" << std::endl;
            return 0;
        }
    }

    double getPossionKernelFinal(const Vector<DIM>& point, 
                            const int k)const {
        int dim = point.size();
        if(dim == 2){
            CachesPoint y = points[k];
            return (radius * radius - ((point - center).dot(point -center))) / ((y.point - point).dot(y.point - point));
        }else if(dim == 3){
            CachesPoint y = points[k];
            return radius * (radius * radius - ((point - center).dot(point -center))) / ((y.point - point).norm()* (y.point - point).norm()* (y.point - point).norm());
        }else{
            std::cout << "NOT IMPLEMENTED" << std::endl;
            return 0;
        }
    }

    #include <stdexcept>
    double greenFunctionPhi(double normX, int n) const {
        

        if (normX <= 0) {
            //std::cout << "error" << normX << std::endl;
            throw std::invalid_argument("Norm of x must be positive");
        }

        if (n == 2) {
            return -1.0 / (2.0 * M_PI) * std::log(normX);
        } else if (n >= 3) {
            return 1 / (4.0 * M_PI * normX);
        } else {
            throw std::invalid_argument("Dimension n must be >= 2");
        }
    }

    bool is_nan(double value) const {
        static_assert(std::is_floating_point_v<T>, 
                    "is_nan can only be used with floating point types");
        return std::isnan(value);
    }

    

    double greenFunctionG(const Vector<DIM>& x_0, const Vector<DIM>& y_0, const int n) const {
        // 计算 x 和 y 的范数
        Vector<DIM> y = y_0;

        Vector<DIM> x = x_0;

        if(x_0 == center){
            // if(is_nan(greenFunctionPhi((y - x), n))){
            //     std::cout << "green" << std::endl;
            //     std::cout <<(y - x).norm() << std::endl;
            // }
            //std::cout << "case1" << std::log(radius / (y - x).norm()) / (2.0f*M_PI) << std::endl;
            if(DIM == 2){
                if((y - x).norm() < 1e-4){
                    return std::log(radius / 1e-4) / (2.0f*M_PI);
                }
                return std::log(radius / (y - x).norm()) / (2.0f*M_PI);
            }else if (DIM == 3){
                return (1 / (y - x).norm()  - 1 / radius)/ (4.0f*M_PI);
            }
        }

        Vector<DIM> x2 = (x - center) * radius * radius / ((x - center).dot((x - center))) + center;

        double phi1 = (y - x).norm();
        double phi2 = (y - x2).norm() * (x - center).norm() / (radius);

        // 计算 Green 函数
        double phiDiff = greenFunctionPhi(phi1, n);
        double phiScaled = greenFunctionPhi(phi2, n);

        
        if(is_nan(phiDiff) || is_nan(phiScaled)){
            std::cout << "green2" << std::endl;
            std::cout << x_0 << " " << y_0 << std::endl;
        }
        //std::cout << "case2" << phiDiff - phiScaled << std::endl;
        return phiDiff - phiScaled;
        // float rClamp = 1e-4;
        // float r = std::max(rClamp, (y - x).norm());
        // //std::cout << (std::log(radius*radius - (x - center).dot(y - center)) - std::log(radius*(y - x).norm()))/(2.0f*M_PI) << " " <<phiDiff - phiScaled<<std::endl;
        // return (std::log(radius*radius - (x - center).dot(y - center)) - std::log(radius*r))/(2.0f*M_PI);
        // std::cout << 2 << " " << phiDiff - phiScaled << " " << phiScaled << std::endl;
        //return phiDiff - phiScaled;
    }

    float evaluate(float r, float R) const {
        if(DIM == 3){
            return 1.0f/(4.0f*M_PI)*(1.0f/r - 1.0f/R);
        }else if(DIM == 2){
            return std::log(R/r)/(2.0f*M_PI);
        }
    }

    float norm(float R) const{
        if(DIM == 2){
            return R*R/4.0f;
        }else if(DIM == 3){
            return R*R/6.0f;
        }
    }

    

    Vector<DIM> rejectionSampleGreensFn(const Vector<DIM>& dir, float bound,
                                                pcg32& sampler, double & r, double & pdf, Vector<DIM>c, double  R)const  {
        int iter = 0;
        double rClamp= 1e-4;
        do {
            float u = sampler.nextFloat();
            r = sampler.nextFloat()*R;
            pdf = evaluate(r, R)/norm(R);
            float pdfRadius = pdf/SphereSampler<DIM>::pdfSampleSphereUniform(r);
            iter++;

            if (u < pdfRadius/bound) {
                break;
            }

        } while (iter < 1000);
        if(iter > 1000){
            std::cout << "error";
        }
        r = std::max(rClamp, r);
        if (r > R) r = R/2.0f;

        return c + r*dir;
    }

        // samples a point inside the ball given the direction along which to sample the point
    Vector<DIM> sampleVolumeNew(const Vector<DIM>& dir, pcg32& sampler, double & r, double & pdf, Vector<DIM>c, float R)const  {
        // TODO: can probably do better
        // rejection sample radius r from pdf 4.0 * r * ln(R / r) / R^2
        if(DIM == 3){
            return sampleVolume3D(dir, sampler, r, pdf, c, R);
        }
        float bound = 1.5f/R;
        return rejectionSampleGreensFn(dir, bound, sampler, r, pdf, c, R);
    }

    Vector<DIM> sampleVolume3D(const Vector<DIM>& dir, pcg32& sampler, double & r, double & pdf,Vector<DIM>c, float R) const {
        // sample radius r from pdf 6.0f * r * (R - r) / R^3 using Ulrich's polar method
        float u1 = sampler.nextFloat();
        float u2 = sampler.nextFloat();
        float phi = 2.0f*M_PI*u2;
        double rClamp= 1e-4;

        r = (1.0f + std::sqrt(1.0f - std::cbrt(u1*u1))*std::cos(phi))*R/2.0f;
        r = std::max(rClamp, r);
        if (r > R) r = R/2.0f;
        pdf =  evaluate(r, R)/norm(R);

        return c + r*dir;
    }

    double computeRayCircleIntersectionDistance(const Vector<DIM>& x, const Vector<DIM>& v) const {
        // 确保 v 是单位向量
        Vector<DIM> c = center; 
        float R = radius;
        double v_norm = v.norm();
        if (std::abs(v_norm - 1.0) > 1e-6) {
            throw std::invalid_argument("Direction vector v must be a unit vector");
        }

        // 确保 x 在圆内
        double dist_x_c = (x - c).norm();
        if (dist_x_c > R + 1e-6) {
            throw std::invalid_argument("Point x must be inside or on the circle");
        }

        // 计算二次方程系数
        double b = 2.0 * (x - c).dot(v);
        double c_prime = (x - c).dot(x - c) - R * R;
        double discriminant = b * b - 4.0 * c_prime;

        // 检查判别式
        if (discriminant < 0) {
            throw std::runtime_error("No real intersection points (should not happen)");
        }

        // 计算 t（取非负根）
        double t = (-b + std::sqrt(discriminant)) / 2.0;
        
        // 确保 t 非负
        if (t < 0) {
            // 尝试另一根（通常不需此步，因为射线应有正交点）
            t = (-b - std::sqrt(discriminant)) / 2.0;
            if (t < 0) {
                throw std::runtime_error("No non-negative intersection distance");
            }
        }

        return t;
    }

    std::pair<double, double> getEstimatedSolutionAndVariance(
        const Vector<DIM>& point,
        const Vector<DIM>& normal,
        const zombie::PDE<T, DIM>& pde, pcg32& sampler, const zombie::GeometricQueries<DIM>& queries)const
    {
        double sum = 0.0;        // 贡献的和（用于均值）
        double diffMean = 0.0;   // 运行均值
        double diffM2 = 0.0;     // Welford's M2（平方差之和）
        size_t point_count = 0;  // 有效点计数
        size_t N = points.size(); // 总点数
        //std::cout << N << std::endl;
        // 如果点数不足，返回默认值
        if (N <= 1) {
           
            return std::make_pair(0.0, 1000.0); // 解 = 0，方差 = 1000
        }
        // 在线计算贡献
        for (size_t l = 0; l < N; ++l) {
            if (std::isnan(points[l].jacobi) || std::isinf(points[l].jacobi)) {
                continue;
            }
            double contrib = 0.0;

            // 1. Dirichlet 边界点的贡献（Poisson 核）
            if(DIM == 3 && abs(points[l].jacobi - 2 * radius * radius) > 1e-6){
                std::cout << points[l].jacobi << " " << 2 * radius * radius << std::endl;
            }
            //std::cout << "P" << points[l].value << " " << getPossionKernel2(point, l) << " " << points[l].jacobi << std::endl;
            // contrib += points[l].value * getPossionKernel2(point, l) * points[l].jacobi * (2.0 * M_PI);
            contrib += points[l].value * getPossionKernelFinal(point, l);
            //contrib += points[l].value;  
            // 2. Neumann 点的贡献
            if (neumannPoints[l].isValid) {
                // if (neumannPoints[l].radius != radius) {
                //     std::cout << "radius error" << std::endl;
                // }
                //std::cout << "radius error" << std::endl;
                //std::cout << "N" << neumannPoints[l].jacobi << std::endl;
                contrib += greenFunctionG(point, neumannPoints[l].point, DIM) * neumannPoints[l].jacobi;
            }

            // 3. 源点的贡献
            if (sourcePoints[l].isValid) {
                //std::cout << "radius error" << greenFunctionG(point, sourcePoints[l].point, DIM) * sourcePoints[l].jacobi << std::endl;
                contrib += greenFunctionG(point, sourcePoints[l].point, DIM) * sourcePoints[l].jacobi;
            }

            // 使用 Welford's 算法更新均值和 M2
            point_count += 1;
            
            double delta = contrib - diffMean;
            diffMean += delta / point_count;
            double delta2 = contrib - diffMean;
            diffM2 += delta * delta2;

            // 累积和（仅用于均值）
            sum += contrib;
        }

        return std::make_pair(diffMean, (point_count > 1) ? diffM2 / (point_count - 1) : 0.0);
    }

    void updateBall(const Vector<DIM>& center_, T radius_) {
        // std::cout << "new-center" << center_ << " " << radius << std::endl;
        center = center_;
        radius = radius_;
    }

    int getSampleCount() const {
        return points.size();
    }

    // 修正点4：返回类型完整声明
    std::vector<CachesPoint<T, DIM>> getPoints() const {
        return points;
    }

    Vector<DIM> getCenter() const { return center; }
    T getRadius() const { return radius; }
};


template <typename T>
struct Edge {
    size_t id1;  // new id of point i
    size_t id2;  // new id of point j
    T mean;
    T variance;
    int count;
    T covariance;
    std::vector<T> covariance_matrix;
    size_t direction;
};

template <typename T, size_t DIM>
struct PointData {
    T solution;
    T variance;
    int count;
};

} // zombie

// Diagnostic only: one explicit BF16 NT operation and bounded workspace.
#include <hip/hip_runtime_api.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <hipblaslt/hipblaslt.h>

#include <cstddef>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {
constexpr size_t workspace_limit = 32 * 1024 * 1024;
struct Operation {
    hipblasLtHandle_t handle = nullptr;
    hipblasLtMatmulDesc_t desc = nullptr;
    hipblasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    hipblasStatus_t initialize(int m, int n, int k) {
        auto status = hipblasLtCreate(&handle);
        if (status != HIPBLAS_STATUS_SUCCESS) return status;
        status = hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F);
        if (status != HIPBLAS_STATUS_SUCCESS) return status;
        const auto transpose = HIPBLAS_OP_T;
        status = hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA,
                                                  &transpose, sizeof(transpose));
        if (status != HIPBLAS_STATUS_SUCCESS) return status;
        // Row-major X*W^T becomes the column-major W*X view.
        status = hipblasLtMatrixLayoutCreate(&a, HIP_R_16BF, k, n, k);
        if (status != HIPBLAS_STATUS_SUCCESS) return status;
        status = hipblasLtMatrixLayoutCreate(&b, HIP_R_16BF, k, m, k);
        if (status != HIPBLAS_STATUS_SUCCESS) return status;
        return hipblasLtMatrixLayoutCreate(&c, HIP_R_16BF, n, m, n);
    }
    ~Operation() {
        if (c) hipblasLtMatrixLayoutDestroy(c);
        if (b) hipblasLtMatrixLayoutDestroy(b);
        if (a) hipblasLtMatrixLayoutDestroy(a);
        if (desc) hipblasLtMatmulDescDestroy(desc);
        if (handle) hipblasLtDestroy(handle);
    }
};
}

namespace {
int pin_operation(int m, int n, int k, const char* symbol, int choose,
                  const void* x, const void* weight, void* out, void* stream_pointer,
                  int* algorithm, size_t* workspace, int* version) {
    if (!symbol || !algorithm || !workspace || !version) return -1;
    Operation op;
    auto status = op.initialize(m, n, k);
    if (status != HIPBLAS_STATUS_SUCCESS) return status;
    status = hipblasLtGetVersion(op.handle, version);
    if (status != HIPBLAS_STATUS_SUCCESS) return status;
    std::vector<hipblasLtMatmulHeuristicResult_t> results;
    if (choose >= 0) {
        std::vector<int> indices{choose};
        status = hipblaslt_ext::getAlgosFromIndex(op.handle, indices, results);
    } else {
        status = hipblaslt_ext::getAllAlgos(op.handle, hipblaslt_ext::GemmType::HIPBLASLT_GEMM,
                                          HIPBLAS_OP_T, HIPBLAS_OP_N, HIP_R_16BF, HIP_R_16BF,
                                          HIP_R_16BF, HIP_R_16BF, HIPBLAS_COMPUTE_32F, results);
    }
    if (status != HIPBLAS_STATUS_SUCCESS) return status;
    constexpr float alpha = 1, beta = 0;
    int name_matches = 0;
    hipblasLtMatmulAlgo_t selected{};
    for (auto& result : results) {
        auto& algo = result.algo;
        std::string name = hipblaslt_ext::getKernelNameFromAlgo(op.handle, algo);
        if (name.size() >= 3 && name.compare(name.size() - 3, 3, ".kd") == 0)
            name.resize(name.size() - 3);
        if (name != symbol) continue;
        ++name_matches;
        *algorithm = hipblaslt_ext::getIndexFromAlgo(algo);
        selected = algo;
    }
    if (name_matches != 1) return name_matches == 0 ? -2 : -3;
    status = hipblaslt_ext::matmulIsAlgoSupported(op.handle, op.desc, &alpha, op.a, op.b, &beta,
                                                 op.c, op.c, selected, *workspace);
    if (status != HIPBLAS_STATUS_SUCCESS) return status;
    if (*workspace > workspace_limit) return -4;
    if (!out) return 0;
    void* scratch = nullptr;
    if (*workspace && hipMalloc(&scratch, *workspace) != hipSuccess) return -5;
    auto stream = static_cast<hipStream_t>(stream_pointer);
    status = hipblasLtMatmul(op.handle, op.desc, &alpha, weight, op.a, x, op.b, &beta,
                            out, op.c, out, op.c, &selected, scratch, *workspace, stream);
    const auto sync = hipStreamSynchronize(stream);
    if (scratch) hipFree(scratch);
    if (status != HIPBLAS_STATUS_SUCCESS) return status;
    return sync == hipSuccess ? 0 : -6;
}

}  // namespace

extern "C" int ie009_pin(int m, int n, int k, const char* symbol, int choose,
                         const void* x, const void* weight, void* out, void* stream_pointer,
                         int* algorithm, size_t* workspace, int* version) {
    if (m < 1 || m > 4096 || n != 4608 || k != 2048) return -1;
    return pin_operation(m, n, k, symbol, choose, x, weight, out, stream_pointer,
                         algorithm, workspace, version);
}

// Bounded diagnostic for the measured full-width GDN descriptor.
extern "C" int radiance_pin_full_width_gdn(
    int m, const char* symbol, int choose, const void* x, const void* weight,
    void* out, void* stream_pointer, int* algorithm, size_t* workspace, int* version) {
    if (m != 1 && m != 4 && m != 8) return -1;
    return pin_operation(m, 2048, 4096, symbol, choose, x, weight, out, stream_pointer,
                         algorithm, workspace, version);
}

// This diagnostic caches the exact verified descriptor on each physical device.
// Initialization is explicit and must run before a graph capture.
namespace {
struct FullWidthGdnPlan {
    Operation op;
    hipblasLtMatmulAlgo_t algo{};
};
}

extern "C" void* radiance_full_width_gdn_plan(int m, const char* symbol, int solution) {
    if ((m != 1 && m != 4 && m != 8) || !symbol || solution < 0) return nullptr;
    auto* plan = new FullWidthGdnPlan;
    auto prepare = [&]() {
        auto& op = plan->op;
        if (op.initialize(m, 2048, 4096) != HIPBLAS_STATUS_SUCCESS) return false;
        int version = 0;
        if (hipblasLtGetVersion(op.handle, &version) != HIPBLAS_STATUS_SUCCESS || version != 100401)
            return false;
        std::vector<hipblasLtMatmulHeuristicResult_t> results;
        std::vector<int> ids{solution};
        if (hipblaslt_ext::getAlgosFromIndex(op.handle, ids, results) != HIPBLAS_STATUS_SUCCESS
            || results.size() != 1) return false;
        plan->algo = results.front().algo;
        auto name = hipblaslt_ext::getKernelNameFromAlgo(op.handle, plan->algo);
        if (name.size() >= 3 && name.compare(name.size() - 3, 3, ".kd") == 0)
            name.resize(name.size() - 3);
        if (name != symbol) return false;
        constexpr float alpha = 1, beta = 0;
        size_t workspace = 0;
        const auto status = hipblaslt_ext::matmulIsAlgoSupported(
            op.handle, op.desc, &alpha, op.a, op.b, &beta, op.c, op.c, plan->algo, workspace);
        return status == HIPBLAS_STATUS_SUCCESS && workspace == 0;
    };
    if (prepare()) return plan;
    delete plan;
    return nullptr;
}

extern "C" int radiance_full_width_gdn_launch(void* handle, const void* x, const void* weight,
                                               void* out, void* stream) {
    if (!handle || !x || !weight || !out) return -1;
    auto& plan = *static_cast<FullWidthGdnPlan*>(handle);
    auto& op = plan.op;
    constexpr float alpha = 1, beta = 0;
    return hipblasLtMatmul(op.handle, op.desc, &alpha, weight, op.a, x, op.b, &beta,
                           out, op.c, out, op.c, &plan.algo, nullptr, 0,
                           static_cast<hipStream_t>(stream));
}

extern "C" void radiance_full_width_gdn_destroy(void* handle) {
    delete static_cast<FullWidthGdnPlan*>(handle);
}

// The experimental serving adapter admits only the verified zero-workspace
// descriptor. Torch owns all input/output storage and the current HIP stream.
extern "C" int ie009_pin_qkv_async(const char* symbol, const void* x, const void* weight,
                                   void* out, void* stream_pointer) {
    struct Fixed {
        Operation op;
        hipblasLtMatmulAlgo_t algorithm{};
        bool ready = false;
    };
    thread_local Fixed fixed;
    constexpr float alpha = 1, beta = 0;
    if (!fixed.ready) {
        auto status = fixed.op.initialize(2834, 4608, 2048);
        if (status != HIPBLAS_STATUS_SUCCESS) return status;
        int version;
        if (hipblasLtGetVersion(fixed.op.handle, &version) != HIPBLAS_STATUS_SUCCESS || version != 100401)
            return -7;
        std::vector<int> ids{107505};
        std::vector<hipblasLtMatmulHeuristicResult_t> results;
        status = hipblaslt_ext::getAlgosFromIndex(fixed.op.handle, ids, results);
        if (status != HIPBLAS_STATUS_SUCCESS || results.size() != 1) return -8;
        fixed.algorithm = results.front().algo;
        std::string name = hipblaslt_ext::getKernelNameFromAlgo(fixed.op.handle, fixed.algorithm);
        if (name.size() >= 3 && name.compare(name.size() - 3, 3, ".kd") == 0)
            name.resize(name.size() - 3);
        if (name != symbol) return -9;
        size_t workspace = 0;
        status = hipblaslt_ext::matmulIsAlgoSupported(
            fixed.op.handle, fixed.op.desc, &alpha, fixed.op.a, fixed.op.b, &beta,
            fixed.op.c, fixed.op.c, fixed.algorithm, workspace);
        if (status != HIPBLAS_STATUS_SUCCESS || workspace != 0) return -10;
        fixed.ready = true;
    }
    return hipblasLtMatmul(fixed.op.handle, fixed.op.desc, &alpha, weight, fixed.op.a, x,
                           fixed.op.b, &beta, out, fixed.op.c, out, fixed.op.c,
                           &fixed.algorithm, nullptr, 0, static_cast<hipStream_t>(stream_pointer));
}

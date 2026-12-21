// Benchmark of the int16 LINEAR kernel (gpu/vearl_int16.cu) against cuBLASLt int8 GEMM on the same shapes.
// build: nvcc -O3 -arch=sm_86 -I<core>/gpu bench_i16.cu -lcublasLt -o bench_i16      run: ./bench_i16 [iters]
#include KERNEL_FILE
#include <cublasLt.h>
#include <algorithm>
#include <random>
#include <cstdlib>

#define CHK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1);} } while (0)
#define CHKB(x) do { cublasStatus_t s = (x); if (s != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cublas %s:%d status %d\n", __FILE__, __LINE__, (int)s); exit(1);} } while (0)

struct Ref { cublasLtHandle_t h; void* ws; size_t wsz = 64u << 20; };

// D(int32, M x N col-major) = A^T B with A = M x K row-major activations (int8), B = N x K row-major weights (int8)
static double cublas_int8_ms(Ref& r, int M, int N, int K, const int8_t* A, const int8_t* B, int32_t* D, int iters) {
    cublasLtMatmulDesc_t op; CHKB(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32I, CUDA_R_32I));
    cublasOperation_t t = CUBLAS_OP_T, n = CUBLAS_OP_N;
    CHKB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &t, sizeof t));
    CHKB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &n, sizeof n));
    cublasLtMatrixLayout_t la, lb, ld;
    // cublasLt computes D(m x n) = op(A)(m x k) op(B)(k x n); we want rows = our N weights? choose m = M tokens, n = N outputs
    CHKB(cublasLtMatrixLayoutCreate(&la, CUDA_R_8I, K, M, K));   // A stored K x M col-major = M x K row-major, used transposed
    CHKB(cublasLtMatrixLayoutCreate(&lb, CUDA_R_8I, K, N, K));   // B stored K x N col-major = N x K row-major
    CHKB(cublasLtMatrixLayoutCreate(&ld, CUDA_R_32I, M, N, M));
    cublasLtMatmulPreference_t pref; CHKB(cublasLtMatmulPreferenceCreate(&pref));
    CHKB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &r.wsz, sizeof r.wsz));
    cublasLtMatmulHeuristicResult_t heur; int found = 0;
    CHKB(cublasLtMatmulAlgoGetHeuristic(r.h, op, la, lb, ld, ld, pref, 1, &heur, &found));
    if (!found) return -1;
    int32_t alpha = 1, beta = 0;
    for (int i = 0; i < 3; i++) CHKB(cublasLtMatmul(r.h, op, &alpha, A, la, B, lb, &beta, D, ld, D, ld, &heur.algo, r.ws, r.wsz, 0));
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    cudaEventRecord(a);
    for (int i = 0; i < iters; i++) CHKB(cublasLtMatmul(r.h, op, &alpha, A, la, B, lb, &beta, D, ld, D, ld, &heur.algo, r.ws, r.wsz, 0));
    cudaEventRecord(b); cudaEventSynchronize(b);
    float ms; cudaEventElapsedTime(&ms, a, b);
    cublasLtMatmulPreferenceDestroy(pref); cublasLtMatrixLayoutDestroy(la); cublasLtMatrixLayoutDestroy(lb); cublasLtMatrixLayoutDestroy(ld); cublasLtMatmulDescDestroy(op);
    return ms / iters;
}

int main(int argc, char** argv) {
    const int iters = argc > 1 ? atoi(argv[1]) : 30;
    cudaDeviceProp pr; cudaGetDeviceProperties(&pr, 0);
    printf("device: %s (sm_%d%d, %d SMs, %.0f GB/s peak)\n", pr.name, pr.major, pr.minor, pr.multiProcessorCount, 2.0 * pr.memoryClockRate * (pr.memoryBusWidth / 8) / 1e6);
    // Qwen3-4B shapes: hidden 2560, q 4096, kv 1024, ffn 9728
    struct S { const char* name; int n, k; } shapes[] = {{"q  4096x2560", 4096, 2560}, {"kv 1024x2560", 1024, 2560}, {"o  2560x4096", 2560, 4096}, {"up 9728x2560", 9728, 2560}, {"dn 2560x9728", 2560, 9728}};
    int Ms[] = {1, 16, 36, 64, 128, 512, 2048};
    void* ctx = vearl_i16_new(0);
    Ref ref; CHKB(cublasLtCreate(&ref.h)); CHK(cudaMalloc(&ref.ws, ref.wsz));
    std::mt19937 g(7);
    printf("%-14s %5s | %9s %8s %7s | %9s %8s | %9s | %8s\n", "shape", "M", "vearl ms", "int8TOPS", "GB/s", "cublas ms", "int8TOPS", "cb 2M ms", "vearl/cb2M");
    for (auto& s : shapes) {
        std::vector<int8_t> w((size_t)s.n * s.k); for (auto& x : w) x = (int8_t)((int)(g() % 255) - 127);
        std::vector<uint16_t> m(s.n); std::vector<uint8_t> sh(s.n); for (int i = 0; i < s.n; i++) { m[i] = 2000 + g() % 7000; sh[i] = 24 + g() % 5; }
        int h = vearl_i16_mat(ctx, w.data(), s.n, s.k, m.data(), sh.data());
        if (h < 0) { printf("mat upload failed\n"); return 1; }
        int8_t* dB; CHK(cudaMalloc(&dB, w.size())); CHK(cudaMemcpy(dB, w.data(), w.size(), cudaMemcpyHostToDevice));
        for (int M : Ms) {
            std::vector<int16_t> x((size_t)M * s.k); for (auto& v : x) v = (int16_t)((int)(g() % 65535) - 32767);
            if (vearl_i16_load(ctx, 0, x.data(), x.size()) || vearl_i16_out_begin(ctx, (size_t)M * s.n)) { printf("load failed\n"); return 1; }
            for (int i = 0; i < 3; i++) if (vearl_i16_linear(ctx, h, 0, s.k, M, 0, s.n)) { printf("linear failed\n"); return 1; }
            cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
            float ms = 1e30f;   // best of 3 rounds: the card lowers its clocks under a power cap, the best round is the least disturbed one
            for (int round = 0; round < 3; round++) {
                cudaEventRecord(a);
                for (int i = 0; i < iters; i++) vearl_i16_linear(ctx, h, 0, s.k, M, 0, s.n);
                cudaEventRecord(b); CHK(cudaEventSynchronize(b));
                float t; cudaEventElapsedTime(&t, a, b); ms = std::min(ms, t / iters);
            }
            std::vector<int8_t> xa((size_t)M * s.k); for (auto& v : xa) v = (int8_t)((int)(g() % 255) - 127);
            int8_t* dA; int32_t* dD; CHK(cudaMalloc(&dA, xa.size())); CHK(cudaMalloc(&dD, (size_t)M * s.n * 4)); CHK(cudaMemcpy(dA, xa.data(), xa.size(), cudaMemcpyHostToDevice));
            double cb = 1e30;   // one int8 GEMM of M rows, and the same with the 2M stacked rows (what vearl really does), best of 3 rounds
            for (int round = 0; round < 3; round++) cb = std::min(cb, cublas_int8_ms(ref, M, s.n, s.k, dA, dB, dD, iters));
            int8_t* dA2; int32_t* dD2; CHK(cudaMalloc(&dA2, 2 * xa.size())); CHK(cudaMalloc(&dD2, 2 * (size_t)M * s.n * 4)); CHK(cudaMemset(dA2, 1, 2 * xa.size()));
            double cb2 = 1e30;
            for (int round = 0; round < 3; round++) cb2 = std::min(cb2, cublas_int8_ms(ref, 2 * M, s.n, s.k, dA2, dB, dD2, iters));
            cudaFree(dA2); cudaFree(dD2);
            const double ops8 = 2.0 * 2.0 * M * (double)s.n * s.k;       // two int8 planes
            const double ops1 = 2.0 * M * (double)s.n * s.k;             // one int8 GEMM
            const double bytes = (double)s.n * s.k + 2.0 * M * s.k + 2.0 * M * s.n; // weights + activations in + out (the minimum)
            printf("%-14s %5d | %9.4f %8.1f %7.0f | %9.4f %8.1f | %9.4f | %8.2f\n", s.name, M, ms, ops8 / ms / 1e9, bytes / ms / 1e6, cb, ops1 / cb / 1e9, cb2, cb2 / ms);
            cudaFree(dA); cudaFree(dD);
        }
        cudaFree(dB);
    }
    vearl_i16_free(ctx);
    return 0;
}

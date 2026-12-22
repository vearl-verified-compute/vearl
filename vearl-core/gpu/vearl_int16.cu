// VEARL - GPU kernel of the matrix products of large-model inference (docs/23, docs/24).
//
// The results are the ones of src/int16.rs, value for value: these numbers are consensus (an executor whose GPU returned one
// different value would lose its stake), so nothing here is floating point or approximate.
//   - int8 tensor cores (WMMA 16x16x16), which multiply signed bytes only: an int16 value is split into two signed planes,
//     v = 256 * hi + lo + 128, and the terms in 128 are added back from the sums of the rows. The partial products are exact
//     32-bit integers for up to 65,536 terms and are recombined in 64 bits;
//   - then sat((z * m + 2^(s-1)) >> s) to [-32767, 32767], with the multiplier and shift of the weight row (LINEAR) or of the
//     operation (DOT).
//
// Operands are stored "packed": 16x16 blocks of 256 bytes, the block (r / 16, k / 16) at ((r / 16) * (K16 / 16) + k / 16) * 256
// and inside it at (r % 16) * 16 + k % 16. The same layout serves as matrix_a (row major) and, for the second operand stored one
// output per row, as matrix_b (column major).
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <map>
#include <cmath>
#include <algorithm>
#include <thread>
#include <chrono>
#include <mutex>
#include <condition_variable>
#include <cuda_runtime.h>
#include <mma.h>
using namespace nvcuda;

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", "vearl_int16.cu", __LINE__, cudaGetErrorString(e)); cudaGetLastError(); return -1; } } while (0)

static const int WARPS = 4;          // warps per block
static const long long MAX_K = 65536; // terms of one sum (keeps every partial sum exact)

__device__ __forceinline__ size_t packed_at(int r, int k, int kb) {
    return ((size_t)(r >> 4) * kb + (k >> 4)) * 256 + (size_t)(r & 15) * 16 + (k & 15);
}

// int16 rows src[off + r * stride + k] -> two packed planes (hi, lo), padded with zeros
__global__ void split_i16(const int16_t* src, size_t off, size_t stride, int rows, int cols, int rp, int kp, int8_t* hi, int8_t* lo) {
    size_t t = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (t >= (size_t)rp * kp) return;
    const int r = (int)(t / kp), k = (int)(t % kp);
    const int v = (r < rows && k < cols) ? (int)src[off + (size_t)r * stride + k] : 0;
    const size_t o = packed_at(r, k, kp >> 4);
    hi[o] = (int8_t)(v >> 8);
    lo[o] = (int8_t)((v & 255) - 128); // the padding (v = 0) is hi = 0, lo = -128: its products stay zero
}

// sum of each int16 row src[off + r * stride ..][0..cols]
__global__ void sum_i16(const int16_t* src, size_t off, size_t stride, int rows, int cols, long long* out) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    long long t = 0;
    for (int k = 0; k < cols; k++) t += src[off + (size_t)r * stride + k];
    out[r] = t;
}

__global__ void sum_i8(const int8_t* src, int rows, int cols, int32_t* out) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    int32_t t = 0;
    for (int k = 0; k < cols; k++) t += src[(size_t)r * cols + k];
    out[r] = t;
}

__device__ __forceinline__ int16_t round_sat(long long z, long long m, int s) {
    long long v = (z * m + (1LL << (s - 1))) >> s;
    if (v > 32767) v = 32767;
    if (v < -32767) v = -32767;
    return (int16_t)v;
}

typedef wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char, wmma::row_major> FragAs;
typedef wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::col_major> FragBs;

// ---------------------------------------------------------------- LINEAR, tiled (tensor cores, exact)
//
// One block computes a BM x BN tile of the product of the "stacked" activations A' with the weights. A' holds, for every group of 8 input
// rows, 8 rows of high bytes then 8 rows of low bytes (v = 256 * hi + lo + 128, see above): in an m16n8k32 accumulator one thread then holds
// the high and the low sum of the SAME output (rows g and g + 8), and the two planes share every weight tile loaded. Everything is integer:
// the order of the additions does not change a single bit of the result (which is why the K range can also be split between blocks).
//   A' : [rows16][kp] int8 row major (kp multiple of 64);   W : [np][kp] int8 row major (np multiple of 256), zero padded.
// Tiles travel global -> shared with cp.async (BK = 64, ST stages), shared -> registers with ldmatrix (rows of 64 bytes, 16-byte chunks XOR-swizzled).

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src)); }
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void mma_s8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// int16 rows src[off + i * stride + k] -> stacked planes A' (zero padded: the padding is hi = 0, lo = -128, whose products stay zero)
__global__ void split_stacked(const int16_t* src, size_t off, size_t stride, int rows, int cols, int groups, int kp, int8_t* out) {
    const size_t t = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    const int k4n = kp >> 2;
    if (t >= (size_t)groups * 8 * k4n) return;
    const int i = (int)(t / k4n), k = (int)(t % k4n) * 4;
    uint32_t hi = 0, lo = 0;
    #pragma unroll
    for (int u = 0; u < 4; u++) {
        const int v = (i < rows && k + u < cols) ? (int)src[off + (size_t)i * stride + k + u] : 0;
        hi |= (uint32_t)(uint8_t)(int8_t)(v >> 8) << (8 * u);
        lo |= (uint32_t)(uint8_t)(int8_t)((v & 255) - 128) << (8 * u);
    }
    const size_t row = (size_t)(i >> 3) * 16 + (i & 7);
    *(uint32_t*)(out + row * kp + k) = hi;
    *(uint32_t*)(out + (row + 8) * kp + k) = lo;
}

// int8 matrix (rows x cols, row major) -> [rp][kp] row major, zero padded
__global__ void pack_rows(const int8_t* src, int rows, int cols, int rp, int kp, int8_t* out) {
    const size_t t = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (t >= (size_t)rp * kp) return;
    const int r = (int)(t / kp), k = (int)(t % kp);
    out[t] = (r < rows && k < cols) ? src[(size_t)r * cols + k] : (int8_t)0;
}

template <int BM, int BN, int WM, int WN, int ST>
__global__ void __launch_bounds__(WM * WN * 32) lin_tc(const int8_t* __restrict__ A, const int8_t* __restrict__ W, const int32_t* __restrict__ sw,
                                                       const uint16_t* __restrict__ pm, const uint8_t* __restrict__ ps, int rows, int cols, int kp,
                                                       int kt_per_split, int16_t* out, size_t stride, long long* ws, int wsld, int gm, int gn, int gsz) {
    constexpr int NT = WM * WN * 32, WTM = BM / WM, WTN = BN / WN, MI = WTM / 16, NI = WTN / 8;
    static_assert(WTM % 16 == 0 && WTN % 16 == 0 && (BM * 4) % NT == 0 && (BN * 4) % NT == 0, "tile shape");
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* sA = smem;
    uint8_t* sB = smem + ST * BM * 64;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp / WN, wn = warp % WN;
    const int KT = kp / 64;
    const int kt0 = blockIdx.z * kt_per_split, nkt = min(KT, kt0 + kt_per_split) - kt0;
    // blocks that run together should share their tiles in the L2 cache (6 MB on an A10): walk the (m, n) grid in groups of `gsz` rows of tiles
    const int pid = blockIdx.x, in_group = gsz * gn;
    const int first = pid / in_group * gsz, gs = min(gm - first, gsz);
    const int bm = first + pid % gs, bn = pid % in_group / gs;
    const int8_t* Ab = A + (size_t)bm * BM * kp;
    const int8_t* Wb = W + (size_t)bn * BN * kp;

    auto issue = [&](int stage, int kt) {
        if (kt < nkt) {
            const int k0 = (kt0 + kt) * 64;
            for (int c = tid; c < BM * 4; c += NT) {
                const int r = c >> 2, ch = c & 3;
                cp16(smem_u32(sA + stage * BM * 64 + r * 64 + ((ch ^ ((r >> 1) & 3)) << 4)), Ab + (size_t)r * kp + k0 + ch * 16);
            }
            for (int c = tid; c < BN * 4; c += NT) {
                const int r = c >> 2, ch = c & 3;
                cp16(smem_u32(sB + stage * BN * 64 + r * 64 + ((ch ^ ((r >> 1) & 3)) << 4)), Wb + (size_t)r * kp + k0 + ch * 16);
            }
        }
        cp_commit();
    };

    int acc[MI][NI][4];
    #pragma unroll
    for (int i = 0; i < MI; i++)
        #pragma unroll
        for (int j = 0; j < NI; j++) { acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0; }

    #pragma unroll
    for (int s = 0; s < ST - 1; s++) issue(s, s);
    for (int kt = 0; kt < nkt; kt++) {
        cp_wait<ST - 2>();
        __syncthreads();
        issue((kt + ST - 1) % ST, kt + ST - 1);
        const uint8_t* a = sA + (kt % ST) * BM * 64;
        const uint8_t* b = sB + (kt % ST) * BN * 64;
        #pragma unroll
        for (int ks = 0; ks < 2; ks++) {
            uint32_t af[MI][4], bf[NI / 2][4];
            #pragma unroll
            for (int mi = 0; mi < MI; mi++) {
                const int r = wm * WTM + mi * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, ch = ks * 2 + (lane >> 4);
                ldsm4(af[mi], smem_u32(a + r * 64 + ((ch ^ ((r >> 1) & 3)) << 4)));
            }
            #pragma unroll
            for (int nj = 0; nj < NI / 2; nj++) {
                const int r = wn * WTN + nj * 16 + (lane & 7) + ((lane >> 4) & 1) * 8, ch = ks * 2 + ((lane >> 3) & 1);
                ldsm4(bf[nj], smem_u32(b + r * 64 + ((ch ^ ((r >> 1) & 3)) << 4)));
            }
            #pragma unroll
            for (int mi = 0; mi < MI; mi++)
                #pragma unroll
                for (int ni = 0; ni < NI; ni++) mma_s8(acc[mi][ni], af[mi], bf[ni / 2][(ni & 1) * 2], bf[ni / 2][(ni & 1) * 2 + 1]);
        }
    }
    cp_wait<0>();
    const int g = lane >> 2, t = lane & 3;
    #pragma unroll
    for (int mi = 0; mi < MI; mi++) {
        const int i = ((bm * BM + wm * WTM + mi * 16) >> 4) * 8 + g;
        #pragma unroll
        for (int ni = 0; ni < NI; ni++) {
            #pragma unroll
            for (int e = 0; e < 2; e++) {
                const int j = bn * BN + wn * WTN + ni * 8 + 2 * t + e;
                if (i >= rows || j >= cols) continue;
                const long long z = (long long)acc[mi][ni][e] * 256 + acc[mi][ni][2 + e];
                if (ws) atomicAdd((unsigned long long*)&ws[(size_t)i * wsld + j], (unsigned long long)z);
                else out[(size_t)i * stride + j] = round_sat(z + (long long)sw[j] * 128, pm[j], ps[j]);
            }
        }
    }
}

// the K range was split between blocks: add the terms in 128 and round
__global__ void lin_finish(const long long* ws, int wsld, const int32_t* sw, const uint16_t* pm, const uint8_t* ps, int rows, int cols, int16_t* out, size_t stride) {
    const size_t t = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (t >= (size_t)rows * cols) return;
    const int i = (int)(t / cols), j = (int)(t % cols);
    out[(size_t)i * stride + j] = round_sat(ws[(size_t)i * wsld + j] + (long long)sw[j] * 128, pm[j], ps[j]);
}

// out[i * stride + j] = round_sat(sum_k a[i][k] b[j][k], m, s); both operands split (sa, sb = the sums of their rows).
#define DSTRIP 2
__global__ void __launch_bounds__(WARPS * 32) dot_kernel(const int8_t* ahi, const int8_t* alo, const int8_t* bhi, const int8_t* blo,
                                                         const long long* sa, const long long* sb,
                                                         int m, int s, int rows, int cols, int mtiles, int ntiles, int kb,
                                                         int16_t* out, size_t stride) {
    __shared__ __align__(32) int32_t sc[WARPS][4 * DSTRIP][256];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int strips = ntiles / DSTRIP;
    const size_t id = (size_t)blockIdx.x * WARPS + warp;
    if (id >= (size_t)mtiles * strips) return;
    const int ti = (int)(id / strips), tj0 = (int)(id % strips) * DSTRIP;

    wmma::fragment<wmma::accumulator, 16, 16, 16, int> hh[DSTRIP], hl[DSTRIP], lh[DSTRIP], ll[DSTRIP]; // at most 2^16 * 2^14 = 2^30
    #pragma unroll
    for (int u = 0; u < DSTRIP; u++) {
        wmma::fill_fragment(hh[u], 0); wmma::fill_fragment(hl[u], 0); wmma::fill_fragment(lh[u], 0); wmma::fill_fragment(ll[u], 0);
    }
    for (int b = 0; b < kb; b++) {
        FragAs ah, al;
        wmma::load_matrix_sync(ah, (const signed char*)ahi + ((size_t)ti * kb + b) * 256, 16);
        wmma::load_matrix_sync(al, (const signed char*)alo + ((size_t)ti * kb + b) * 256, 16);
        #pragma unroll
        for (int u = 0; u < DSTRIP; u++) {
            FragBs bh, bl;
            wmma::load_matrix_sync(bh, (const signed char*)bhi + ((size_t)(tj0 + u) * kb + b) * 256, 16);
            wmma::load_matrix_sync(bl, (const signed char*)blo + ((size_t)(tj0 + u) * kb + b) * 256, 16);
            wmma::mma_sync(hh[u], ah, bh, hh[u]);
            wmma::mma_sync(hl[u], ah, bl, hl[u]);
            wmma::mma_sync(lh[u], al, bh, lh[u]);
            wmma::mma_sync(ll[u], al, bl, ll[u]);
        }
    }
    #pragma unroll
    for (int u = 0; u < DSTRIP; u++) {
        wmma::store_matrix_sync(&sc[warp][4 * u][0], hh[u], 16, wmma::mem_row_major);
        wmma::store_matrix_sync(&sc[warp][4 * u + 1][0], hl[u], 16, wmma::mem_row_major);
        wmma::store_matrix_sync(&sc[warp][4 * u + 2][0], lh[u], 16, wmma::mem_row_major);
        wmma::store_matrix_sync(&sc[warp][4 * u + 3][0], ll[u], 16, wmma::mem_row_major);
    }
    __syncwarp();
    const int r = lane >> 1, c0 = (lane & 1) * 8;
    const int i = ti * 16 + r;
    if (i >= rows) return;
    for (int u = 0; u < DSTRIP; u++) {
        for (int c = c0; c < c0 + 8; c++) {
            const int j = (tj0 + u) * 16 + c;
            if (j >= cols) break;
            const int at = r * 16 + c;
            const long long z = (long long)sc[warp][4 * u][at] * 65536
                + ((long long)sc[warp][4 * u + 1][at] + (long long)sc[warp][4 * u + 2][at]) * 256
                + (long long)sc[warp][4 * u + 3][at]
                + (sa[i] + sb[j]) * 128 - (long long)kb * 16 * 16384;
            out[(size_t)i * stride + j] = round_sat(z, m, s);
        }
    }
}

// ---------------------------------------------------------------- softmax

// 2^(-f / 256) * 2^30, copied from the table of the chain (src/int16_exp2.rs) by vearl_i16_exp2
__constant__ long long EXP2_Q30[256];
#define EXP_CUT (24 * 256)

__device__ __forceinline__ long long softmax_weight(int top, int v, long long m, int s) {
    const long long idx = ((long long)(top - v) * m + (1LL << (s - 1))) >> s;
    return idx < EXP_CUT ? EXP2_Q30[idx & 255] >> (idx >> 8) : 0LL;
}

// the integer softmax of int16::softmax_row, one block of 128 threads per row of `cols` values; causal: the row r sees the columns 0..=r % cols.
// The maximum and the sum are integers (exact in any order), the weights and the divisions are the same expressions as the CPU's.
#define SM_THREADS 128
__global__ void __launch_bounds__(SM_THREADS) softmax_kernel(const int16_t* x, int rows, int cols, int m, int s, int causal, int16_t* out) {
    __shared__ int top_p[SM_THREADS / 32];
    __shared__ long long sum_p[SM_THREADS / 32];
    __shared__ int top_s;
    __shared__ long long sum_s;
    const int r = blockIdx.x;
    const int16_t* in = x + (size_t)r * cols;
    int16_t* o = out + (size_t)r * cols;
    const int seen = causal ? r % cols + 1 : cols;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    int top = -32768;
    for (int j = threadIdx.x; j < seen; j += SM_THREADS) top = max(top, (int)in[j]);
    for (int d = 16; d > 0; d >>= 1) top = max(top, __shfl_xor_sync(0xffffffff, top, d));
    if (lane == 0) top_p[wp] = top;
    __syncthreads();
    if (threadIdx.x == 0) {
        int t = top_p[0];
        for (int w = 1; w < SM_THREADS / 32; w++) t = max(t, top_p[w]);
        top_s = t;
    }
    __syncthreads();
    top = top_s;
    long long sum = 0;
    for (int j = threadIdx.x; j < seen; j += SM_THREADS) sum += softmax_weight(top, in[j], m, s);
    for (int d = 16; d > 0; d >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, d);
    if (lane == 0) sum_p[wp] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        long long t = 0;
        for (int w = 0; w < SM_THREADS / 32; w++) t += sum_p[w];
        sum_s = t;
    }
    __syncthreads();
    const unsigned long long sm = (unsigned long long)sum_s;
    for (int j = threadIdx.x; j < cols; j += SM_THREADS) {
        o[j] = j < seen ? (int16_t)((2 * ((unsigned long long)softmax_weight(top, in[j], m, s) * 32767) + sm) / (2 * sm)) : (int16_t)0;
    }
}

// ---------------------------------------------------------------- the other operations of a program, exact integers (src/int16.rs is the reference)

__device__ __forceinline__ int16_t sat16(long long v) { return (int16_t)(v > 32767 ? 32767 : v < -32767 ? -32767 : v); }
__device__ __forceinline__ long long rhu(long long v, int s) { return (v + (1LL << (s - 1))) >> s; }
// floor(n / d), d > 0
__device__ __forceinline__ long long fdiv(long long n, long long d) { long long q = n / d; if ((n % d) != 0 && n < 0) q--; return q; }
// floor of the square root of x (x < 2^63)
__device__ __forceinline__ unsigned long long isqrt64(unsigned long long x) {
    if (x < 2) return x;
    unsigned long long r = (unsigned long long)sqrt((double)x);
    while (r * r > x) r--;
    while ((r + 1) * (r + 1) <= x) r++;
    return r;
}

__global__ void k_embedt(int16_t* out, const int16_t* tab, const int* tok, int T, int cols, int ec) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)T * cols) return;
    out[i] = tab[(size_t)tok[i / cols] * ec + i % cols];
}

// one block per group of g features: r = max(1, isqrt(floor(sum v^2 * 65536 / g))), out = sat(nearest(v * gain / r))
__global__ void k_rms(const int16_t* x, int16_t* out, int g, const long long* gain, int gainlen) {
    __shared__ long long part[32];
    __shared__ long long r_s;
    const int16_t* in = x + (size_t)blockIdx.x * g;
    int16_t* o = out + (size_t)blockIdx.x * g;
    long long sq = 0;
    for (int i = threadIdx.x; i < g; i += blockDim.x) sq += (long long)in[i] * in[i];
    for (int d = 16; d > 0; d >>= 1) sq += __shfl_down_sync(0xffffffff, sq, d);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        long long tot = 0;
        for (int w = 0; w < (int)(blockDim.x + 31) / 32; w++) tot += part[w];
        long long r = (long long)isqrt64((((unsigned long long)tot) << 16) / (unsigned long long)g);
        r_s = r < 1 ? 1 : r;
    }
    __syncthreads();
    const long long r = r_s;
    for (int i = threadIdx.x; i < g; i += blockDim.x) {
        const long long a = (long long)in[i] * gain[gainlen == 1 ? 0 : i];
        o[i] = sat16(fdiv(2 * a + r, 2 * r));
    }
}

__global__ void k_rope(const int16_t* x, int16_t* out, int cols, int hd, const int16_t* cs, const int16_t* sn, size_t pairs) {
    const size_t f = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (f >= pairs) return;
    const int half = hd / 2;
    const size_t hb = f / half;
    const int i = (int)(f % half);
    const size_t base = hb * hd;
    const size_t t = base / cols;
    const long long a = x[base + i], b = x[base + half + i], c = cs[t * half + i], d = sn[t * half + i];
    out[base + i] = sat16(rhu(a * c - b * d, 14));
    out[base + half + i] = sat16(rhu(b * c + a * d, 14));
}

__global__ void k_lut(const int16_t* x, int16_t* out, const int16_t* tab, size_t n) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) out[i] = tab[(int)x[i] + 32768];
}
__global__ void k_mul(const int16_t* a, const int16_t* b, int16_t* out, size_t n, long long m, int s) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) out[i] = sat16(rhu((long long)a[i] * b[i] * m, s));
}
__global__ void k_add(const int16_t* a, const int16_t* b, int16_t* out, size_t n, long long ma, long long mb, int s) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) out[i] = sat16(rhu((long long)a[i] * ma + (long long)b[i] * mb, s));
}
__global__ void k_bias(const int16_t* a, const int16_t* tab, int16_t* out, size_t n, int cols) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) out[i] = sat16((long long)a[i] + tab[i % cols]);
}
// out (xc, xr): out[r][c] = x[c][r]
__global__ void k_transpose(const int16_t* x, int16_t* out, int xr, int xc) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)xr * xc) return;
    const size_t r = i / xr, c = i % xr;
    out[i] = x[c * xc + r];
}
// Batched products of two int16 matrices on the tensor cores, exact (the four partial products of the high and low bytes, as in dot_kernel):
//   out_h[i][j] = round_sat(sum_k A_h[i][k] * B_h[j][k]),  A_h = A + h * aB (row stride aS),  B_h = B + (h / grp) * bB (row stride bS),
//   out_h = out + h * oB (row stride oS);  batches h < gridDim.z.  The attention of every head is one launch: Scores (A = q, B = k, K = head size)
//   and Context (A = the probabilities, B = the transposed values, K = number of keys).
// A warp computes 16 rows x 32 columns; the operands are read from global memory (L1/L2) and split into bytes in registers.
// v = 256 * hi + lo + 128: sum a*b = 65536 hh + 256 (hl + lh) + ll + 128 (sum a + sum b) - 16384 Kp (the padding is the value 0).
__global__ void __launch_bounds__(128) bdot_tc(const int16_t* A, size_t aB, size_t aS, const int16_t* B, size_t bB, size_t bS, int grp,
                                               int16_t* out, size_t oB, size_t oS, int M, int N, int K, int m, int s) {
    const int h = blockIdx.z;
    A += (size_t)h * aB;
    B += (size_t)(h / grp) * bB;
    out += (size_t)h * oB;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int r0 = (blockIdx.y * 4 + warp) * 16, c0 = blockIdx.x * 32;
    if (r0 >= M) return; // no barrier below: a whole warp may leave
    int acc[4][4][4];
    #pragma unroll
    for (int p = 0; p < 4; p++)
        #pragma unroll
        for (int n = 0; n < 4; n++)
            #pragma unroll
            for (int e = 0; e < 4; e++) acc[p][n][e] = 0; // p: hh, hl, lh, ll
    long long sa[2] = {0, 0}, sb[4] = {0, 0, 0, 0};
    for (int k0 = 0; k0 < K; k0 += 32) {
        uint32_t ah[4], al[4];
        #pragma unroll
        for (int q = 0; q < 4; q++) { // q: a0 (row g, k 4t), a1 (row g + 8, k 4t), a2 (row g, k 4t + 16), a3 (row g + 8, k 4t + 16)
            const int row = r0 + g + 8 * (q & 1), kb = k0 + 4 * t + 16 * (q >> 1);
            uint32_t hi = 0, lo = 0;
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                const int v = (row < M && kb + u < K) ? (int)A[(size_t)row * aS + kb + u] : 0;
                hi |= (uint32_t)(uint8_t)(int8_t)(v >> 8) << (8 * u);
                lo |= (uint32_t)(uint8_t)(int8_t)((v & 255) - 128) << (8 * u);
                sa[q & 1] += v;
            }
            ah[q] = hi; al[q] = lo;
        }
        #pragma unroll
        for (int n = 0; n < 4; n++) {
            const int col = c0 + n * 8 + g;
            uint32_t bh[2], bl[2];
            #pragma unroll
            for (int q = 0; q < 2; q++) { // b0 (k 4t), b1 (k 4t + 16)
                const int kb = k0 + 4 * t + 16 * q;
                uint32_t hi = 0, lo = 0;
                #pragma unroll
                for (int u = 0; u < 4; u++) {
                    const int v = (col < N && kb + u < K) ? (int)B[(size_t)col * bS + kb + u] : 0;
                    hi |= (uint32_t)(uint8_t)(int8_t)(v >> 8) << (8 * u);
                    lo |= (uint32_t)(uint8_t)(int8_t)((v & 255) - 128) << (8 * u);
                    sb[n] += v;
                }
                bh[q] = hi; bl[q] = lo;
            }
            mma_s8(acc[0][n], ah, bh[0], bh[1]);
            mma_s8(acc[1][n], ah, bl[0], bl[1]);
            mma_s8(acc[2][n], al, bh[0], bh[1]);
            mma_s8(acc[3][n], al, bl[0], bl[1]);
        }
    }
    // the sums of a row of A are spread over the 4 lanes of its quad; a column of B is the one the quad of lane 4 * col holds
    #pragma unroll
    for (int r = 0; r < 2; r++) { sa[r] += __shfl_xor_sync(0xffffffff, sa[r], 1); sa[r] += __shfl_xor_sync(0xffffffff, sa[r], 2); }
    #pragma unroll
    for (int n = 0; n < 4; n++) { sb[n] += __shfl_xor_sync(0xffffffff, sb[n], 1); sb[n] += __shfl_xor_sync(0xffffffff, sb[n], 2); }
    const long long kc = (long long)((K + 31) / 32 * 32) * 16384;
    #pragma unroll
    for (int n = 0; n < 4; n++) {
        #pragma unroll
        for (int e = 0; e < 2; e++) {
            const long long sbc = __shfl_sync(0xffffffff, sb[n], (2 * t + e) * 4);
            const int col = c0 + n * 8 + 2 * t + e;
            #pragma unroll
            for (int rh = 0; rh < 2; rh++) {
                const int row = r0 + g + 8 * rh;
                if (row >= M || col >= N) continue;
                const int i = rh * 2 + e;
                const long long z = (long long)acc[0][n][i] * 65536 + ((long long)acc[1][n][i] + acc[2][n][i]) * 256 + acc[3][n][i] + (sa[rh] + sbc) * 128 - kc;
                out[(size_t)row * oS + col] = round_sat(z, m, s);
            }
        }
    }
}

__global__ void k_hasmin(const int16_t* x, size_t n, int* flag) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n && x[i] == -32768) *flag = 1;
}

// ---------------------------------------------------------------- host side

// ---------------------------------------------------------------- BLAKE3 (derive_key mode) of the Merkle leaves of a trace
// leaf = BLAKE3 derive_key("vearl/merkle/leaf/v1", index as u64 LE ++ the values as i16 LE), as src/crypto.rs `leaf_hash`: the same bits as the blake3 crate
// (tests compare every length from 0 to 1,024 values). A leaf has at most 2,056 bytes: 1 to 3 chunks of BLAKE3.
#define B3_CHUNK_START 1u
#define B3_CHUNK_END 2u
#define B3_PARENT 4u
#define B3_ROOT 8u
#define B3_DKC 32u
#define B3_DKM 64u

__host__ __device__ __forceinline__ uint32_t b3_rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

#define B3_G(a, b, c, d, mx, my) \
    v[a] = v[a] + v[b] + (mx); v[d] = b3_rotr(v[d] ^ v[a], 16); v[c] = v[c] + v[d]; v[b] = b3_rotr(v[b] ^ v[c], 12); \
    v[a] = v[a] + v[b] + (my); v[d] = b3_rotr(v[d] ^ v[a], 8);  v[c] = v[c] + v[d]; v[b] = b3_rotr(v[b] ^ v[c], 7);

// the compression function: the chaining value `cv` and a block of 16 words give the 8 words of the new chaining value (written to out, which may be cv)
__host__ __device__ __forceinline__ void b3_compress(const uint32_t* cv, const uint32_t* blk, uint32_t ctr_lo, uint32_t ctr_hi, uint32_t blen, uint32_t flags, uint32_t* out) {
    const int PERM[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};
    uint32_t v[16], m[16];
    #pragma unroll
    for (int i = 0; i < 8; i++) v[i] = cv[i];
    v[8] = 0x6A09E667u; v[9] = 0xBB67AE85u; v[10] = 0x3C6EF372u; v[11] = 0xA54FF53Au;
    v[12] = ctr_lo; v[13] = ctr_hi; v[14] = blen; v[15] = flags;
    #pragma unroll
    for (int i = 0; i < 16; i++) m[i] = blk[i];
    #pragma unroll
    for (int r = 0; r < 7; r++) {
        B3_G(0, 4, 8, 12, m[0], m[1]) B3_G(1, 5, 9, 13, m[2], m[3]) B3_G(2, 6, 10, 14, m[4], m[5]) B3_G(3, 7, 11, 15, m[6], m[7])
        B3_G(0, 5, 10, 15, m[8], m[9]) B3_G(1, 6, 11, 12, m[10], m[11]) B3_G(2, 7, 8, 13, m[12], m[13]) B3_G(3, 4, 9, 14, m[14], m[15])
        if (r < 6) {
            uint32_t t[16];
            #pragma unroll
            for (int i = 0; i < 16; i++) t[i] = m[PERM[i]];
            #pragma unroll
            for (int i = 0; i < 16; i++) m[i] = t[i];
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; i++) out[i] = v[i] ^ v[i + 8];
}

// the key of derive_key mode for a context string of at most 64 bytes: the hash of the string under the IV, with the context flag
static void b3_context_key(const char* s, uint32_t* out) {
    const uint32_t IV8[8] = {0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au, 0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u};
    uint8_t b[64] = {0};
    const size_t len = strlen(s);
    memcpy(b, s, len < 64 ? len : 64);
    uint32_t blk[16];
    memcpy(blk, b, 64); // little-endian hosts only (x86-64, aarch64): the words of the block are the little-endian words of the bytes
    b3_compress(IV8, blk, 0, 0, (uint32_t)len, B3_CHUNK_START | B3_CHUNK_END | B3_ROOT | B3_DKC, out);
}

struct LeafJob { size_t off, len, first, dst, root, chunk0 = 0; }; // a tensor: its place in the arena, its number of values, the index of its first leaf (all tensors one after the other), the node index of its first leaf in the tree buffer, of its root
struct B3Key { uint32_t w[8]; };

// the values 2p and 2p + 1 of a leaf (n values from `v`, 2-byte aligned only) as one little-endian word; 0 past the end: the message is zero padded
__device__ __forceinline__ uint32_t leaf_pair(const uint32_t* w, bool odd, int n, int p) {
    if (2 * p >= n) return 0u;
    if (2 * p + 1 >= n) return odd ? (w[p] >> 16) : (w[p] & 0xFFFFu); // the last value alone
    return odd ? ((w[p] >> 16) | (w[p + 1] << 16)) : w[p];
}

// One warp hashes 32 leaves, a lane each. The lanes do not read their own leaf (a stride of 2 KB between neighbours: the card read 7.5 times the data):
// for every block of 64 bytes together, the 32 lanes load the 32 blocks (16 consecutive words each, coalesced) into shared memory, then each lane takes its own.
#define LEAF_WARPS 4
__global__ void __launch_bounds__(LEAF_WARPS * 32) k_leaves(const int16_t* arena, const LeafJob* jobs, int njobs, size_t total, B3Key key, uint32_t* out) {
    __shared__ uint32_t tile[LEAF_WARPS][32 * 17]; // 17 words a row: the lane t reads word w at 17 t + w, which never meets another lane on a bank
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    uint32_t* tl = tile[warp];
    const size_t g0 = ((size_t)blockIdx.x * LEAF_WARPS + warp) * 32;
    const size_t g = g0 + lane;
    const bool live = g < total;
    const size_t gq = live ? g : total - 1; // a lane past the end looks at the last leaf and writes nothing
    int lo = 0, hi = njobs - 1; // the last job whose first leaf is <= gq
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (jobs[mid].first <= gq) lo = mid; else hi = mid - 1;
    }
    const LeafJob jb = jobs[lo];
    const size_t c = gq - jb.first, start = c * 1024;
    const int n = (int)min((size_t)1024, jb.len - start);
    const int16_t* v = arena + jb.off + start;
    const int odd = (int)(((size_t)v >> 1) & 1);
    const unsigned long long wptr = (unsigned long long)((size_t)v & ~(size_t)3); // when odd, the first value is the high half of w[0]
    const int L = 8 + 2 * n, C = (L + 1023) / 1024;
    const uint32_t c_lo = (uint32_t)(jb.chunk0 + c); // a chunk index below 2^32: the high word of the index is zero
    uint32_t cvs[3][8], res[8];
    #pragma unroll
    for (int ch = 0; ch < 3; ch++) {
        // chunks of this leaf: none when ch >= C. The warp goes on while one lane has a block here.
        const int clen = ch < C ? min(1024, L - 1024 * ch) : 0, nbl = (clen + 63) / 64;
        int maxn = nbl;
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) maxn = max(maxn, __shfl_xor_sync(0xffffffffu, maxn, d));
        uint32_t cv[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) cv[i] = key.w[i];
        #pragma unroll 1
        for (int b = 0; b < maxn; b++) {
            const int wb = (1024 * ch + 64 * b) / 4; // index of the first word of the block in the message
            #pragma unroll 4
            for (int q = 0; q < 16; q++) {
                const int lq = 2 * q + (lane >> 4); // this lane loads one word of the block of the leaf lq
                const unsigned long long wp = __shfl_sync(0xffffffffu, wptr, lq);
                const int od = __shfl_sync(0xffffffffu, odd, lq), nn = __shfl_sync(0xffffffffu, n, lq);
                const uint32_t cl = __shfl_sync(0xffffffffu, c_lo, lq);
                const int j = wb + (lane & 15);
                tl[lq * 17 + (lane & 15)] = j == 0 ? cl : j == 1 ? 0u : leaf_pair((const uint32_t*)wp, od != 0, nn, j - 2);
            }
            __syncwarp();
            if (b < nbl) {
                uint32_t blk[16];
                #pragma unroll
                for (int t = 0; t < 16; t++) blk[t] = tl[lane * 17 + t];
                const uint32_t f = B3_DKM | (b == 0 ? B3_CHUNK_START : 0u) | (b == nbl - 1 ? B3_CHUNK_END : 0u) | ((C == 1 && b == nbl - 1) ? B3_ROOT : 0u);
                b3_compress(cv, blk, (uint32_t)ch, 0u, b == nbl - 1 ? (uint32_t)(clen - 64 * b) : 64u, f, cv);
            }
            __syncwarp();
        }
        #pragma unroll
        for (int i = 0; i < 8; i++) cvs[ch][i] = cv[i];
    }
    if (C == 1) {
        #pragma unroll
        for (int i = 0; i < 8; i++) res[i] = cvs[0][i];
    } else {
        uint32_t blk[16], left[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) { blk[i] = cvs[0][i]; blk[8 + i] = cvs[1][i]; }
        if (C == 2) {
            b3_compress(key.w, blk, 0u, 0u, 64u, B3_PARENT | B3_DKM | B3_ROOT, res);
        } else { // three chunks: the left subtree holds two of them
            b3_compress(key.w, blk, 0u, 0u, 64u, B3_PARENT | B3_DKM, left);
            #pragma unroll
            for (int i = 0; i < 8; i++) { blk[i] = left[i]; blk[8 + i] = cvs[2][i]; }
            b3_compress(key.w, blk, 0u, 0u, 64u, B3_PARENT | B3_DKM | B3_ROOT, res);
        }
    }
    if (live) {
        #pragma unroll
        for (int i = 0; i < 8; i++) out[(jb.dst + c) * 8 + i] = res[i];
    }
}

// one level of the Merkle trees of all the tensors: node = BLAKE3 derive_key("vearl/merkle/node/v1", left ++ right), as src/crypto.rs `node`
struct LevelJob { size_t in, out, first, pairs; }; // the first node of the level below and of this level (indexes of 32-byte hashes), the first pair of this tensor among all pairs of the level

__global__ void __launch_bounds__(128) k_nodes(const LevelJob* jobs, int njobs, size_t total, B3Key key, uint32_t* nodes) {
    const size_t g = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (g >= total) return;
    int lo = 0, hi = njobs - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (jobs[mid].first <= g) lo = mid; else hi = mid - 1;
    }
    const LevelJob jb = jobs[lo];
    const size_t i = g - jb.first;
    const uint32_t* l = nodes + (jb.in + 2 * i) * 8;
    uint32_t blk[16], res[8];
    #pragma unroll
    for (int t = 0; t < 16; t++) blk[t] = l[t]; // the left and the right child are next to each other
    b3_compress(key.w, blk, 0u, 0u, 64u, B3_DKM | B3_CHUNK_START | B3_CHUNK_END | B3_ROOT, res);
    #pragma unroll
    for (int t = 0; t < 8; t++) nodes[(jb.out + i) * 8 + t] = res[t];
}

__global__ void k_gather_roots(const LeafJob* jobs, int n, const uint32_t* nodes, uint32_t* roots) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    #pragma unroll
    for (int t = 0; t < 8; t++) roots[j * 8 + t] = nodes[jobs[j].root * 8 + t];
}

struct Buf {
    void* p = nullptr;
    size_t n = 0;
    int need(size_t bytes) {
        if (bytes <= n) return 0;
        if (p) cudaFree(p);
        p = nullptr;
        n = 0;
        CK(cudaMalloc(&p, bytes));
        n = bytes;
        return 0;
    }
};

struct Mat {
    int8_t* w;
    int32_t* sw;
    uint16_t* m;
    uint8_t* s;
    int rows, cols, np, kp; // np: rows padded to 256, kp: columns padded to 64
};

// A copier thread that brings the tensors of a run back to the host while the card is still computing the next ones.
struct Fetch {
    std::thread th;
    std::mutex mu;
    std::condition_variable cv;
    int published = 0;   // tensors whose kernel is queued (and whose event is recorded)
    bool abort = false;
    int rc = 0;
    bool running = false;
    std::vector<size_t> src, len; // per tensor: place in the arena and number of values to bring
    std::vector<int16_t*> dst;
    std::vector<cudaEvent_t> ev;  // per tensor: recorded after its kernel
};

struct Ctx {
    int dev;
    std::vector<Mat> mats;
    Buf in[2], ahi, alo, bhi, blo, sa, sb, out, ws;
    int sms = 0;
    int16_t* arena = nullptr; size_t arena_n = 0; // the tensors of a whole program run, one after the other (element offsets)
    int16_t* parena = nullptr; size_t parena_n = 0; // the arena of the run before, kept on the card for the next step of a generation (vearl_i16_r_retire)
    int* tok = nullptr; size_t tok_n = 0;
    std::vector<int16_t*> tabs; std::vector<long long*> gains;
    int16_t* stage[2] = {nullptr, nullptr}; // pinned host memory the results come back through
    cudaStream_t cs = nullptr; cudaEvent_t ev[2] = {nullptr, nullptr};
    int* flag = nullptr;
    Buf pack, nodes, ljobs, lvjobs, roots;
    Fetch fx;
    std::map<unsigned long long, std::pair<int, int>> tuned; // (rows bucket, np, kp) -> (tile shape, K splits): speed only, never the result
};

static int up(int v, int a) { return (v + a - 1) / a * a; }

extern "C" {

void* vearl_i16_new(int dev) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || dev < 0 || dev >= count) return nullptr;
    Ctx* c = new Ctx();
    c->dev = dev;
    cudaDeviceGetAttribute(&c->sms, cudaDevAttrMultiProcessorCount, dev);
    return c;
}

void vearl_i16_free(void* p) {
    Ctx* c = (Ctx*)p;
    if (!c) return;
    cudaSetDevice(c->dev);
    for (auto& m : c->mats) { cudaFree(m.w); cudaFree(m.sw); cudaFree(m.m); cudaFree(m.s); }
    Buf* bufs[] = {&c->in[0], &c->in[1], &c->ahi, &c->alo, &c->bhi, &c->blo, &c->sa, &c->sb, &c->out, &c->ws};
    for (Buf* b : bufs) if (b->p) cudaFree(b->p);
    if (c->arena) cudaFree(c->arena);
    if (c->parena) cudaFree(c->parena);
    for (int i = 0; i < 2; i++) { if (c->stage[i]) cudaFreeHost(c->stage[i]); if (c->ev[i]) cudaEventDestroy(c->ev[i]); }
    if (c->cs) cudaStreamDestroy(c->cs);
    if (c->flag) cudaFree(c->flag);
    if (c->pack.p) cudaFree(c->pack.p);
    for (Buf* b : {&c->nodes, &c->ljobs, &c->lvjobs, &c->roots}) if (b->p) cudaFree(b->p);
    if (c->fx.running) { { std::lock_guard<std::mutex> g(c->fx.mu); c->fx.abort = true; } c->fx.cv.notify_all(); c->fx.th.join(); }
    for (auto e : c->fx.ev) cudaEventDestroy(e);
    if (c->tok) cudaFree(c->tok);
    for (auto t : c->tabs) cudaFree(t);
    for (auto g : c->gains) cudaFree(g);
    delete c;
}

// the table of the softmax (256 values), for the device
int vearl_i16_exp2(void* p, const long long* table) {
    Ctx* c = (Ctx*)p;
    CK(cudaSetDevice(c->dev));
    CK(cudaMemcpyToSymbol(EXP2_Q30, table, 256 * sizeof(long long)));
    return 0;
}

// softmax of the rows of in[0], written to out
int vearl_i16_softmax(void* p, int rows, int cols, int m, int s, int causal) {
    Ctx* c = (Ctx*)p;
    if (rows <= 0 || cols <= 0 || m < 0 || m > 32767 || s < 1 || s > 62) return -1;
    CK(cudaSetDevice(c->dev));
    softmax_kernel<<<(unsigned)rows, SM_THREADS>>>((const int16_t*)c->in[0].p, rows, cols, m, s, causal, (int16_t*)c->out.p);
    CK(cudaGetLastError());
    return 0;
}

// uploads one weight matrix; returns its handle, or -1 (not enough memory)
int vearl_i16_mat(void* p, const int8_t* w, int rows, int cols, const uint16_t* m, const uint8_t* s) {
    Ctx* c = (Ctx*)p;
    if (rows <= 0 || cols <= 0 || cols > MAX_K) return -1;
    CK(cudaSetDevice(c->dev));
    Mat mt = {nullptr, nullptr, nullptr, nullptr, rows, cols, up(rows, 256), up(cols, 64)};
    const size_t bytes = (size_t)mt.np * mt.kp;
    if (c->in[0].need((size_t)rows * cols)) return -1;
    if (cudaMalloc(&mt.w, bytes) != cudaSuccess || cudaMalloc(&mt.sw, (size_t)rows * 4) != cudaSuccess || cudaMalloc(&mt.m, (size_t)rows * 2) != cudaSuccess || cudaMalloc(&mt.s, rows) != cudaSuccess) {
        cudaGetLastError();
        cudaFree(mt.w); cudaFree(mt.sw); cudaFree(mt.m); cudaFree(mt.s);
        return -1;
    }
    CK(cudaMemcpy(c->in[0].p, w, (size_t)rows * cols, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(mt.m, m, (size_t)rows * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(mt.s, s, rows, cudaMemcpyHostToDevice));
    pack_rows<<<(unsigned)((bytes + 255) / 256), 256>>>((const int8_t*)c->in[0].p, rows, cols, mt.np, mt.kp, mt.w);
    CK(cudaGetLastError());
    sum_i8<<<(unsigned)((rows + 255) / 256), 256>>>((const int8_t*)c->in[0].p, rows, cols, mt.sw);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    c->mats.push_back(mt);
    return (int)c->mats.size() - 1;
}

// copies an int16 tensor to input slot 0 or 1
int vearl_i16_load(void* p, int slot, const int16_t* data, size_t len) {
    Ctx* c = (Ctx*)p;
    if (slot < 0 || slot > 1 || len == 0) return -1;
    CK(cudaSetDevice(c->dev));
    if (c->in[slot].need(len * 2)) return -1;
    CK(cudaMemcpy(c->in[slot].p, data, len * 2, cudaMemcpyHostToDevice));
    return 0;
}

int vearl_i16_out_begin(void* p, size_t len) {
    Ctx* c = (Ctx*)p;
    CK(cudaSetDevice(c->dev));
    return c->out.need(len * 2);
}

int vearl_i16_out_end(void* p, int16_t* data, size_t len) {
    Ctx* c = (Ctx*)p;
    CK(cudaSetDevice(c->dev));
    CK(cudaMemcpy(data, c->out.p, len * 2, cudaMemcpyDeviceToHost));
    CK(cudaGetLastError());
    return 0;
}

static int split(Ctx* c, int slot, size_t off, size_t stride, int rows, int cols, int rp, int kp, Buf& hi, Buf& lo) {
    const size_t bytes = (size_t)rp * kp;
    if (hi.need(bytes) || lo.need(bytes)) return -1;
    split_i16<<<(unsigned)((bytes + 255) / 256), 256>>>((const int16_t*)c->in[slot].p, off, stride, rows, cols, rp, kp, (int8_t*)hi.p, (int8_t*)lo.p);
    CK(cudaGetLastError());
    return 0;
}

extern "C++" { // templates cannot have C linkage
// One launch of the tiled LINEAR with tile BM x BN, `splits` blocks sharing the K range (1 = no sharing); `groups` = rows of A' / 16, already packed.
template <int BM, int BN, int WM, int WN, int ST>
static int run_lin(Ctx* c, const Mat& m, int rows, int groups, int splits, int16_t* out, size_t stride) {
    constexpr size_t SMEM = (size_t)ST * (BM + BN) * 64;
    auto kern = lin_tc<BM, BN, WM, WN, ST>;
    CK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM));
    const int gm = (groups * 16 + BM - 1) / BM, gn = m.np / BN, KT = m.kp / 64;
    int per = (KT + splits - 1) / splits;
    splits = (KT + per - 1) / per;
    long long* ws = nullptr;
    if (splits > 1) {
        const size_t bytes = (size_t)rows * m.np * 8;
        if (c->ws.need(bytes)) return -1;
        CK(cudaMemsetAsync(c->ws.p, 0, bytes));
        ws = (long long*)c->ws.p;
    }
    int gsz = (int)(sqrt(2.0 * c->sms * BN / BM) + 0.5);
    gsz = std::max(1, std::min(gsz, gm));
    kern<<<dim3(gm * gn, 1, splits), WM * WN * 32, SMEM>>>((const int8_t*)c->ahi.p, m.w, m.sw, m.m, m.s, rows, m.rows, m.kp, per, out, stride, ws, m.np, gm, gn, gsz);
    CK(cudaGetLastError());
    if (ws) {
        lin_finish<<<(unsigned)(((size_t)rows * m.rows + 255) / 256), 256>>>(ws, m.np, m.sw, m.m, m.s, rows, m.rows, out, stride);
        CK(cudaGetLastError());
    }
    return 0;
}

// the tile shapes that can be tried: every one gives the same bits
static const int NCFG = 8;
static int run_cfg(Ctx* c, int cfg, const Mat& m, int rows, int groups, int splits, int16_t* out, size_t stride) {
    switch (cfg) {
        case 0: return run_lin<32, 128, 1, 4, 4>(c, m, rows, groups, splits, out, stride);
        case 1: return run_lin<64, 128, 2, 2, 4>(c, m, rows, groups, splits, out, stride);
        case 2: return run_lin<128, 128, 2, 4, 3>(c, m, rows, groups, splits, out, stride);
        case 3: return run_lin<64, 64, 2, 2, 4>(c, m, rows, groups, splits, out, stride);
        case 4: return run_lin<128, 64, 4, 2, 4>(c, m, rows, groups, splits, out, stride);
        case 5: return run_lin<32, 64, 1, 2, 4>(c, m, rows, groups, splits, out, stride);
        case 6: return run_lin<128, 256, 2, 4, 3>(c, m, rows, groups, splits, out, stride);
        default: return run_lin<256, 128, 4, 2, 3>(c, m, rows, groups, splits, out, stride);
    }
}
} // extern "C++"

// Picks the tile shape and the K sharing for a product the first time it is seen (time of a few runs; the results are bit for bit the same
// whatever is chosen, this only decides the speed). Set VEARL_I16_TUNE=0 to use the fixed rule instead.
extern "C++" { // MSVC refuses a C-linkage function that returns a std::pair
static std::pair<int, int> tune(Ctx* c, const Mat& m, int rows, int groups, int16_t* out, size_t stride) {
    static const bool off = getenv("VEARL_I16_TUNE") && atoi(getenv("VEARL_I16_TUNE")) == 0;
    const int fixed_cfg = rows <= 16 ? 0 : rows <= 96 ? 1 : 2;
    if (off) return {fixed_cfg, 1};
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    float best = 1e30f; std::pair<int, int> pick = {fixed_cfg, 1};
    const int KT = m.kp / 64;
    static const int BMS[NCFG] = {32, 64, 128, 64, 128, 32, 128, 256}, BNS[NCFG] = {128, 128, 128, 64, 64, 64, 256, 128};
    for (int cfg = 0; cfg < NCFG; cfg++) {
        const int blocks = ((groups * 16 + BMS[cfg] - 1) / BMS[cfg]) * (m.np / BNS[cfg]);
        for (int sp = 1; sp <= 16; sp *= 2) {
            if (sp > 1 && (sp > KT / 2 || blocks * sp > 8 * c->sms || blocks >= 2 * c->sms)) break; // sharing the K range only helps when there are few blocks
            bool ok = true;
            for (int it = 0; it < 2 && ok; it++) ok = run_cfg(c, cfg, m, rows, groups, sp, out, stride) == 0; // warm-up
            if (!ok) { cudaGetLastError(); break; }
            float t_min = 1e30f; // the least disturbed of five runs (clocks and neighbours move)
            for (int it = 0; it < 5 && ok; it++) {
                cudaEventRecord(a);
                ok = run_cfg(c, cfg, m, rows, groups, sp, out, stride) == 0;
                cudaEventRecord(b);
                float ms = 0;
                if (cudaEventSynchronize(b) != cudaSuccess) ok = false; else cudaEventElapsedTime(&ms, a, b);
                t_min = std::min(t_min, ms);
            }
            if (!ok) { cudaGetLastError(); break; }
            if (getenv("VEARL_I16_TUNE_LOG")) fprintf(stderr, "tune rows %d n %d k %d: cfg %d splits %d -> %.4f ms\n", rows, m.rows, m.cols, cfg, sp, t_min);
            if (t_min < best) { best = t_min; pick = {cfg, sp}; }
        }
    }
    cudaEventDestroy(a); cudaEventDestroy(b);
    return pick;
}
} // extern "C++"

// rows x (rows of the matrix): x = the rows src[off + i * stride ..]; written at out[i * out_stride + j]
static int lin_impl(Ctx* c, int handle, const int16_t* src, size_t off, size_t stride, int rows, int16_t* out, size_t out_stride) {
    if (handle < 0 || handle >= (int)c->mats.size() || rows <= 0) return -1;
    CK(cudaSetDevice(c->dev));
    const Mat& m = c->mats[handle];
    const int groups = (rows + 7) / 8;
    const int gpad = up(groups, 16); // A' is padded to the biggest tile (128 input rows)
    const size_t bytes = (size_t)gpad * 16 * m.kp;
    if (c->ahi.need(bytes)) return -1;
    split_stacked<<<(unsigned)(((size_t)gpad * 8 * (m.kp / 4) + 255) / 256), 256>>>(src, off, stride, rows, m.cols, gpad, m.kp, (int8_t*)c->ahi.p);
    CK(cudaGetLastError());
    int bucket = 1;
    while (bucket < groups) bucket *= 2;
    const unsigned long long key = ((unsigned long long)bucket << 40) ^ ((unsigned long long)m.np << 20) ^ (unsigned long long)m.kp;
    auto it = c->tuned.find(key);
    if (it == c->tuned.end()) it = c->tuned.emplace(key, tune(c, m, rows, groups, out, out_stride)).first;
    return run_cfg(c, it->second.first, m, rows, groups, it->second.second, out, out_stride);
}

// rows x (rows of the matrix): x = the rows in[0][off + i * stride ..]; written at out[out_off + i * out_stride + j]
int vearl_i16_linear(void* p, int handle, size_t off, size_t stride, int rows, size_t out_off, size_t out_stride) {
    Ctx* c = (Ctx*)p;
    return lin_impl(c, handle, (const int16_t*)c->in[0].p, off, stride, rows, (int16_t*)c->out.p + out_off, out_stride);
}

// a[i] = in[0][a_off + i * a_stride ..], b[j] = in[1][b_off + j * b_stride ..], k terms; written at out[out_off + i * out_stride + j]
int vearl_i16_dot(void* p, size_t a_off, size_t a_stride, int ra, size_t b_off, size_t b_stride, int rb, int k, int m, int s,
                  size_t out_off, size_t out_stride) {
    Ctx* c = (Ctx*)p;
    if (ra <= 0 || rb <= 0 || k <= 0 || k > MAX_K || m < 0 || m > 32767 || s < 1 || s > 62) return -1;
    CK(cudaSetDevice(c->dev));
    const int mp = up(ra, 16), np = up(rb, DSTRIP * 16), kp = up(k, 16);
    if (split(c, 0, a_off, a_stride, ra, k, mp, kp, c->ahi, c->alo)) return -1;
    if (split(c, 1, b_off, b_stride, rb, k, np, kp, c->bhi, c->blo)) return -1;
    if (c->sa.need((size_t)ra * 8) || c->sb.need((size_t)rb * 8)) return -1;
    sum_i16<<<(unsigned)((ra + 255) / 256), 256>>>((const int16_t*)c->in[0].p, a_off, a_stride, ra, k, (long long*)c->sa.p);
    sum_i16<<<(unsigned)((rb + 255) / 256), 256>>>((const int16_t*)c->in[1].p, b_off, b_stride, rb, k, (long long*)c->sb.p);
    CK(cudaGetLastError());
    const int mtiles = mp / 16, ntiles = np / 16;
    const size_t warps = (size_t)mtiles * (ntiles / DSTRIP);
    dot_kernel<<<(unsigned)((warps + WARPS - 1) / WARPS), WARPS * 32>>>((const int8_t*)c->ahi.p, (const int8_t*)c->alo.p,
        (const int8_t*)c->bhi.p, (const int8_t*)c->blo.p, (const long long*)c->sa.p, (const long long*)c->sb.p, m, s, ra, rb, mtiles, ntiles, kp / 16, (int16_t*)c->out.p + out_off, out_stride);
    CK(cudaGetLastError());
    return 0;
}


// ---------------------------------------------------------------- a whole program on the card: tensors stay in one arena, only the end is copied back

static inline unsigned nb(size_t n, int t = 256) { return (unsigned)((n + t - 1) / t); }

int vearl_i16_r_table(void* p, const int16_t* d, size_t n) {
    Ctx* c = (Ctx*)p;
    CK(cudaSetDevice(c->dev));
    int16_t* t = nullptr;
    if (cudaMalloc(&t, n * 2) != cudaSuccess) { cudaGetLastError(); return -1; }
    CK(cudaMemcpy(t, d, n * 2, cudaMemcpyHostToDevice));
    c->tabs.push_back(t);
    return (int)c->tabs.size() - 1;
}
int vearl_i16_r_gain(void* p, const long long* d, size_t n) {
    Ctx* c = (Ctx*)p;
    CK(cudaSetDevice(c->dev));
    long long* t = nullptr;
    if (cudaMalloc(&t, n * 8) != cudaSuccess) { cudaGetLastError(); return -1; }
    CK(cudaMemcpy(t, d, n * 8, cudaMemcpyHostToDevice));
    c->gains.push_back(t);
    return (int)c->gains.size() - 1;
}
// room for `total` values and the tokens of the run
int vearl_i16_r_begin(void* p, size_t total, const int* tokens, int T) {
    Ctx* c = (Ctx*)p;
    CK(cudaSetDevice(c->dev));
    if (total > c->arena_n) {
        if (c->arena) cudaFree(c->arena);
        c->arena = nullptr; c->arena_n = 0;
        // a little more than asked: the next step of a generation is a few rows longer and fits in the same block
        const size_t cap = total > ((size_t)1 << 28) ? total + total / 16 : total;
        if (cudaMalloc(&c->arena, cap * 2) != cudaSuccess) {
            cudaGetLastError();
            if (cudaMalloc(&c->arena, total * 2) != cudaSuccess) { cudaGetLastError(); return -1; }
            c->arena_n = total;
        } else {
            c->arena_n = cap;
        }
    }
    if ((size_t)T > c->tok_n) {
        if (c->tok) cudaFree(c->tok);
        c->tok = nullptr; c->tok_n = 0;
        if (cudaMalloc(&c->tok, (size_t)T * 4) != cudaSuccess) { cudaGetLastError(); return -1; }
        c->tok_n = T;
    }
    CK(cudaMemcpy(c->tok, tokens, (size_t)T * 4, cudaMemcpyHostToDevice));
    return 0;
}
#define AR(off) (c->arena + (off))
#define TAB(h) (c->tabs[h])
int vearl_i16_r_embedt(void* p, size_t out, int table, int T, int cols, int ec) {
    Ctx* c = (Ctx*)p;
    k_embedt<<<nb((size_t)T * cols), 256>>>(AR(out), TAB(table), c->tok, T, cols, ec);
    CK(cudaGetLastError());
    return 0;
}
int vearl_i16_r_linear(void* p, int handle, size_t x, int kk, int rows, size_t out, int cols) {
    Ctx* c = (Ctx*)p;
    return lin_impl(c, handle, AR(0), x, kk, rows, AR(out), cols);
}
int vearl_i16_r_rms(void* p, size_t x, size_t out, int rows, int cols, int g, int gain, int gainlen) {
    Ctx* c = (Ctx*)p;
    k_rms<<<(unsigned)((size_t)rows * cols / g), 128>>>(AR(x), AR(out), g, c->gains[gain], gainlen);
    CK(cudaGetLastError());
    return 0;
}
int vearl_i16_r_rope(void* p, size_t x, size_t out, int rows, int cols, int hd, int cs, int sn) {
    Ctx* c = (Ctx*)p;
    const size_t pairs = (size_t)rows * cols / hd * (hd / 2);
    k_rope<<<nb(pairs), 256>>>(AR(x), AR(out), cols, hd, TAB(cs), TAB(sn), pairs);
    CK(cudaGetLastError());
    return 0;
}
int vearl_i16_r_softmax(void* p, size_t x, size_t out, int rows, int cols, int m, int s, int causal) {
    Ctx* c = (Ctx*)p;
    softmax_kernel<<<(unsigned)rows, SM_THREADS>>>(AR(x), rows, cols, m, s, causal, AR(out));
    CK(cudaGetLastError());
    return 0;
}
int vearl_i16_r_lut(void* p, size_t x, size_t out, size_t n, int table) {
    Ctx* c = (Ctx*)p;
    k_lut<<<nb(n), 256>>>(AR(x), AR(out), TAB(table), n);
    CK(cudaGetLastError());
    return 0;
}
int vearl_i16_r_mul(void* p, size_t a, size_t b, size_t out, size_t n, int m, int s) {
    Ctx* c = (Ctx*)p;
    k_mul<<<nb(n), 256>>>(AR(a), AR(b), AR(out), n, m, s);
    CK(cudaGetLastError());
    return 0;
}
int vearl_i16_r_add(void* p, size_t a, size_t b, size_t out, size_t n, int ma, int mb, int s) {
    Ctx* c = (Ctx*)p;
    k_add<<<nb(n), 256>>>(AR(a), AR(b), AR(out), n, ma, mb, s);
    CK(cudaGetLastError());
    return 0;
}
int vearl_i16_r_bias(void* p, size_t x, size_t out, size_t n, int cols, int table) {
    Ctx* c = (Ctx*)p;
    k_bias<<<nb(n), 256>>>(AR(x), TAB(table), AR(out), n, cols);
    CK(cudaGetLastError());
    return 0;
}
int vearl_i16_r_transpose(void* p, size_t x, size_t out, int xr, int xc) {
    Ctx* c = (Ctx*)p;
    k_transpose<<<nb((size_t)xr * xc), 256>>>(AR(x), AR(out), xr, xc);
    CK(cudaGetLastError());
    return 0;
}
int vearl_i16_r_copy(void* p, size_t x, size_t out, size_t n) {
    Ctx* c = (Ctx*)p;
    CK(cudaMemcpyAsync(AR(out), AR(x), n * 2, cudaMemcpyDeviceToDevice));
    return 0;
}
int vearl_i16_r_scores(void* p, size_t q, size_t k, size_t out, int T, int heads, int kv, int hd, int m, int s) {
    Ctx* c = (Ctx*)p;
    dim3 g((unsigned)((T + 31) / 32), (unsigned)((T + 63) / 64), (unsigned)heads);
    bdot_tc<<<g, 128>>>(AR(q), hd, (size_t)heads * hd, AR(k), hd, (size_t)kv * hd, heads / kv, AR(out), (size_t)T * T, T, T, T, hd, m, s);
    CK(cudaGetLastError());
    return 0;
}
int vearl_i16_r_context(void* p, size_t pr, size_t vt, size_t out, int T, int heads, int kv, int hd, int Tk, int m, int s) {
    Ctx* c = (Ctx*)p;
    dim3 g((unsigned)((hd + 31) / 32), (unsigned)((T + 63) / 64), (unsigned)heads);
    bdot_tc<<<g, 128>>>(AR(pr), (size_t)T * Tk, Tk, AR(vt), (size_t)hd * Tk, Tk, heads / kv, AR(out), hd, (size_t)heads * hd, T, hd, Tk, m, s);
    CK(cudaGetLastError());
    return 0;
}
int vearl_i16_r_fetch(void* p, size_t off, size_t len, int16_t* host) {
    Ctx* c = (Ctx*)p;
    CK(cudaSetDevice(c->dev));
    CK(cudaMemcpy(host, AR(off), len * 2, cudaMemcpyDeviceToHost));
    return 0;
}


// 1 when some value of arena[off .. off + len] is -32768 (forbidden); -1: error
int vearl_i16_r_has_min(void* p, size_t off, size_t len) {
    Ctx* c = (Ctx*)p;
    CK(cudaSetDevice(c->dev));
    if (!c->flag && cudaMalloc(&c->flag, 4) != cudaSuccess) { cudaGetLastError(); return -1; }
    CK(cudaMemset(c->flag, 0, 4));
    k_hasmin<<<nb(len), 256>>>(c->arena + off, len, c->flag);
    CK(cudaGetLastError());
    int f = 0;
    CK(cudaMemcpy(&f, c->flag, 4, cudaMemcpyDeviceToHost));
    return f;
}

// the same check in three steps, so that a run of many operations waits once: reset, then one launch per tensor (asynchronous), then the result
int vearl_i16_r_min_reset(void* p) {
    Ctx* c = (Ctx*)p;
    CK(cudaSetDevice(c->dev));
    if (!c->flag && cudaMalloc(&c->flag, 4) != cudaSuccess) { cudaGetLastError(); return -1; }
    CK(cudaMemsetAsync(c->flag, 0, 4));
    return 0;
}

int vearl_i16_r_min_scan(void* p, size_t off, size_t len) {
    Ctx* c = (Ctx*)p;
    k_hasmin<<<nb(len), 256>>>(c->arena + off, len, c->flag);
    CK(cudaGetLastError());
    return 0;
}

int vearl_i16_r_min_result(void* p) {
    Ctx* c = (Ctx*)p;
    int f = 0;
    CK(cudaMemcpy(&f, c->flag, 4, cudaMemcpyDeviceToHost));
    return f;
}

// the device memory this context can use for a run: what is free plus the arena it already holds, in bytes
size_t vearl_i16_r_avail_bytes(void* p) {
    Ctx* c = (Ctx*)p;
    if (cudaSetDevice(c->dev) != cudaSuccess) return 0;
    size_t f = 0, t = 0;
    if (cudaMemGetInfo(&f, &t) != cudaSuccess) { cudaGetLastError(); return 0; }
    return f + c->arena_n * 2;
}

// the arena of the run that just ended becomes "the run before": it stays on the card (a generation step reads its rows instead of computing them again);
// the one that was kept before is freed. The next run allocates its own arena.
void vearl_i16_r_retire(void* p) {
    Ctx* c = (Ctx*)p;
    cudaSetDevice(c->dev);
    // the two arenas change roles: the one that was "the run before" becomes the spare that the next run reuses (no cudaMalloc / cudaFree of gigabytes at every step)
    std::swap(c->parena, c->arena);
    std::swap(c->parena_n, c->arena_n);
}

// gives the memory of the run before back
void vearl_i16_r_drop_prev(void* p) {
    Ctx* c = (Ctx*)p;
    if (!c->parena) return;
    cudaSetDevice(c->dev);
    cudaFree(c->parena);
    c->parena = nullptr; c->parena_n = 0;
}

// n pieces of the run before (element offset src[i] in its arena) into this run's arena at dst[i], on the card, queued before the kernels of the run
int vearl_i16_r_prefix_dd(void* p, int n, const size_t* dst, const size_t* src, const size_t* len) {
    Ctx* c = (Ctx*)p;
    CK(cudaSetDevice(c->dev));
    if (!c->parena || !c->arena) return -1;
    for (int i = 0; i < n; i++) {
        if (!len[i]) continue;
        if (src[i] + len[i] > c->parena_n || dst[i] + len[i] > c->arena_n) return -1;
        CK(cudaMemcpyAsync(c->arena + dst[i], c->parena + src[i], len[i] * 2, cudaMemcpyDeviceToDevice, 0));
    }
    return 0;
}

// a big arena is given back at the end of a run (a miner or another job may need the memory); a small one is kept for the next step
void vearl_i16_r_end(void* p) {
    Ctx* c = (Ctx*)p;
    if (c->arena && c->arena_n * 2 > ((size_t)1 << 30)) {
        cudaSetDevice(c->dev);
        cudaFree(c->arena);
        c->arena = nullptr; c->arena_n = 0;
    }
}

// All the tensors of a run to the host: n tensors that follow each other in the arena (offs[j] + lens[j] = offs[j + 1]) go to dst[j].
// The data crosses in blocks through pinned memory (the copy of block i + 1 runs while the CPU threads spread block i over the tensors).
static int fetch_pipeline(Ctx* c, const int16_t* base, int n, const size_t* offs, const size_t* lens, int16_t** dst) {
    const size_t CH = (size_t)32 << 20; // elements per block (64 MB)
    if (!c->cs) {
        CK(cudaStreamCreateWithFlags(&c->cs, cudaStreamNonBlocking));
        for (int i = 0; i < 2; i++) {
            CK(cudaEventCreateWithFlags(&c->ev[i], cudaEventDisableTiming));
            if (cudaHostAlloc((void**)&c->stage[i], CH * 2, cudaHostAllocDefault) != cudaSuccess) { cudaGetLastError(); return -1; }
        }
    }
    if (n <= 0) return 0;
    const size_t total = offs[n - 1] + lens[n - 1];
    const size_t nch = (total + CH - 1) / CH;
    // the default stream (the kernels) must be finished before the side stream reads the arena
    CK(cudaDeviceSynchronize());
    auto issue = [&](size_t ch) -> int {
        const size_t a = ch * CH, b = std::min(total, a + CH);
        CK(cudaMemcpyAsync(c->stage[ch & 1], base + a, (b - a) * 2, cudaMemcpyDeviceToHost, c->cs));
        CK(cudaEventRecord(c->ev[ch & 1], c->cs));
        return 0;
    };
    const unsigned hw = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    if (issue(0)) return -1;
    for (size_t ch = 0; ch < nch; ch++) {
        if (ch + 1 < nch && issue(ch + 1)) return -1;
        CK(cudaEventSynchronize(c->ev[ch & 1]));
        const size_t a = ch * CH, b = std::min(total, a + CH);
        const int16_t* src = c->stage[ch & 1];
        auto work = [&](size_t lo, size_t hi) { // global element range [lo, hi) -> tensors
            int j = (int)(std::upper_bound(offs, offs + n, lo) - offs) - 1;
            while (lo < hi && j < n) {
                const size_t end = std::min(hi, offs[j] + lens[j]);
                if (end > lo) memcpy(dst[j] + (lo - offs[j]), src + (lo - a), (end - lo) * 2);
                lo = std::max(lo, end);
                j++;
            }
        };
        const unsigned nt = (b - a) < ((size_t)1 << 20) ? 1u : hw;
        std::vector<std::thread> th;
        const size_t per = (b - a + nt - 1) / nt;
        for (unsigned i = 1; i < nt; i++) if (a + i * per < b) th.emplace_back(work, a + i * per, std::min(b, a + (i + 1) * per));
        work(a, std::min(b, a + per));
        for (auto& t : th) t.join();
    }
    return 0;
}


int vearl_i16_r_fetch_all(void* p, int n, const size_t* offs, const size_t* lens, int16_t** dst) {
    Ctx* c = (Ctx*)p;
    CK(cudaSetDevice(c->dev));
    return fetch_pipeline(c, c->arena, n, offs, lens, dst);
}

// n pieces of the arena (src_offs[j], lens[j]) to dst[j]: gathered into one block on the card first, then sent like fetch_all
int vearl_i16_r_fetch_segs(void* p, int n, const size_t* src_offs, const size_t* lens, int16_t** dst) {
    Ctx* c = (Ctx*)p;
    CK(cudaSetDevice(c->dev));
    if (n <= 0) return 0;
    std::vector<size_t> po(n);
    size_t tot = 0;
    for (int j = 0; j < n; j++) { po[j] = tot; tot += lens[j]; }
    if (c->pack.need(tot * 2)) return -1;
    for (int j = 0; j < n; j++) CK(cudaMemcpyAsync((int16_t*)c->pack.p + po[j], c->arena + src_offs[j], lens[j] * 2, cudaMemcpyDeviceToDevice));
    return fetch_pipeline(c, (const int16_t*)c->pack.p, n, po.data(), lens, dst);
}


// Chooses the tile shapes of this matrix for runs of up to `max_rows` rows now (zeros in, the result is thrown away), so that no step of a
// generation pays for it. The choice changes speed only.
int vearl_i16_warm(void* p, int handle, int max_rows) {
    Ctx* c = (Ctx*)p;
    CK(cudaSetDevice(c->dev));
    if (handle < 0 || handle >= (int)c->mats.size()) return -1;
    const Mat& m = c->mats[handle];
    int16_t *src = nullptr, *out = nullptr;
    if (cudaMalloc(&src, (size_t)max_rows * m.cols * 2) != cudaSuccess || cudaMalloc(&out, (size_t)max_rows * m.rows * 2) != cudaSuccess) {
        cudaGetLastError(); cudaFree(src); cudaFree(out);
        return -1;
    }
    cudaMemset(src, 0, (size_t)max_rows * m.cols * 2);
    int rc = 0;
    for (int rows = 8; rows <= max_rows && !rc; rows *= 2) rc = lin_impl(c, handle, src, 0, m.cols, rows, out, m.rows);
    cudaDeviceSynchronize();
    cudaFree(src); cudaFree(out);
    return rc;
}


// arena[src_off .. src_off + len] to dst (one tensor, right after it was computed: the streaming mode)
int vearl_i16_r_fetch_range(void* p, size_t src_off, size_t len, int16_t* dst) {
    Ctx* c = (Ctx*)p;
    CK(cudaSetDevice(c->dev));
    if (len < ((size_t)1 << 20)) return cudaMemcpy(dst, c->arena + src_off, len * 2, cudaMemcpyDeviceToHost) == cudaSuccess ? 0 : -1; // one call, waits for the kernels
    size_t zero = 0;
    return fetch_pipeline(c, c->arena + src_off, 1, &zero, &len, &dst);
}


// -------- the overlapped copy back: begin (n tensors: arena place, count, destination), mark(k) after the kernel of tensor k, end

struct Chunk { int16_t* dst; size_t at, cnt; };

static void spread(const std::vector<Chunk>& ch, size_t total, const int16_t* src) {
    const unsigned hw = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    const unsigned nt = total < ((size_t)1 << 19) ? 1u : hw;
    const size_t per = (total + nt - 1) / nt;
    auto work = [&](size_t lo, size_t hi) {
        for (const Chunk& k : ch) {
            const size_t a = std::max(lo, k.at), b = std::min(hi, k.at + k.cnt);
            if (a < b) memcpy(k.dst + (a - k.at), src + a, (b - a) * 2);
        }
    };
    std::vector<std::thread> th;
    for (unsigned i = 1; i < nt; i++) if (i * per < total) th.emplace_back(work, i * per, std::min(total, (i + 1) * per));
    work(0, std::min(total, per));
    for (auto& t : th) t.join();
}

static int ensure_stage(Ctx* c) {
    const size_t CH = (size_t)32 << 20;
    if (!c->cs) {
        CK(cudaStreamCreateWithFlags(&c->cs, cudaStreamNonBlocking));
        for (int i = 0; i < 2; i++) {
            CK(cudaEventCreateWithFlags(&c->ev[i], cudaEventDisableTiming));
            if (cudaHostAlloc((void**)&c->stage[i], CH * 2, cudaHostAllocDefault) != cudaSuccess) { cudaGetLastError(); return -1; }
        }
    }
    return 0;
}

static void copier_main(Ctx* c) {
    const size_t CH = (size_t)32 << 20;
    Fetch& f = c->fx;
    cudaSetDevice(c->dev);
    const int n = (int)f.src.size();
    int j = 0; size_t jo = 0, prev_total = 0;
    int b = 0, prev_buf = -1;
    std::vector<Chunk> prev;
    auto fail = [&]() { f.rc = -1; };
    while (!f.rc) {
        while (j < n && jo >= f.len[j]) { j++; jo = 0; }
        if (j >= n) break;
        int pub;
        {
            std::unique_lock<std::mutex> lk(f.mu);
            f.cv.wait(lk, [&] { return f.published > j || f.abort; });
            if (f.abort) break;
            pub = f.published;
        }
        std::vector<Chunk> ch;
        size_t tot = 0;
        const int buf = b; b ^= 1;
        int lastj = -1;
        while (j < n && j < pub && tot < CH) {
            if (jo >= f.len[j]) { j++; jo = 0; continue; }
            if (lastj != j) { if (cudaStreamWaitEvent(c->cs, f.ev[j], 0) != cudaSuccess) { fail(); break; } lastj = j; }
            const size_t cnt = std::min(f.len[j] - jo, CH - tot);
            if (cudaMemcpyAsync(c->stage[buf] + tot, c->arena + f.src[j] + jo, cnt * 2, cudaMemcpyDeviceToHost, c->cs) != cudaSuccess) { fail(); break; }
            ch.push_back({f.dst[j] + jo, tot, cnt});
            tot += cnt; jo += cnt;
        }
        if (f.rc) break;
        if (cudaEventRecord(c->ev[buf], c->cs) != cudaSuccess) { fail(); break; }
        if (prev_buf >= 0) {
            if (cudaEventSynchronize(c->ev[prev_buf]) != cudaSuccess) { fail(); break; }
            spread(prev, prev_total, c->stage[prev_buf]);
        }
        prev = std::move(ch); prev_total = tot; prev_buf = buf;
    }
    if (!f.rc && prev_buf >= 0 && !f.abort) {
        if (cudaEventSynchronize(c->ev[prev_buf]) != cudaSuccess) fail();
        else spread(prev, prev_total, c->stage[prev_buf]);
    }
    if (f.abort) f.rc = -1;
}

int vearl_i16_r_fetch_begin(void* p, int n, const size_t* src_offs, const size_t* lens, int16_t** dst) {
    Ctx* c = (Ctx*)p;
    CK(cudaSetDevice(c->dev));
    if (ensure_stage(c)) return -1;
    Fetch& f = c->fx;
    if (f.running) return -1;
    while ((int)f.ev.size() < n) {
        cudaEvent_t e;
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) { cudaGetLastError(); return -1; }
        f.ev.push_back(e);
    }
    f.src.assign(src_offs, src_offs + n);
    f.len.assign(lens, lens + n);
    f.dst.assign(dst, dst + n);
    f.published = 0; f.abort = false; f.rc = 0; f.running = true;
    f.th = std::thread(copier_main, c);
    return 0;
}

// the kernel of tensor k is queued: the copier may take it once the card has computed it
int vearl_i16_r_fetch_mark(void* p, int k) {
    Ctx* c = (Ctx*)p;
    Fetch& f = c->fx;
    CK(cudaEventRecord(f.ev[k], 0));
    { std::lock_guard<std::mutex> g(f.mu); f.published = k + 1; }
    f.cv.notify_all();
    return 0;
}

// waits for the copy to finish (abort != 0: gives up); 0 when every value reached its place
int vearl_i16_r_fetch_end(void* p, int abort) {
    Ctx* c = (Ctx*)p;
    Fetch& f = c->fx;
    if (!f.running) return -1;
    if (abort) { std::lock_guard<std::mutex> g(f.mu); f.abort = true; }
    f.cv.notify_all();
    f.th.join();
    f.running = false;
    return f.rc;
}


// the Merkle root of each of n tensors of the arena, computed here: leaves (BLAKE3, k_leaves), then the levels of the perfect binary tree padded with zero hashes
// (as MerkleTree::new); roots_out: 32 bytes per tensor. An empty tensor has the zero hash as its root, as on the CPU.
static int ilog2(size_t v) { int l = 0; while (((size_t)1 << l) < v) l++; return l; }
static size_t level_off(size_t pad, int l) { return l == 0 ? 0 : 2 * pad - (pad >> (l - 1)); } // first node of level l in the region of a tensor of `pad` leaves

int vearl_i16_r_roots(void* p, int n, const size_t* offs, const size_t* lens, uint8_t* roots_out) {
    Ctx* c = (Ctx*)p;
    CK(cudaSetDevice(c->dev));
    if (n <= 0) return 0;
    static const bool dbg = getenv("VEARL_INC_DEBUG") != nullptr;
    auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    const double t0 = now();
    std::vector<LeafJob> jobs((size_t)n);
    std::vector<size_t> pad((size_t)n), base((size_t)n);
    size_t leaves = 0, nodes = 0;
    int max_l = 0;
    for (int j = 0; j < n; j++) {
        const size_t k = (lens[j] + 1023) / 1024;
        pad[j] = (size_t)1 << ilog2(std::max<size_t>(k, 1));
        base[j] = nodes;
        const int lj = ilog2(pad[j]);
        max_l = std::max(max_l, lj);
        jobs[j] = {offs[j], lens[j], leaves, base[j], base[j] + level_off(pad[j], lj)};
        nodes += 2 * pad[j] - 1;
        leaves += k;
    }
    std::vector<LevelJob> lv;
    std::vector<size_t> lv_start((size_t)max_l + 2, 0), lv_total((size_t)max_l + 2, 0);
    std::vector<int> lv_n((size_t)max_l + 2, 0);
    for (int l = 1; l <= max_l; l++) {
        lv_start[l] = lv.size();
        size_t first = 0;
        for (int j = 0; j < n; j++) {
            if (l > ilog2(pad[j])) continue;
            const size_t pairs = pad[j] >> l;
            lv.push_back({base[j] + level_off(pad[j], l - 1), base[j] + level_off(pad[j], l), first, pairs});
            first += pairs;
        }
        lv_total[l] = first;
        lv_n[l] = (int)(lv.size() - lv_start[l]);
    }
    if (c->nodes.need(nodes * 32) || c->ljobs.need((size_t)n * sizeof(LeafJob)) || c->lvjobs.need(std::max<size_t>(lv.size(), 1) * sizeof(LevelJob)) || c->roots.need((size_t)n * 32)) return -1;
    CK(cudaMemset(c->nodes.p, 0, nodes * 32)); // the padding leaves are zero hashes
    CK(cudaMemcpy(c->ljobs.p, jobs.data(), (size_t)n * sizeof(LeafJob), cudaMemcpyHostToDevice));
    if (!lv.empty()) CK(cudaMemcpy(c->lvjobs.p, lv.data(), lv.size() * sizeof(LevelJob), cudaMemcpyHostToDevice));
    B3Key lk, nk;
    b3_context_key("vearl/merkle/leaf/v1", lk.w);
    b3_context_key("vearl/merkle/node/v1", nk.w);
    cudaEvent_t e0, e1, e2;
    if (dbg) { cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2); cudaEventRecord(e0); }
    if (leaves > 0) {
        k_leaves<<<nb(leaves, 128), 128>>>(c->arena, (const LeafJob*)c->ljobs.p, n, leaves, lk, (uint32_t*)c->nodes.p);
        CK(cudaGetLastError());
    }
    if (dbg) cudaEventRecord(e1);
    for (int l = 1; l <= max_l; l++) {
        k_nodes<<<nb(lv_total[l], 128), 128>>>((const LevelJob*)c->lvjobs.p + lv_start[l], lv_n[l], lv_total[l], nk, (uint32_t*)c->nodes.p);
        CK(cudaGetLastError());
    }
    if (dbg) cudaEventRecord(e2);
    k_gather_roots<<<nb((size_t)n, 128), 128>>>((const LeafJob*)c->ljobs.p, n, (const uint32_t*)c->nodes.p, (uint32_t*)c->roots.p);
    CK(cudaGetLastError());
    CK(cudaMemcpy(roots_out, c->roots.p, (size_t)n * 32, cudaMemcpyDeviceToHost)); // waits for the kernels (default stream)
    // a tensor without any value: the zero hash
    for (int j = 0; j < n; j++) if (lens[j] == 0) memset(roots_out + (size_t)j * 32, 0, 32);
    if (dbg) {
        float a = 0, b = 0;
        cudaEventElapsedTime(&a, e0, e1); cudaEventElapsedTime(&b, e1, e2);
        fprintf(stderr, "[roots] %zu leaves, %zu nodes: %.1f ms (leaves kernel %.1f ms, levels %.1f ms)\n", leaves, nodes, (now() - t0) * 1e3, a, b);
        cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    }
    return 0;
}

// TEST ONLY: values into the arena (the arena of `total` values must exist: vearl_i16_r_begin)
int vearl_i16_r_poke(void* p, size_t off, const int16_t* vals, size_t n) {
    Ctx* c = (Ctx*)p;
    CK(cudaSetDevice(c->dev));
    if (!c->arena || off + n > c->arena_n) return -1;
    CK(cudaMemcpy(c->arena + off, vals, n * 2, cudaMemcpyHostToDevice));
    return 0;
}

} // extern "C"

// ================================================================ programs of version 2 (docs/28): sequences computed block by block, keys and values kept here
//
// A `Seq` is one sequence: for every attention, its keys K [heads][cap][hd] (a head reads its own keys without jumping over the others) and its
// values transposed V [dk][cap] (a value of the context is then a product along a row); for
// every operation, what its Merkle tree needs to go on: the values of the unfinished chunk and the finished subtrees (one hash per level). A block may hold the rows of
// several sequences, one after the other: every operation but the attention works row by row and does not see the difference.

#define SLV 22 // levels of a tree: 2^30 values are 2^20 chunks

struct Seq {
    int nops, nattn, cap;
    void* mem = nullptr;
    std::vector<int16_t*> K, V;
    std::vector<int> dk, hd; // values of a key (all heads), of a head (known from the first block on)
    int16_t* res; // [nops][1024]
    uint32_t* F;  // [nops][SLV][8]
    std::vector<size_t> have; // values committed so far, per operation
};

struct AttnJob {
    int16_t *K, *V;
    size_t S, B;        // place of this sequence in the weights of a group, and in its scores when they are stored by tiles
    int row0, b, from, Tk, Ts, cap, dk;
    int fs, fc, fm;     // first block of the scores, of the context, first row of the softmax
};

template <class J, class I> __device__ __forceinline__ int find_job(const J* jobs, int n, I x, int J::*first) {
    int lo = 0, hi = n - 1;
    while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if ((I)(jobs[mid].*first) <= x) lo = mid; else hi = mid - 1; }
    return lo;
}

// the rows of keys and values of this block into the caches
__global__ void s_put(const AttnJob* jobs, int n, const int16_t* k, const int16_t* v, size_t total, int dk, int hd) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int r = (int)(i / dk), c = (int)(i % dk);
    const AttnJob& j = jobs[find_job(jobs, n, r, &AttnJob::row0)];
    const int t = j.from + r - j.row0;
    j.K[((size_t)(c / hd) * j.cap + t) * hd + c % hd] = k[i];
    j.V[(size_t)c * j.cap + t] = v[i];
}

__device__ __forceinline__ void bytes4(const int16_t* p, uint32_t& hi, uint32_t& lo, long long& sum) {
    const uint2 w = *(const uint2*)p; // four values
    hi = __byte_perm(w.x, w.y, 0x7531);
    lo = __byte_perm(w.x, w.y, 0x6420) ^ 0x80808080u;
    sum += (int)(int16_t)w.x + ((int)w.x >> 16) + (int)(int16_t)w.y + ((int)w.y >> 16);
}

// The arithmetic of bdot_tc for one group of key heads (blockIdx.z) and all the query heads that read it: M = ratio * b rows (a row = a token and one of the `ratio` query
// heads), so the keys and the values are read once for the group.   CTX = false: scores = q . k;   CTX = true: context = weights . v
// The two products that weigh 256 (high x low, low x high) go to the same 32-bit sums: at most
// 2 * 128 * 127 * 65,536 terms (int16::MAX_LEN) < 2^31, since -32768 is not a value (128 * 128 would need it). Registers are what these kernels lack.
// A warp computes 16 rows x 32 columns. The four warps of a block share their columns (COLS = false) or, when there are few rows, their rows (COLS = true).
__host__ __device__ __forceinline__ constexpr int dot_rows(bool cols) { return cols ? 16 : 64; }
__host__ __device__ __forceinline__ constexpr int dot_cols(bool cols) { return cols ? 128 : 32; }

template <bool CTX, bool COLS>
__global__ void __launch_bounds__(128) s_dot(const AttnJob* jobs, int njobs, const int16_t* Q, int16_t* S, size_t sg, int16_t* out, int g0, int ratio, int hd, int dq, int m, int s) {
    const int grp = g0 + blockIdx.z;
    const AttnJob j = jobs[find_job(jobs, njobs, (int)blockIdx.x, CTX ? &AttnJob::fc : &AttnJob::fs)];
    const int M = ratio * j.b, N = CTX ? hd : j.Tk, K = CTX ? j.Tk : hd;
    const int loc = blockIdx.x - (CTX ? j.fc : j.fs), nc = (N + dot_cols(COLS) - 1) / dot_cols(COLS);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int r0 = loc / nc * dot_rows(COLS) + (COLS ? 0 : warp * 16), c0 = loc % nc * dot_cols(COLS) + (COLS ? warp * 32 : 0);
    if (r0 >= M || c0 >= N) return;
    int16_t* Sg = S + (size_t)blockIdx.z * sg + j.S;
    auto qrow = [&](int row) { return (size_t)(j.row0 + row / ratio) * dq + (size_t)(grp * ratio + row % ratio) * hd; };
    const int16_t* pa[2];
    #pragma unroll
    for (int r = 0; r < 2; r++) {
        const int row = r0 + g + 8 * r;
        pa[r] = row >= M ? nullptr : CTX ? Sg + (size_t)row * j.Ts : Q + qrow(row);
    }
    const int16_t* pb[4];
    #pragma unroll
    for (int n = 0; n < 4; n++) {
        const int col = c0 + n * 8 + g;
        pb[n] = col >= N ? nullptr : CTX ? j.V + (size_t)(grp * hd + col) * j.cap : j.K + ((size_t)grp * j.cap + col) * hd;
    }
    int acc[3][4][4];
    long long sa[2], sb[4] = {0, 0, 0, 0};
    sa[0] = sa[1] = 0;
    #pragma unroll
    for (int p = 0; p < 3; p++)
        #pragma unroll
        for (int n = 0; n < 4; n++)
            #pragma unroll
            for (int e = 0; e < 4; e++) acc[p][n][e] = 0;
    int blocks = 0; // of 32 terms that were added
    for (int k0 = 0; k0 < K; k0 += 32) {
        uint32_t ah[4], al[4], any = 0;
        #pragma unroll
        for (int q = 0; q < 4; q++) {
            const int kb = k0 + 4 * t + 16 * (q >> 1);
            ah[q] = 0; al[q] = 0x80808080u;
            if (kb < K && pa[q & 1]) bytes4(pa[q & 1] + kb, ah[q], al[q], sa[q & 1]);
            any |= ah[q] | (al[q] ^ 0x80808080u);
        }
        // most weights of a long context are 0: 32 keys that weigh nothing for the rows of the warp add nothing to any sum, their values are not even read
        if (CTX && __all_sync(0xffffffff, any == 0)) continue;
        blocks++;
        #pragma unroll
        for (int n = 0; n < 4; n++) {
            uint32_t bh[2] = {0, 0}, bl[2] = {0x80808080u, 0x80808080u};
            #pragma unroll
            for (int q = 0; q < 2; q++) {
                const int kb = k0 + 4 * t + 16 * q;
                if (kb < K && pb[n]) bytes4(pb[n] + kb, bh[q], bl[q], sb[n]);
            }
            mma_s8(acc[0][n], ah, bh[0], bh[1]);
            mma_s8(acc[1][n], ah, bl[0], bl[1]);
            mma_s8(acc[1][n], al, bh[0], bh[1]);
            mma_s8(acc[2][n], al, bl[0], bl[1]);
        }
    }
    #pragma unroll
    for (int r = 0; r < 2; r++) { sa[r] += __shfl_xor_sync(0xffffffff, sa[r], 1); sa[r] += __shfl_xor_sync(0xffffffff, sa[r], 2); }
    #pragma unroll
    for (int n = 0; n < 4; n++) { sb[n] += __shfl_xor_sync(0xffffffff, sb[n], 1); sb[n] += __shfl_xor_sync(0xffffffff, sb[n], 2); }
    const long long kc = (long long)(blocks * 32) * 16384;
    #pragma unroll
    for (int n = 0; n < 4; n++) {
        const long long sbc[2] = {__shfl_sync(0xffffffff, sb[n], 2 * t * 4), __shfl_sync(0xffffffff, sb[n], (2 * t + 1) * 4)};
        const int col = c0 + n * 8 + 2 * t;
        #pragma unroll
        for (int rh = 0; rh < 2; rh++) {
            const int row = r0 + g + 8 * rh;
            if (row >= M) continue;
            int16_t v[2];
            #pragma unroll
            for (int e = 0; e < 2; e++) {
                const int i = rh * 2 + e;
                const long long z = (long long)acc[0][n][i] * 65536 + (long long)acc[1][n][i] * 256 + acc[2][n][i] + (sa[rh] + sbc[e]) * 128 - kc;
                v[e] = round_sat(z, m, s);
            }
            if (CTX) {
                if (col < N) out[qrow(row) + col] = v[0];
                if (col + 1 < N) out[qrow(row) + col + 1] = v[1];
            } else *(short2*)(Sg + (size_t)row * j.Ts + col) = make_short2(v[0], v[1]); // rows are padded to 32: past the last key the softmax writes 0
        }
    }
}

// The same products for many rows: tiles of 64 rows x 128 columns, copied ahead of the computation into shared memory (as lin_tc), 32 terms at a time, so that each value
// of the operands crosses the memory of the card and the caches a few times only. Head sizes that are multiples of 32.
// The values stay whole (int16) in shared memory: ldmatrix gives a thread the terms 2t, 2t + 1 of each run of 8, of both operands alike, and the order of the terms of a
// sum does not matter; they are split into bytes in the registers.
#define AT_M 64
#define AT_N 128
#define AT_ST 3
template <bool CTX>
__global__ void __launch_bounds__(512) s_dot_tiled(const AttnJob* jobs, int njobs, const int16_t* Q, int16_t* S, size_t sg, int16_t* out, int g0, int ratio, int hd, int dq, int m, int s) {
    __shared__ __align__(128) uint8_t smem[AT_ST * (AT_M + AT_N) * 64];
    const int grp = g0 + blockIdx.z;
    const AttnJob j = jobs[find_job(jobs, njobs, (int)blockIdx.x, CTX ? &AttnJob::fc : &AttnJob::fs)];
    const int M = ratio * j.b, N = CTX ? hd : j.Tk, KT = ((CTX ? j.Tk : hd) + 31) / 32;
    const int loc = blockIdx.x - (CTX ? j.fc : j.fs), nc = (N + AT_N - 1) / AT_N, nr = (M + AT_M - 1) / AT_M;
    // the blocks that run together share the long operand: the scores go down the rows first (the same keys), the context along the columns first (the same weights)
    const int tr = CTX ? loc / nc : loc % nr, tc = CTX ? loc % nc : loc / nr, br = tr * AT_M, bc = tc * AT_N;
    const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, t = lane & 3, wr = (tid >> 7) * 16, wc = ((tid >> 5) & 3) * 32;
    int16_t* Sg = S + (size_t)blockIdx.z * sg + j.S;
    auto qrow = [&](int row) { return (size_t)(j.row0 + row / ratio) * dq + (size_t)(grp * ratio + row % ratio) * hd; };
    // the lines this thread copies at every step; past the end of an operand the last line again (its results are thrown away)
    const int la = tid >> 2, lb0 = tid >> 2, ch = tid & 3;
    const int16_t *ga = nullptr, *gb;
    if (la < AT_M) { const int row = min(br + la, M - 1); ga = (CTX ? Sg + (size_t)row * j.Ts : Q + qrow(row)) + ch * 8; }
    { const int col = min(bc + lb0, N - 1); gb = (CTX ? j.V + (size_t)(grp * hd + col) * j.cap : j.K + ((size_t)grp * j.cap + col) * hd) + ch * 8; }
    const int off = (tid >> 2) * 64 + ((ch ^ ((tid >> 3) & 3)) << 4);
    auto issue = [&](int stage, int kt) {
        if (kt < KT) {
            uint8_t* st = smem + stage * (AT_M + AT_N) * 64;
            if (ga) cp16(smem_u32(st + off), ga + kt * 32);
            cp16(smem_u32(st + AT_M * 64 + off), gb + kt * 32);
        }
        cp_commit();
    };
    int acc[3][4][4], sa[2] = {0, 0}, sb[4] = {0, 0, 0, 0}, blocks = 0;
    #pragma unroll
    for (int p = 0; p < 3; p++)
        #pragma unroll
        for (int n = 0; n < 4; n++)
            #pragma unroll
            for (int e = 0; e < 4; e++) acc[p][n][e] = 0;
    auto two = [](uint32_t x) { return (int)(int16_t)x + ((int)x >> 16); };
    #pragma unroll
    for (int i = 0; i < AT_ST - 1; i++) issue(i, i);
    for (int kt = 0; kt < KT; kt++) {
        cp_wait<AT_ST - 2>();
        __syncthreads();
        issue((kt + AT_ST - 1) % AT_ST, kt + AT_ST - 1);
        const uint8_t* A = smem + (kt % AT_ST) * (AT_M + AT_N) * 64;
        const uint8_t* B = A + AT_M * 64;
        uint32_t ah[4], al[4], any = 0;
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const int row = wr + (lane & 15), cc = 2 * h + (lane >> 4);
            uint32_t w[4];
            ldsm4(w, smem_u32(A + row * 64 + ((cc ^ ((row >> 1) & 3)) << 4)));
            #pragma unroll
            for (int q = 0; q < 2; q++) {
                ah[2 * h + q] = __byte_perm(w[q], w[2 + q], 0x7531);
                al[2 * h + q] = __byte_perm(w[q], w[2 + q], 0x6420) ^ 0x80808080u;
                sa[q] += two(w[q]) + two(w[2 + q]);
                any |= w[q] | w[2 + q];
            }
        }
        if (CTX && __all_sync(0xffffffff, any == 0)) continue; // see s_dot
        blocks++;
        #pragma unroll
        for (int n2 = 0; n2 < 2; n2++) {
            uint32_t bh[2][2], bl[2][2];
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                const int col = wc + n2 * 16 + (lane & 7) + ((lane >> 4) & 1) * 8, cc = 2 * h + ((lane >> 3) & 1);
                uint32_t w[4];
                ldsm4(w, smem_u32(B + col * 64 + ((cc ^ ((col >> 1) & 3)) << 4)));
                #pragma unroll
                for (int q = 0; q < 2; q++) {
                    bh[q][h] = __byte_perm(w[2 * q], w[2 * q + 1], 0x7531);
                    bl[q][h] = __byte_perm(w[2 * q], w[2 * q + 1], 0x6420) ^ 0x80808080u;
                    sb[2 * n2 + q] += two(w[2 * q]) + two(w[2 * q + 1]);
                }
            }
            #pragma unroll
            for (int q = 0; q < 2; q++) {
                const int n = 2 * n2 + q;
                mma_s8(acc[0][n], ah, bh[q][0], bh[q][1]);
                mma_s8(acc[1][n], ah, bl[q][0], bl[q][1]);
                mma_s8(acc[1][n], al, bh[q][0], bh[q][1]);
                mma_s8(acc[2][n], al, bl[q][0], bl[q][1]);
            }
        }
    }
    cp_wait<0>();
    __syncthreads(); // the tiles are no longer needed: the results take their place, written by whole lines, the scores tile after tile (16 KB in one piece)
    int16_t* tile = (int16_t*)smem;
    #pragma unroll
    for (int i = 0; i < 2; i++) { sa[i] += __shfl_xor_sync(0xffffffff, sa[i], 1); sa[i] += __shfl_xor_sync(0xffffffff, sa[i], 2); }
    #pragma unroll
    for (int n = 0; n < 4; n++) { sb[n] += __shfl_xor_sync(0xffffffff, sb[n], 1); sb[n] += __shfl_xor_sync(0xffffffff, sb[n], 2); }
    const long long kc = (long long)(blocks * 32) * 16384;
    #pragma unroll
    for (int n = 0; n < 4; n++) {
        const int sbc[2] = {__shfl_sync(0xffffffff, sb[n], 2 * t * 4), __shfl_sync(0xffffffff, sb[n], (2 * t + 1) * 4)};
        const int col = wc + n * 8 + 2 * t;
        #pragma unroll
        for (int rh = 0; rh < 2; rh++) {
            const int row = wr + g + 8 * rh;
            int16_t v[2];
            #pragma unroll
            for (int e = 0; e < 2; e++) {
                const int i = rh * 2 + e;
                const long long z = (long long)acc[0][n][i] * 65536 + (long long)acc[1][n][i] * 256 + acc[2][n][i] + ((long long)sa[rh] + sbc[e]) * 128 - kc;
                v[e] = round_sat(z, m, s);
            }
            *(short2*)(tile + row * AT_N + col) = make_short2(v[0], v[1]);
        }
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < AT_M / 16; k++) {
        const int row = (tid >> 5) + 16 * k, col = lane * 4;
        if (br + row >= M) break;
        const short4 v = *(const short4*)(tile + row * AT_N + col);
        if (!CTX) *(short4*)(S + (size_t)blockIdx.z * sg + j.B + ((size_t)tr * nc + tc) * (AT_M * AT_N) + row * AT_N + col) = v;
        else if (bc + col < N) *(short4*)(out + qrow(br + row) + bc + col) = v;
    }
}

// The context for at most 16 rows a sequence (a step of a generation: one token): one warp would walk the whole context alone, so the warps of a block share the keys and
// add their exact partial sums. A block computes 16 rows x 32 columns.
#define ONE_WARPS 16
__global__ void __launch_bounds__(ONE_WARPS * 32) s_ctx_one(const AttnJob* jobs, int njobs, int16_t* S, size_t sg, int16_t* out, int g0, int ratio, int hd, int dq, int m, int s) {
    __shared__ long long part[16 * 32];
    const int grp = g0 + blockIdx.z;
    const AttnJob j = jobs[blockIdx.y];
    const int M = ratio * j.b, N = hd, K = j.Tk, c0 = blockIdx.x * 32;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int16_t* Sg = S + (size_t)blockIdx.z * sg + j.S;
    part[threadIdx.x] = 0;
    __syncthreads();
    const int16_t* pa[2];
    #pragma unroll
    for (int r = 0; r < 2; r++) pa[r] = g + 8 * r >= M ? nullptr : Sg + (size_t)(g + 8 * r) * j.Ts;
    const int16_t* pb[4];
    #pragma unroll
    for (int n = 0; n < 4; n++) pb[n] = c0 + n * 8 + g >= N ? nullptr : j.V + (size_t)(grp * hd + c0 + n * 8 + g) * j.cap;
    int acc[3][4][4];
    #pragma unroll
    for (int p = 0; p < 3; p++)
        #pragma unroll
        for (int n = 0; n < 4; n++)
            #pragma unroll
            for (int e = 0; e < 4; e++) acc[p][n][e] = 0;
    long long sa[2] = {0, 0}, sb[4] = {0, 0, 0, 0};
    int blocks = 0;
    for (int k0 = warp * 32; k0 < K; k0 += ONE_WARPS * 32) {
        uint32_t ah[4], al[4], any = 0;
        #pragma unroll
        for (int q = 0; q < 4; q++) {
            const int kb = k0 + 4 * t + 16 * (q >> 1);
            ah[q] = 0; al[q] = 0x80808080u;
            if (kb < K && pa[q & 1]) bytes4(pa[q & 1] + kb, ah[q], al[q], sa[q & 1]);
            any |= ah[q] | (al[q] ^ 0x80808080u);
        }
        if (__all_sync(0xffffffff, any == 0)) continue;
        blocks++;
        #pragma unroll
        for (int n = 0; n < 4; n++) {
            uint32_t bh[2] = {0, 0}, bl[2] = {0x80808080u, 0x80808080u};
            #pragma unroll
            for (int q = 0; q < 2; q++) {
                const int kb = k0 + 4 * t + 16 * q;
                if (kb < K && pb[n]) bytes4(pb[n] + kb, bh[q], bl[q], sb[n]);
            }
            mma_s8(acc[0][n], ah, bh[0], bh[1]);
            mma_s8(acc[1][n], ah, bl[0], bl[1]);
            mma_s8(acc[1][n], al, bh[0], bh[1]);
            mma_s8(acc[2][n], al, bl[0], bl[1]);
        }
    }
    if (blocks) { // the same for the whole warp
        #pragma unroll
        for (int r = 0; r < 2; r++) { sa[r] += __shfl_xor_sync(0xffffffff, sa[r], 1); sa[r] += __shfl_xor_sync(0xffffffff, sa[r], 2); }
        #pragma unroll
        for (int n = 0; n < 4; n++) { sb[n] += __shfl_xor_sync(0xffffffff, sb[n], 1); sb[n] += __shfl_xor_sync(0xffffffff, sb[n], 2); }
        const long long kc = (long long)(blocks * 32) * 16384;
        #pragma unroll
        for (int n = 0; n < 4; n++)
            #pragma unroll
            for (int e = 0; e < 2; e++) {
                const long long sbc = __shfl_sync(0xffffffff, sb[n], (2 * t + e) * 4);
                #pragma unroll
                for (int rh = 0; rh < 2; rh++) {
                    const int i = rh * 2 + e;
                    const long long z = (long long)acc[0][n][i] * 65536 + (long long)acc[1][n][i] * 256 + acc[2][n][i] + (sa[rh] + sbc) * 128 - kc;
                    atomicAdd((unsigned long long*)&part[(g + 8 * rh) * 32 + n * 8 + 2 * t + e], (unsigned long long)z);
                }
            }
    }
    __syncthreads();
    const int row = threadIdx.x >> 5, col = c0 + lane;
    if (row < M && col < N) out[(size_t)(j.row0 + row / ratio) * dq + (size_t)(grp * ratio + row % ratio) * hd + col] = round_sat(part[threadIdx.x], m, s);
}

// The largest difference to the best score whose weight is not cut to zero: ((d * m + half) >> s) < EXP_CUT.
static int softmax_reach(int m, int s) {
    if (m == 0 || s > 31) return 65535; // d * m < 2^31: the index is 0 for every d
    const long long most = ((long long)EXP_CUT << s) - (1LL << (s - 1)) - 1;
    return (int)std::min<long long>(65535, most / m);
}

// softmax_kernel for a row that sees the keys 0..=its own position (causal) or all of them; the end of the row (padding included) becomes 0.
// The weight never grows with the distance d to the best score, so two limits replace most of the arithmetic without changing a value: beyond `reach` the weight is 0;
// beyond `far` (found once per row) the rounded probability is 0. The division is a multiplication by the inverse of the sum, corrected to the exact quotient.
// Rows start on 64 bytes and are padded to 32 values: a thread takes four values at a time.
//   TILED: the scores come from B, stored by tiles of AT_M rows x AT_N keys (s_dot_tiled); otherwise from the row of S itself, which the weights replace.
//   KEEP: the row stays in shared memory (up to SM_KEEP values), so the memory of the card is read once instead of three times.
// `m` is at most 32767 and `s` at most 31, so the index fits in 32 bits.
#define SM_KEEP 20480
template <bool TILED, bool KEEP, int NT>
__global__ void __launch_bounds__(NT) s_softmax(const AttnJob* jobs, int njobs, int16_t* S, size_t sg, const int16_t* B, size_t bg, int ratio, uint32_t m, uint32_t s, int causal, int reach) {
    extern __shared__ __align__(8) int16_t kept[];
    __shared__ uint32_t tab[256];
    __shared__ int top_p[NT / 32];
    __shared__ long long sum_p[NT / 32];
    __shared__ int top_s, far_s;
    __shared__ unsigned long long sum_s, inv_s;
    const AttnJob j = jobs[find_job(jobs, njobs, (int)blockIdx.x, &AttnJob::fm)];
    const int row = blockIdx.x - j.fm;
    int16_t* o = S + (size_t)blockIdx.z * sg + j.S + (size_t)row * j.Ts;
    const int16_t* in = TILED ? B + (size_t)blockIdx.z * bg + j.B + (size_t)(row / AT_M) * ((j.Tk + AT_N - 1) / AT_N) * (AT_M * AT_N) + (row % AT_M) * AT_N : o;
    const int seen = causal ? j.from + row / ratio + 1 : j.Tk;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, i0 = threadIdx.x * 4;
    auto card = [&](int i) { return *(const short4*)(TILED ? in + (size_t)(i / AT_N) * (AT_M * AT_N) + i % AT_N : in + i); };
    #pragma unroll
    for (int i = threadIdx.x; i < 256; i += NT) tab[i] = (uint32_t)EXP2_Q30[i];
    const uint32_t half = 1u << (s - 1);
    auto weight = [&](int d) { // d <= reach
        const uint32_t idx = ((uint32_t)d * m + half) >> s;
        return tab[idx & 255] >> (idx >> 8);
    };
    int top = -32768;
    for (int i = i0; i < seen; i += NT * 4) {
        const short4 v = card(i);
        const int left = seen - i;
        if (KEEP) *(short4*)(kept + i) = v;
        const int a = max((int)v.x, left > 1 ? (int)v.y : -32768), b = max(left > 2 ? (int)v.z : -32768, left > 3 ? (int)v.w : -32768);
        top = max(top, max(a, b));
    }
    for (int d = 16; d > 0; d >>= 1) top = max(top, __shfl_xor_sync(0xffffffff, top, d));
    if (lane == 0) top_p[wp] = top;
    __syncthreads();
    if (threadIdx.x == 0) {
        int t = top_p[0];
        for (int w = 1; w < NT / 32; w++) t = max(t, top_p[w]);
        top_s = t;
    }
    __syncthreads();
    top = top_s;
    long long sum = 0;
    for (int i = i0; i < seen; i += NT * 4) {
        const short4 v = KEEP ? *(const short4*)(kept + i) : card(i);
        const int left = seen - i, d[4] = {top - v.x, top - v.y, top - v.z, top - v.w};
        if (min(min(d[0], d[1]), min(d[2], d[3])) > reach) continue;
        #pragma unroll
        for (int h = 0; h < 4; h += 2) { // two weights are at most 2^31
            const uint32_t a = h < left && d[h] <= reach ? weight(d[h]) : 0, b = h + 1 < left && d[h + 1] <= reach ? weight(d[h + 1]) : 0;
            sum += a + b;
        }
    }
    for (int d = 16; d > 0; d >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, d);
    if (lane == 0) sum_p[wp] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long t = 0;
        for (int w = 0; w < NT / 32; w++) t += sum_p[w];
        sum_s = t;
        inv_s = ~0ULL / (2 * t); // t >= 2^30, the weight of the best score
        int lo = -1, hi = reach; // the last distance whose probability is at least half a unit
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (2 * ((unsigned long long)weight(mid) * 32767) >= t) lo = mid; else hi = mid - 1;
        }
        far_s = lo;
    }
    __syncthreads();
    const unsigned long long sm = sum_s, inv = inv_s;
    const int far = far_s;
    for (int i = i0; i < j.Ts; i += NT * 4) {
        int16_t p[4] = {0, 0, 0, 0};
        const int left = seen - i;
        if (left > 0) {
            const short4 v = KEEP ? *(const short4*)(kept + i) : card(i);
            const int d[4] = {top - v.x, top - v.y, top - v.z, top - v.w};
            if (min(min(d[0], d[1]), min(d[2], d[3])) <= far) {
                #pragma unroll
                for (int e = 0; e < 4; e++)
                    if (e < left && d[e] <= far) {
                        // floor(n / 2sm), n < 2^48: n * floor((2^64 - 1) / 2sm) / 2^64 is the quotient or one less
                        const unsigned long long n = (unsigned long long)weight(d[e]) * 65534 + sm;
                        unsigned long long q = __umul64hi(n, inv);
                        if (n - q * (2 * sm) >= 2 * sm) q++;
                        p[e] = (int16_t)q;
                    }
            }
        }
        *(short4*)(o + i) = make_short4(p[0], p[1], p[2], p[3]);
    }
}

__global__ void k_rope_pos(const int16_t* x, int16_t* out, const int* pos, int cols, int hd, const int16_t* cs, const int16_t* sn, size_t pairs) {
    const size_t f = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (f >= pairs) return;
    const int half = hd / 2;
    const size_t base = f / half * hd;
    const int i = (int)(f % half);
    const size_t t = (size_t)pos[base / cols];
    const long long a = x[base + i], b = x[base + half + i], c = cs[t * half + i], d = sn[t * half + i];
    out[base + i] = sat16(rhu(a * c - b * d, 14));
    out[base + half + i] = sat16(rhu(b * c + a * d, 14));
}

struct MoveJob { const int16_t* src; int16_t* dst; int n; };
__global__ void s_moves(const MoveJob* jobs) {
    const MoveJob j = jobs[blockIdx.x];
    for (int i = threadIdx.x; i < j.n; i += blockDim.x) j.dst[i] = j.src[i];
}

// nodes of one level: the first child of a job may be the subtree that was waiting at this level (pend >= 0: its place in hashes)
struct SNodeJob { size_t in, out; const uint32_t* pend; size_t first, pairs; };
__global__ void __launch_bounds__(128) s_nodes(const SNodeJob* jobs, int njobs, size_t total, B3Key key, uint32_t* nodes) {
    const size_t g = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (g >= total) return;
    int lo = 0, hi = njobs - 1;
    while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (jobs[mid].first <= g) lo = mid; else hi = mid - 1; }
    const SNodeJob jb = jobs[lo];
    const size_t i = g - jb.first, sh = jb.pend ? 1 : 0;
    const uint32_t* l = (jb.pend && i == 0) ? jb.pend : nodes + (jb.in + 2 * i - sh) * 8;
    const uint32_t* r = nodes + (jb.in + 2 * i + 1 - sh) * 8;
    uint32_t blk[16], res[8];
    #pragma unroll
    for (int t = 0; t < 8; t++) { blk[t] = l[t]; blk[8 + t] = r[t]; }
    b3_compress(key.w, blk, 0u, 0u, 64u, B3_DKM | B3_CHUNK_START | B3_CHUNK_END | B3_ROOT, res);
    #pragma unroll
    for (int t = 0; t < 8; t++) nodes[(jb.out + i) * 8 + t] = res[t];
}
struct StoreJob { size_t node; uint32_t* dst; };
__global__ void s_store(const StoreJob* jobs, int n, const uint32_t* nodes) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    #pragma unroll
    for (int t = 0; t < 8; t++) jobs[i].dst[t] = nodes[jobs[i].node * 8 + t];
}

// how the products of an attention are computed (never changes a value): tiled = s_dot_tiled, for many rows; cols: the warps of a block of the scores share their rows (few rows, many keys)
struct DotPlan { bool tiled, cols; };
static DotPlan dot_plan(int ratio, int rows, int hd) { const int M = ratio * rows; return {M >= 48 && hd % 32 == 0, M <= 16}; }
struct SState { Buf pos, jobs, S, B, up; std::vector<int> fs, fc, fm, tk; std::vector<size_t> sg, bg; int rows = 0, most = 0; }; // what a block needs besides the arena
static std::map<Ctx*, SState*> s_states;
static std::mutex s_mu;
static SState* sstate(Ctx* c) { std::lock_guard<std::mutex> g(s_mu); SState*& s = s_states[c]; if (!s) s = new SState(); return s; }

extern "C" {

void vearl_i16_s_free(void* p, void* sp) {
    Seq* q = (Seq*)sp;
    if (!q) return;
    cudaSetDevice(((Ctx*)p)->dev);
    if (q->mem) cudaFree(q->mem);
    delete q;
}

// frees what the blocks used (called with the model)
void vearl_i16_s_drop(void* p) {
    Ctx* c = (Ctx*)p;
    std::lock_guard<std::mutex> g(s_mu);
    auto it = s_states.find(c);
    if (it == s_states.end()) return;
    cudaSetDevice(c->dev);
    for (Buf* b : {&it->second->pos, &it->second->jobs, &it->second->S, &it->second->B, &it->second->up}) if (b->p) cudaFree(b->p);
    delete it->second;
    s_states.erase(it);
}

void* vearl_i16_s_open(void* p, int nops, int nattn, const int* dk, int cap) {
    Ctx* c = (Ctx*)p;
    if (cudaSetDevice(c->dev) != cudaSuccess) return nullptr;
    Seq* q = new Seq();
    q->nops = nops; q->nattn = nattn; q->cap = up(cap, 32);
    q->dk.assign(dk, dk + nattn);
    size_t n = 0;
    for (int a = 0; a < nattn; a++) n += 2 * (size_t)up(dk[a], 32) * q->cap;
    const size_t bytes = n * 2 + (size_t)nops * 2048 + (size_t)nops * SLV * 32;
    if (cudaMalloc(&q->mem, bytes) != cudaSuccess) { cudaGetLastError(); q->mem = nullptr; vearl_i16_s_free(p, q); return nullptr; }
    int16_t* at = (int16_t*)q->mem;
    for (int a = 0; a < nattn; a++) {
        const size_t one = (size_t)up(dk[a], 32) * q->cap;
        q->K.push_back(at); q->V.push_back(at + one);
        at += 2 * one;
    }
    q->res = at;
    q->F = (uint32_t*)(at + (size_t)nops * 1024);
    q->have.assign(nops, 0);
    return q;
}

// A block: `total` values of arena, R rows (tokens and positions), n sequences with b[i] rows from position from[i], one after the other.
int vearl_i16_s_begin(void* p, size_t total, const int* tokens, const int* pos, int R, int n, void** seqs, const int* b, const int* from, const int* heads, const int* kv, const int* hd) {
    Ctx* c = (Ctx*)p;
    if (vearl_i16_r_begin(p, total, tokens, R)) return -1;
    SState* st = sstate(c);
    if (st->pos.need((size_t)R * 4)) return -1;
    CK(cudaMemcpyAsync(st->pos.p, pos, (size_t)R * 4, cudaMemcpyHostToDevice));
    const int na = n ? ((Seq*)seqs[0])->nattn : 0;
    std::vector<AttnJob> jobs((size_t)na * n);
    st->fs.assign(na, 0); st->fc.assign(na, 0); st->fm.assign(na, 0); st->sg.assign(na, 0); st->bg.assign(na, 0); st->tk.assign(na, 0);
    st->rows = st->most = 0; // the fewest rows of a sequence decide the shape of the tiles (its result does not depend on it)
    for (int i = 0; i < n; i++) st->rows = i ? std::min(st->rows, b[i]) : b[i];
    for (int a = 0; a < na; a++) {
        int row0 = 0;
        const int ratio = heads[a] / kv[a];
        for (int i = 0; i < n; i++) {
            Seq* q = (Seq*)seqs[i];
            const int M = ratio * b[i], Tk = from[i] + b[i], Ts = up(Tk, 32);
            const DotPlan pl = dot_plan(ratio, st->rows, hd[a]);
            const int rs = pl.tiled ? AT_M : dot_rows(pl.cols), cs = pl.tiled ? AT_N : dot_cols(pl.cols), rc = pl.tiled ? AT_M : dot_rows(false), cc = pl.tiled ? AT_N : dot_cols(false);
            if (Tk > q->cap) return -1;
            q->hd.resize(na); q->hd[a] = hd[a];
            jobs[(size_t)a * n + i] = {q->K[a], q->V[a], st->sg[a], st->bg[a], row0, b[i], from[i], Tk, Ts, q->cap, q->dk[a], st->fs[a], st->fc[a], st->fm[a]};
            st->fs[a] += (M + rs - 1) / rs * ((Tk + cs - 1) / cs); st->fc[a] += (M + rc - 1) / rc * ((hd[a] + cc - 1) / cc); st->fm[a] += M;
            st->tk[a] = std::max(st->tk[a], Ts); st->most = std::max(st->most, b[i]);
            st->sg[a] += (size_t)M * Ts;
            if (pl.tiled) st->bg[a] += (size_t)up(M, AT_M) * up(Tk, AT_N);
            row0 += b[i];
        }
    }
    if (!jobs.empty()) {
        if (st->jobs.need(jobs.size() * sizeof(AttnJob))) return -1;
        CK(cudaMemcpyAsync(st->jobs.p, jobs.data(), jobs.size() * sizeof(AttnJob), cudaMemcpyHostToDevice));
    }
    return 0;
}

int vearl_i16_s_rope(void* p, size_t x, size_t out, int rows, int cols, int hd, int cs, int sn) {
    Ctx* c = (Ctx*)p;
    const size_t pairs = (size_t)rows * cols / hd * (hd / 2);
    k_rope_pos<<<nb(pairs), 256>>>(AR(x), AR(out), (const int*)sstate(c)->pos.p, cols, hd, TAB(cs), TAB(sn), pairs);
    CK(cudaGetLastError());
    return 0;
}

int vearl_i16_s_attn(void* p, int a, int n, int R, size_t q, size_t k, size_t v, size_t out, int heads, int kv, int hd, const int* ms, int causal) {
    Ctx* c = (Ctx*)p;
    SState* st = sstate(c);
    const AttnJob* jobs = (const AttnJob*)st->jobs.p + (size_t)a * n;
    const int dk = kv * hd, dq = heads * hd, ratio = heads / kv;
    s_put<<<nb((size_t)R * dk), 256>>>(jobs, n, AR(k), AR(v), (size_t)R * dk, dk, hd);
    CK(cudaGetLastError());
    const size_t sg = st->sg[a], budget = (size_t)128 << 20; // values of the scores held at once: 256 MB, or one group
    const int G = (int)std::max<size_t>(1, std::min<size_t>(kv, budget / std::max<size_t>(sg, 1)));
    const size_t bg = st->bg[a];
    if (st->S.need((size_t)G * sg * 2) || (bg && st->B.need((size_t)G * bg * 2))) return -1;
    int16_t *S = (int16_t*)st->S.p, *B = (int16_t*)st->B.p;
    const int reach = softmax_reach(ms[2], ms[3]);
    // d * m < 2^31: from a shift of 32 on, the index is 0 for every d, as with a multiplier of 0
    const uint32_t sm = ms[3] > 31 ? 0 : ms[2], ss = ms[3] > 31 ? 1 : ms[3];
    const DotPlan pl = dot_plan(ratio, st->rows, hd);
    for (int g0 = 0; g0 < kv; g0 += G) {
        const unsigned gz = (unsigned)std::min(G, kv - g0);
        const dim3 ds((unsigned)st->fs[a], 1, gz), dm((unsigned)st->fm[a], 1, gz), dc((unsigned)st->fc[a], 1, gz);
        if (pl.tiled) s_dot_tiled<false><<<ds, 512>>>(jobs, n, AR(q), B, bg, AR(out), g0, ratio, hd, dq, ms[0], ms[1]);
        else if (pl.cols) s_dot<false, true><<<ds, 128>>>(jobs, n, AR(q), S, sg, AR(out), g0, ratio, hd, dq, ms[0], ms[1]);
        else s_dot<false, false><<<ds, 128>>>(jobs, n, AR(q), S, sg, AR(out), g0, ratio, hd, dq, ms[0], ms[1]);
        CK(cudaGetLastError());
        const int tk = st->tk[a];
        const size_t keep = (size_t)tk * 2;
        if (pl.tiled && tk > SM_KEEP) s_softmax<true, false, 256><<<dm, 256>>>(jobs, n, S, sg, B, bg, ratio, sm, ss, causal, reach);
        else if (pl.tiled && tk > 2048) s_softmax<true, true, 256><<<dm, 256, keep>>>(jobs, n, S, sg, B, bg, ratio, sm, ss, causal, reach);
        else if (pl.tiled) s_softmax<true, true, 128><<<dm, 128, keep>>>(jobs, n, S, sg, B, bg, ratio, sm, ss, causal, reach);
        else if (tk > SM_KEEP) s_softmax<false, false, 256><<<dm, 256>>>(jobs, n, S, sg, B, bg, ratio, sm, ss, causal, reach);
        else if (tk > 2048) s_softmax<false, true, 256><<<dm, 256, keep>>>(jobs, n, S, sg, B, bg, ratio, sm, ss, causal, reach);
        else s_softmax<false, true, 128><<<dm, 128, keep>>>(jobs, n, S, sg, B, bg, ratio, sm, ss, causal, reach);
        CK(cudaGetLastError());
        if (ratio * st->most <= 16 && tk > 256) s_ctx_one<<<dim3((hd + 31) / 32, n, gz), ONE_WARPS * 32>>>(jobs, n, S, sg, AR(out), g0, ratio, hd, dq, ms[4], ms[5]);
        else if (pl.tiled) s_dot_tiled<true><<<dc, 512>>>(jobs, n, AR(q), S, sg, AR(out), g0, ratio, hd, dq, ms[4], ms[5]);
        else s_dot<true, false><<<dc, 128>>>(jobs, n, AR(q), S, sg, AR(out), g0, ratio, hd, dq, ms[4], ms[5]);
        CK(cudaGetLastError());
    }
    return 0;
}

// The rows of this block into the Merkle trees: for the sequence i and the operation k, lens[i * nops + k] values of the arena from offs[i * nops + k].
int vearl_i16_s_commit(void* p, int n, void** seqs, const size_t* offs, const size_t* lens) {
    Ctx* c = (Ctx*)p;
    SState* st = sstate(c);
    std::vector<MoveJob> mv1, mv2;
    std::vector<LeafJob> leaf;
    std::vector<std::vector<SNodeJob>> lv(SLV);
    std::vector<size_t> lv_tot(SLV, 0);
    std::vector<StoreJob> store;
    size_t leaves = 0, nodes = 0;
    for (int i = 0; i < n; i++) {
        Seq* q = (Seq*)seqs[i];
        for (int k = 0; k < q->nops; k++) {
            const size_t len = lens[(size_t)i * q->nops + k];
            if (!len) continue;
            const int16_t* d = c->arena + offs[(size_t)i * q->nops + k];
            int16_t* res = q->res + (size_t)k * 1024;
            const size_t h = q->have[k], r = h % 1024;
            size_t N = h / 1024;
            q->have[k] = h + len;
            if (r + len < 1024) { mv1.push_back({d, res + r, (int)len}); continue; }
            const size_t cnt = (r + len) / 1024, rest = (r + len) % 1024;
            size_t in = nodes;
            nodes += cnt;
            if (r) {
                mv1.push_back({d, res + r, (int)(1024 - r)});
                leaf.push_back({(size_t)res / 2, 1024, leaves, in, 0});
            }
            const size_t direct = cnt - (r ? 1 : 0);
            if (direct) leaf.push_back({(size_t)(d + (r ? 1024 - r : 0)) / 2, direct * 1024, leaves + (r ? 1 : 0), in + (r ? 1 : 0), 0});
            if (rest) mv2.push_back({d + len - rest, res, (int)rest});
            leaves += cnt;
            // the number of a chunk in its tensor is part of its hash
            for (size_t x = leaf.size() - (r ? 1 : 0) - (direct ? 1 : 0); x < leaf.size(); x++) leaf[x].chunk0 = N + (leaf[x].dst - in);
            size_t cl = cnt;
            for (int l = 0; l < SLV && cl; l++) {
                uint32_t* F = q->F + ((size_t)k * SLV + l) * 8;
                const size_t pd = N & 1, t = pd + cl, pairs = t / 2;
                if (t & 1) store.push_back({in + cl - 1, F});
                if (!pairs) break;
                lv[l].push_back({in, nodes, pd ? F : nullptr, lv_tot[l], pairs});
                lv_tot[l] += pairs;
                in = nodes; nodes += pairs; cl = pairs; N >>= 1;
            }
        }
    }
    // one upload for all the lists
    std::vector<uint8_t> host;
    auto put = [&](const void* d, size_t bytes) { const size_t at = (host.size() + 15) / 16 * 16; host.resize(at + bytes); if (bytes) memcpy(host.data() + at, d, bytes); return at; };
    const size_t a1 = put(mv1.data(), mv1.size() * sizeof(MoveJob)), a2 = put(mv2.data(), mv2.size() * sizeof(MoveJob)), al = put(leaf.data(), leaf.size() * sizeof(LeafJob)), as = put(store.data(), store.size() * sizeof(StoreJob));
    std::vector<size_t> av(SLV, 0);
    for (int l = 0; l < SLV; l++) av[l] = put(lv[l].data(), lv[l].size() * sizeof(SNodeJob));
    if (host.empty()) return 0;
    if (st->up.need(host.size() * 2) || c->nodes.need(std::max<size_t>(nodes, 1) * 32)) return -1;
    CK(cudaMemcpyAsync(st->up.p, host.data(), host.size(), cudaMemcpyHostToDevice));
    const uint8_t* dev = (const uint8_t*)st->up.p;
    B3Key lk, nk;
    b3_context_key("vearl/merkle/leaf/v1", lk.w);
    b3_context_key("vearl/merkle/node/v1", nk.w);
    uint32_t* nd = (uint32_t*)c->nodes.p;
    if (!mv1.empty()) { s_moves<<<(unsigned)mv1.size(), 128>>>((const MoveJob*)(dev + a1)); CK(cudaGetLastError()); }
    if (leaves) {
        k_leaves<<<nb(leaves, 128), 128>>>((const int16_t*)nullptr, (const LeafJob*)(dev + al), (int)leaf.size(), leaves, lk, nd);
        CK(cudaGetLastError());
    }
    for (int l = 0; l < SLV; l++) if (lv_tot[l]) {
        s_nodes<<<nb(lv_tot[l], 128), 128>>>((const SNodeJob*)(dev + av[l]), (int)lv[l].size(), lv_tot[l], nk, nd);
        CK(cudaGetLastError());
    }
    if (!store.empty()) { s_store<<<nb(store.size(), 128), 128>>>((const StoreJob*)(dev + as), (int)store.size(), nd); CK(cudaGetLastError()); }
    if (!mv2.empty()) { s_moves<<<(unsigned)mv2.size(), 128>>>((const MoveJob*)(dev + a2)); CK(cudaGetLastError()); }
    return 0;
}

// what the trees of a sequence need to be finished on the host: the unfinished chunks [nops][1024], the subtrees [nops][SLV][32 bytes], the values committed [nops]
int vearl_i16_s_state(void* p, void* sp, int16_t* res, uint8_t* F, size_t* have) {
    Ctx* c = (Ctx*)p;
    Seq* q = (Seq*)sp;
    CK(cudaSetDevice(c->dev));
    CK(cudaMemcpy(res, q->res, (size_t)q->nops * 2048, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(F, q->F, (size_t)q->nops * SLV * 32, cudaMemcpyDeviceToHost));
    memcpy(have, q->have.data(), (size_t)q->nops * sizeof(size_t));
    return 0;
}

// The state of `s_state` put back into a sequence that has no row yet, and the keys and values of the first `rows` rows of another one: it goes on as if it had computed them.
int vearl_i16_s_fork(void* p, void* dst, void* src, int rows, const int16_t* res, const uint8_t* F, const size_t* have) {
    Ctx* c = (Ctx*)p;
    Seq *d = (Seq*)dst, *s = (Seq*)src;
    if (s->hd.empty() && s->nattn) return -1; // nothing was ever computed there
    d->hd = s->hd;
    if (rows > d->cap || rows > s->cap || d->nattn != s->nattn || d->nops != s->nops) return -1;
    CK(cudaSetDevice(c->dev));
    for (int a = 0; a < d->nattn; a++) {
        const size_t hd = s->hd[a];
        CK(cudaMemcpy2DAsync(d->K[a], d->cap * hd * 2, s->K[a], s->cap * hd * 2, rows * hd * 2, d->dk[a] / hd, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy2DAsync(d->V[a], (size_t)d->cap * 2, s->V[a], (size_t)s->cap * 2, (size_t)rows * 2, d->dk[a], cudaMemcpyDeviceToDevice));
    }
    CK(cudaMemcpy(d->res, res, (size_t)d->nops * 2048, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d->F, F, (size_t)d->nops * SLV * 32, cudaMemcpyHostToDevice));
    d->have.assign(have, have + d->nops);
    return 0;
}

} // extern "C"

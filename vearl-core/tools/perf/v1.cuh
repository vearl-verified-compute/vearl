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
using namespace nvcuda;

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", "vearl_int16.cu", __LINE__, cudaGetErrorString(e)); cudaGetLastError(); return -1; } } while (0)

static const int STRIP = 4;          // B tiles (16 outputs each) per warp in LINEAR, half of it in DOT
static const int WARPS = 4;          // warps per block
static const long long MAX_K = 65536; // terms of one sum (keeps every partial sum exact)

__device__ __forceinline__ size_t packed_at(int r, int k, int kb) {
    return ((size_t)(r >> 4) * kb + (k >> 4)) * 256 + (size_t)(r & 15) * 16 + (k & 15);
}

// int8 matrix (rows x cols, row major) -> packed, padded with zeros to (rp x kp)
__global__ void pack_i8(const int8_t* src, int rows, int cols, int rp, int kp, int8_t* out) {
    size_t t = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (t >= (size_t)rp * kp) return;
    const int r = (int)(t / kp), k = (int)(t % kp);
    out[packed_at(r, k, kp >> 4)] = (r < rows && k < cols) ? src[(size_t)r * cols + k] : (int8_t)0;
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

// out[off + i * stride + j] = round_sat(sum_k x[i][k] w[j][k], m[j], s[j]); x split, w int8 (sw[j] = the sum of its row j).
__global__ void __launch_bounds__(WARPS * 32) linear_kernel(const int8_t* ahi, const int8_t* alo, const int8_t* w, const int32_t* sw,
                                                            const uint16_t* pm, const uint8_t* ps, int rows, int cols, int mtiles, int ntiles, int kb,
                                                            int16_t* out, size_t stride) {
    __shared__ __align__(32) int32_t sc[WARPS][2 * STRIP][256];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int strips = ntiles / STRIP;
    const size_t id = (size_t)blockIdx.x * WARPS + warp;
    if (id >= (size_t)mtiles * strips) return;
    const int ti = (int)(id / strips), tj0 = (int)(id % strips) * STRIP;

    wmma::fragment<wmma::accumulator, 16, 16, 16, int> hi[STRIP], lo[STRIP];
    #pragma unroll
    for (int u = 0; u < STRIP; u++) { wmma::fill_fragment(hi[u], 0); wmma::fill_fragment(lo[u], 0); }
    for (int b = 0; b < kb; b++) {
        FragAs ah, al;
        wmma::load_matrix_sync(ah, (const signed char*)ahi + ((size_t)ti * kb + b) * 256, 16);
        wmma::load_matrix_sync(al, (const signed char*)alo + ((size_t)ti * kb + b) * 256, 16);
        #pragma unroll
        for (int u = 0; u < STRIP; u++) {
            FragBs bw;
            wmma::load_matrix_sync(bw, (const signed char*)w + ((size_t)(tj0 + u) * kb + b) * 256, 16);
            wmma::mma_sync(hi[u], ah, bw, hi[u]);
            wmma::mma_sync(lo[u], al, bw, lo[u]);
        }
    }
    #pragma unroll
    for (int u = 0; u < STRIP; u++) {
        wmma::store_matrix_sync(&sc[warp][2 * u][0], hi[u], 16, wmma::mem_row_major);
        wmma::store_matrix_sync(&sc[warp][2 * u + 1][0], lo[u], 16, wmma::mem_row_major);
    }
    __syncwarp();
    const int r = lane >> 1, c0 = (lane & 1) * 8;
    const int i = ti * 16 + r;
    if (i >= rows) return;
    for (int u = 0; u < STRIP; u++) {
        for (int c = c0; c < c0 + 8; c++) {
            const int j = (tj0 + u) * 16 + c;
            if (j >= cols) break;
            const long long z = (long long)sc[warp][2 * u][r * 16 + c] * 256 + sc[warp][2 * u + 1][r * 16 + c] + (long long)sw[j] * 128;
            out[(size_t)i * stride + j] = round_sat(z, pm[j], ps[j]);
        }
    }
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

// 2^(-f / 256) * 2^30, copied from the table of the chain (src/int16_exp2.rs) by v1_i16_exp2
__constant__ long long EXP2_Q30[256];
#define EXP_CUT (24 * 256)

__device__ __forceinline__ long long softmax_weight(int top, int v, long long m, int s) {
    const long long idx = ((long long)(top - v) * m + (1LL << (s - 1))) >> s;
    return idx < EXP_CUT ? EXP2_Q30[idx & 255] >> (idx >> 8) : 0LL;
}

// the integer softmax of int16::softmax_row, one thread per row of `cols` values; causal: the row r sees the columns 0..=r % cols
__global__ void softmax_kernel(const int16_t* x, int rows, int cols, int m, int s, int causal, int16_t* out) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const int16_t* in = x + (size_t)r * cols;
    int16_t* o = out + (size_t)r * cols;
    const int seen = causal ? r % cols + 1 : cols;
    int top = -32768;
    for (int j = 0; j < seen; j++) if (in[j] > top) top = in[j];
    long long sum = 0;
    for (int j = 0; j < seen; j++) sum += softmax_weight(top, in[j], m, s);
    for (int j = 0; j < seen; j++) o[j] = (int16_t)((2 * (softmax_weight(top, in[j], m, s) * 32767) + sum) / (2 * sum));
    for (int j = seen; j < cols; j++) o[j] = 0;
}

// ---------------------------------------------------------------- host side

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
    int rows, cols, rp, kp;
};

struct Ctx {
    int dev;
    std::vector<Mat> mats;
    Buf in[2], ahi, alo, bhi, blo, sa, sb, out;
};

static int up(int v, int a) { return (v + a - 1) / a * a; }

extern "C" {

void* v1_i16_new(int dev) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || dev < 0 || dev >= count) return nullptr;
    Ctx* c = new Ctx();
    c->dev = dev;
    return c;
}

void v1_i16_free(void* p) {
    Ctx* c = (Ctx*)p;
    if (!c) return;
    cudaSetDevice(c->dev);
    for (auto& m : c->mats) { cudaFree(m.w); cudaFree(m.sw); cudaFree(m.m); cudaFree(m.s); }
    Buf* bufs[] = {&c->in[0], &c->in[1], &c->ahi, &c->alo, &c->bhi, &c->blo, &c->sa, &c->sb, &c->out};
    for (Buf* b : bufs) if (b->p) cudaFree(b->p);
    delete c;
}

// the table of the softmax (256 values), for the device
int v1_i16_exp2(void* p, const long long* table) {
    Ctx* c = (Ctx*)p;
    CK(cudaSetDevice(c->dev));
    CK(cudaMemcpyToSymbol(EXP2_Q30, table, 256 * sizeof(long long)));
    return 0;
}

// softmax of the rows of in[0], written to out
int v1_i16_softmax(void* p, int rows, int cols, int m, int s, int causal) {
    Ctx* c = (Ctx*)p;
    if (rows <= 0 || cols <= 0 || m < 0 || m > 32767 || s < 1 || s > 62) return -1;
    CK(cudaSetDevice(c->dev));
    softmax_kernel<<<(unsigned)((rows + 255) / 256), 256>>>((const int16_t*)c->in[0].p, rows, cols, m, s, causal, (int16_t*)c->out.p);
    CK(cudaGetLastError());
    return 0;
}

// uploads one weight matrix; returns its handle, or -1 (not enough memory)
int v1_i16_mat(void* p, const int8_t* w, int rows, int cols, const uint16_t* m, const uint8_t* s) {
    Ctx* c = (Ctx*)p;
    if (rows <= 0 || cols <= 0 || cols > MAX_K) return -1;
    CK(cudaSetDevice(c->dev));
    Mat mt = {nullptr, nullptr, nullptr, nullptr, rows, cols, up(rows, STRIP * 16), up(cols, 16)};
    const size_t bytes = (size_t)mt.rp * mt.kp;
    if (c->in[0].need((size_t)rows * cols)) return -1;
    if (cudaMalloc(&mt.w, bytes) != cudaSuccess || cudaMalloc(&mt.sw, (size_t)rows * 4) != cudaSuccess || cudaMalloc(&mt.m, (size_t)rows * 2) != cudaSuccess || cudaMalloc(&mt.s, rows) != cudaSuccess) {
        cudaGetLastError();
        cudaFree(mt.w); cudaFree(mt.sw); cudaFree(mt.m); cudaFree(mt.s);
        return -1;
    }
    CK(cudaMemcpy(c->in[0].p, w, (size_t)rows * cols, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(mt.m, m, (size_t)rows * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(mt.s, s, rows, cudaMemcpyHostToDevice));
    pack_i8<<<(unsigned)((bytes + 255) / 256), 256>>>((const int8_t*)c->in[0].p, rows, cols, mt.rp, mt.kp, mt.w);
    CK(cudaGetLastError());
    sum_i8<<<(unsigned)((rows + 255) / 256), 256>>>((const int8_t*)c->in[0].p, rows, cols, mt.sw);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    c->mats.push_back(mt);
    return (int)c->mats.size() - 1;
}

// copies an int16 tensor to input slot 0 or 1
int v1_i16_load(void* p, int slot, const int16_t* data, size_t len) {
    Ctx* c = (Ctx*)p;
    if (slot < 0 || slot > 1 || len == 0) return -1;
    CK(cudaSetDevice(c->dev));
    if (c->in[slot].need(len * 2)) return -1;
    CK(cudaMemcpy(c->in[slot].p, data, len * 2, cudaMemcpyHostToDevice));
    return 0;
}

int v1_i16_out_begin(void* p, size_t len) {
    Ctx* c = (Ctx*)p;
    CK(cudaSetDevice(c->dev));
    return c->out.need(len * 2);
}

int v1_i16_out_end(void* p, int16_t* data, size_t len) {
    Ctx* c = (Ctx*)p;
    CK(cudaSetDevice(c->dev));
    CK(cudaMemcpy(data, c->out.p, len * 2, cudaMemcpyDeviceToHost));
    CK(cudaGetLastError());
    return 0;
}

static int v1split(Ctx* c, int slot, size_t off, size_t stride, int rows, int cols, int rp, int kp, Buf& hi, Buf& lo) {
    const size_t bytes = (size_t)rp * kp;
    if (hi.need(bytes) || lo.need(bytes)) return -1;
    split_i16<<<(unsigned)((bytes + 255) / 256), 256>>>((const int16_t*)c->in[slot].p, off, stride, rows, cols, rp, kp, (int8_t*)hi.p, (int8_t*)lo.p);
    CK(cudaGetLastError());
    return 0;
}

// rows x (rows of the matrix): x = the rows in[0][off + i * stride ..]; written at out[out_off + i * out_stride + j]
int v1_i16_linear(void* p, int handle, size_t off, size_t stride, int rows, size_t out_off, size_t out_stride) {
    Ctx* c = (Ctx*)p;
    if (handle < 0 || handle >= (int)c->mats.size() || rows <= 0) return -1;
    CK(cudaSetDevice(c->dev));
    const Mat& m = c->mats[handle];
    const int mp = up(rows, 16);
    if (v1split(c, 0, off, stride, rows, m.cols, mp, m.kp, c->ahi, c->alo)) return -1;
    const int mtiles = mp / 16, ntiles = m.rp / 16;
    const size_t warps = (size_t)mtiles * (ntiles / STRIP);
    linear_kernel<<<(unsigned)((warps + WARPS - 1) / WARPS), WARPS * 32>>>((const int8_t*)c->ahi.p, (const int8_t*)c->alo.p, m.w, m.sw, m.m, m.s,
        rows, m.rows, mtiles, ntiles, m.kp / 16, (int16_t*)c->out.p + out_off, out_stride);
    CK(cudaGetLastError());
    return 0;
}

// a[i] = in[0][a_off + i * a_stride ..], b[j] = in[1][b_off + j * b_stride ..], k terms; written at out[out_off + i * out_stride + j]
int v1_i16_dot(void* p, size_t a_off, size_t a_stride, int ra, size_t b_off, size_t b_stride, int rb, int k, int m, int s,
                  size_t out_off, size_t out_stride) {
    Ctx* c = (Ctx*)p;
    if (ra <= 0 || rb <= 0 || k <= 0 || k > MAX_K || m < 0 || m > 32767 || s < 1 || s > 62) return -1;
    CK(cudaSetDevice(c->dev));
    const int mp = up(ra, 16), np = up(rb, DSTRIP * 16), kp = up(k, 16);
    if (v1split(c, 0, a_off, a_stride, ra, k, mp, kp, c->ahi, c->alo)) return -1;
    if (v1split(c, 1, b_off, b_stride, rb, k, np, kp, c->bhi, c->blo)) return -1;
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

} // extern "C"

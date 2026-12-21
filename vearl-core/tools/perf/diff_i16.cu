// Differential test: the new LINEAR (gpu/vearl_int16.cu) against the previous kernel (v1) and against a plain CPU reference, bit for bit.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <random>
#include <cuda_runtime.h>
#include <mma.h>
using namespace nvcuda;
namespace v1 {
#include "v1.cuh"
}
#include KERNEL_FILE

static int16_t cpu_round_sat(long long z, long long m, int s) {
    long long v = (z * m + (1LL << (s - 1))) >> s; if (v > 32767) v = 32767; if (v < -32767) v = -32767; return (int16_t)v;
}
int main() {
    std::mt19937_64 g(12345);
    struct C { int rows, n, k; bool hot, extreme; } cases[] = {
        {1, 17, 5, false, false}, {1, 4096, 2560, false, false}, {3, 130, 33, true, false}, {7, 256, 64, false, true}, {8, 129, 65, true, true},
        {16, 1000, 1000, false, false}, {17, 513, 300, true, false}, {33, 2560, 4096, false, false}, {64, 777, 777, true, true}, {95, 1024, 2560, false, false},
        {97, 9728, 2560, false, false}, {128, 2560, 9728, true, false}, {129, 300, 129, false, true}, {500, 4096, 2560, false, false}, {1000, 321, 640, true, true},
        {2048, 1024, 2560, false, false}, {5, 151936 / 16, 2560, false, false}, {40, 65, 65536, false, true}, {260, 200, 31, true, true}};
    void* a = v1::v1_i16_new(0); void* b = vearl_i16_new(0);
    int bad = 0, total = 0;
    for (auto& c : cases) {
        std::vector<int8_t> w((size_t)c.n * c.k); for (auto& x : w) x = c.extreme ? ((g() & 1) ? 127 : -128) : (int8_t)((int)(g() % 255) - 127);
        std::vector<uint16_t> m(c.n); std::vector<uint8_t> s(c.n);
        for (int i = 0; i < c.n; i++) { m[i] = c.hot ? 20000 + g() % 12767 : 2000 + g() % 7000; s[i] = c.hot ? 14 + g() % 7 : 24 + g() % 5; }
        std::vector<int16_t> x((size_t)c.rows * c.k);
        for (auto& v : x) { int r = (int)(g() % 6); v = c.extreme ? (int16_t)(r < 3 ? 32767 : -32767) : (int16_t)((int)(g() % 65535) - 32767); if (r == 5 && !c.extreme) v = -32768 + (int)(g() % 2); }
        int ha = v1::v1_i16_mat(a, w.data(), c.n, c.k, m.data(), s.data()), hb = vearl_i16_mat(b, w.data(), c.n, c.k, m.data(), s.data());
        if (ha < 0 || hb < 0) { printf("upload failed for %d x %d x %d\n", c.rows, c.n, c.k); bad++; continue; }
        // with an offset and a stride larger than K, like the engine does
        const size_t off = 3, stride = c.k + 5; std::vector<int16_t> xs(off + (size_t)c.rows * stride + 8, 77);
        for (int r = 0; r < c.rows; r++) memcpy(&xs[off + (size_t)r * stride], &x[(size_t)r * c.k], c.k * 2);
        const size_t ostride = c.n + 3, ooff = 2; std::vector<int16_t> oa(ooff + (size_t)c.rows * ostride + 4, 0), ob = oa;
        v1::v1_i16_load(a, 0, xs.data(), xs.size()); vearl_i16_load(b, 0, xs.data(), xs.size());
        v1::v1_i16_out_begin(a, oa.size()); vearl_i16_out_begin(b, ob.size());
        cudaMemset(((v1::Ctx*)a)->out.p, 0, oa.size() * 2); cudaMemset(((Ctx*)b)->out.p, 0, ob.size() * 2);
        int ra = v1::v1_i16_linear(a, ha, off, stride, c.rows, ooff, ostride), rb = vearl_i16_linear(b, hb, off, stride, c.rows, ooff, ostride);
        cudaDeviceSynchronize();
        v1::v1_i16_out_end(a, oa.data(), oa.size()); vearl_i16_out_end(b, ob.data(), ob.size());
        // CPU reference on a sample of the outputs (all of them for small cases)
        long long cpu_bad = 0, checked = 0;
        const size_t stepi = c.rows * (size_t)c.n > 200000 ? 7 : 1;
        for (int i = 0; i < c.rows; i++) for (int j = 0; j < c.n; j += (int)stepi) {
            long long z = 0; for (int k = 0; k < c.k; k++) z += (long long)x[(size_t)i * c.k + k] * w[(size_t)j * c.k + k];
            checked++; if (cpu_round_sat(z, m[j], s[j]) != ob[ooff + (size_t)i * ostride + j]) cpu_bad++;
        }
        const bool same = ra == 0 && rb == 0 && oa == ob;
        total++; if (!same || cpu_bad) bad++;
        printf("%-5s rows %5d n %6d k %6d%s%s  v1==new: %s  cpu mismatches: %lld/%lld\n", (same && !cpu_bad) ? "ok" : "FAIL", c.rows, c.n, c.k, c.hot ? " hot" : "", c.extreme ? " extreme" : "", same ? "yes" : "NO", cpu_bad, checked);
    }
    printf("%d cases, %d failing\n", total, bad);
    return bad != 0;
}

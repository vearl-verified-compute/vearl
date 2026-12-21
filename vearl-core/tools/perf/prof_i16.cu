#include KERNEL_FILE
#include <random>
int main(int argc, char** argv) {
    int M = argc > 1 ? atoi(argv[1]) : 2048, N = argc > 2 ? atoi(argv[2]) : 9728, K = argc > 3 ? atoi(argv[3]) : 2560;
    void* ctx = vearl_i16_new(0); std::mt19937 g(3);
    std::vector<int8_t> w((size_t)N * K); for (auto& x : w) x = (int8_t)((int)(g() % 255) - 127);
    std::vector<uint16_t> m(N, 5000); std::vector<uint8_t> s(N, 26);
    int h = vearl_i16_mat(ctx, w.data(), N, K, m.data(), s.data());
    std::vector<int16_t> x((size_t)M * K); for (auto& v : x) v = (int16_t)((int)(g() % 65535) - 32767);
    vearl_i16_load(ctx, 0, x.data(), x.size()); vearl_i16_out_begin(ctx, (size_t)M * N);
    for (int i = 0; i < 4; i++) vearl_i16_linear(ctx, h, 0, K, M, 0, N);
    cudaDeviceSynchronize(); printf("done\n"); return 0;
}

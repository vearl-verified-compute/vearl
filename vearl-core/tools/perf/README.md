Kernel benchmark and bit-exactness tools for `gpu/vearl_int16.cu` (see docs/26).

Note: these tools drive `vearl-infermodel` and the Testnet 2 inference engine, whose code is published step by step; until then the recorded results and the expected roots can be read but not reproduced from this repository alone.

- `diff_i16.cu`: new LINEAR vs the previous kernel (`v1.cuh`, namespaced copy of `vearl_int16_before.cu.txt`) vs a CPU reference, bit for bit.
- `bench_i16.cu`: LINEAR vs cuBLASLt INT8 GEMM on Qwen3-4B shapes (needs `-lcublasLt`).
- `prof_i16.cu`: one shape, for Nsight Compute.

nvcc -O3 -arch=sm_86 -ccbin g++-13 -DKERNEL_FILE="\"vearl-core/gpu/vearl_int16.cu\"" diff_i16.cu -o diff_i16   (paths: adapt KERNEL_FILE)

## bench_suite.py: the reproducible suite

`python3 bench_suite.py --bin PATH/vearl-infermodel --models DIR [--only q06,q4b,lm4b,prover4b,esmc] [--concurrency 2,3] [--json out.json] [--record]`

Runs on the machine with the GPU and the `.vmodel` files. For each model and prompt length: honest runs of the whole program and trace commitment (min / P50 /
P95 / max), nvidia-smi sampling during the timed part (power, energy per run, peak VRAM, utilisation), and a check of the trace root against
`bench_expected.json` (a changed root is an arithmetic regression whatever the speed). Then verified generation (prompt of 32 tokens, 48 steps: step time
P50 / P95 / P99, tokens/s, energy per token, generation root check), optional concurrency (N generation processes at once), and a complete dispute on
Qwen3-0.6B (rounds, bytes, time). Exit code 1 when a root differs. `--record` rewrites `bench_expected.json`: do that only for an intended and documented change of
the arithmetic. Reference results: `results-A10-2026-12-21.json`, `results-generation-A10-2026-12-21.json` (NVIDIA A10, driver 595, CUDA 12.4).
`vearl-infermodel generate-par MODEL TOKENS N JOBS` runs JOBS generations in one process sharing the model, as a node does.

Every prefill case is run twice: the full run (key `model:tokens`, every tensor of the trace comes back to the host) and the lean run (key `model:tokens:lean`,
`VEARL_BENCH_LEAN=1`: what a worker does for a one-pass job, only the result comes back and the card hashes the trace). Both must give the root recorded in
`bench_expected.json`. `vearl-infermodel lean-evidence MODEL TOKENS` times what a dispute costs a lean worker (the program again, compared with its commitments).
Environment switches: `VEARL_LEAN=off`, `VEARL_GPU_HASH=off`, `VEARL_RESIDENT=off` bring back the earlier paths (same roots, slower).

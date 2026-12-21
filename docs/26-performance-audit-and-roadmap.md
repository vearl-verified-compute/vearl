# 26. Performance audit and roadmap (inference, GPU kernels, verification)

Status: working document, 2026-12-21. Everything below that is called "measured" was run on the machine named next to it; nothing is estimated
or extrapolated. Nothing here changes consensus, nothing is deployed.

Hardware used: NVIDIA A10 24 GB (sm_86, 72 SMs, 600 GB/s), driver 595, CUDA 12.4, 30 vCPU. Not available to this work: Hopper, Blackwell, a
second GPU type. Anything about wgmma/TMA/FP8/tcgen05 is therefore a plan, not a result.

## 1. What the chain executes today

* Verified inference (docs/23, docs/24): the model is a list of 16-bit integer operations (`infer::Op`). An executor runs it, commits to every
  tensor with a Merkle root (chunks of 1,024 values) and to the list of tensor roots (the trace). Two executors that disagree play a dispute
  that ends on one cell recomputed by the judge.
* `gpu/vearl_int16.cu`: exact int16 matrix products on int8 tensor cores (value = 256*hi + lo + 128, two int8 planes, exact int32 partial sums
  up to K = 65,536, recombined in 64 bits, then `round_sat((z*m + 2^(s-1)) >> s)`), integer softmax, dot products for attention.
* `src/int16gpu.rs`: one GPU call per operation (`Linear`, `MatMulT`, `Scores`, `Context`, `Softmax`); the activations are copied to the card for
  each operation and the result copied back. All other operations (`Rms`, `Rope`, `Lut`, `Mul`, `Add`, `Bias`, `Transpose`, `LastRow`) run on
  the CPU. Any GPU failure falls back to the CPU: "slower, never different".
* Generation = one full verified step per token; a step reuses the rows of the previous step (`Prev`, `reuse_val`) so only the new row is
  computed. The trace of every step is committed.

## 2. Measured baseline (before any change of this work)

Kernel level, `vearl_i16_linear` (includes the activation split) against cuBLASLt INT8 GEMM, A10, Qwen3-4B shapes, best of 3 rounds of 30:

| shape (N x K) | M | old kernel TOPS (int8 planes) | cuBLASLt TOPS (1 plane) |
|---|---|---|---|
| up 9728x2560 | 2048 | 36 | 146 |
| down 2560x9728 | 2048 | 58 | 150 |
| q 4096x2560 | 2048 | 76 | 125 |
| q 4096x2560 | 512 | 60 | 118 |
| up 9728x2560 | 1 | 0.0616 ms (405 GB/s) | 0.0685 ms |

End to end, Qwen3-4B, A10 (one run, tokens fixed, old kernel):

* `run` 16 / 128 / 512 tokens: 3.1 s / 4.1 s / 9.3 s, of which 2.4 s is `Model::check()` (reads and hashes every weight; the CLI pays it, a worker
  does not: it uses `run_loaded`).
* Operation time at 512 tokens: `Linear` 0.93 s, `Rms` 0.95, `Rope` 0.71, `Scores` 0.43, `Softmax` 0.41, `Context` 0.31, `Add` 0.24, `Mul` 0.19,
  `Lut` 0.16, `Transpose` 0.12. The matrix products are about 20 % of the operation time.
* Verified generation, `lm4b` (Qwen3-4B), 32-token prompt, 24 new tokens: 1.4 tokens/s, 0.44 s per step in steady state, of which `Linear` 0.04 s,
  `Rms` 0.15 s, `Rope` 0.12 s, the other CPU operations about 0.1 s.

## 3. Changes made and measured

### 3.1 New LINEAR kernel (`gpu/vearl_int16.cu`)

* Tiled kernel on `mma.sync.m16n8k32` int8 with `cp.async` multi-stage pipeline, `ldmatrix`, swizzled shared memory. The activations are stored
  "stacked" (8 hi rows then 8 lo rows per group) so one accumulator holds hi and lo of the same output: `z = 256*acc_hi + acc_lo + 128*sw`.
* Split-K is allowed because the arithmetic is integer (associative): partial sums are added with 64-bit atomics into a workspace, then
  `lin_finish` applies `round_sat`. The result cannot depend on the number of splits.
* Eight tile shapes; the first time a shape (row bucket, N, K) is seen, the host times every shape and split count and keeps the fastest
  (`VEARL_I16_TUNE=0` disables the search and uses a fixed rule; `VEARL_I16_TUNE_LOG=1` prints the timings). The choice changes speed only.
* Blocks are walked in groups to reuse tiles in L2.

Correctness (measured): `diff_i16` (tools in `tools/perf`, 19 cases: hot multipliers, extreme values +-32767, offsets and strides, K from 5 to
65,536, N up to 9,728) compares the new kernel with the previous kernel and with a CPU reference, bit for bit: 0 differences. The repository GPU
tests (`infer_gpu`, `infer`, `int16`) pass. On the real Qwen3-4B (`run` 16/128/512 tokens and a 24-token generation) the trace roots and the
generation root are identical to the ones of the previous kernel.

Speed (measured, A10, best of 3): old kernel at M = 2048 on the large shapes 36-76 TOPS, new kernel 90-107 TOPS; cuBLASLt int8 reaches 125-150 TOPS
on a single plane. Vearl really needs two planes, so the fair reference is cuBLASLt on 2M rows: the new kernel is at 53-70 % of that for
M = 2048, 68-100 % for M = 512 and 75-105 % for M = 16-128. **The target of 90 % of cuBLAS is NOT reached for large M.** For M = 1 the kernel is
memory-bound at 280-345 GB/s (47-57 % of the card's 600 GB/s), about the same time as cuBLASLt.

Known limits: the large-M case needs a better mainloop (ncu: 118 registers, 8 warps/SM, tensor pipe about 65 % busy, DRAM 86 % because the
re-read of the weights is not yet absorbed by L2); sm_89 / sm_90 / sm_100 are untested (no hardware here).

### 3.2 Thread scheduling of the CPU operations (`src/infer.rs`, `par_units_from`)

The reference executor started up to 30 threads for every operation as soon as the whole tensor had 8,192 values, even when a generation step
had a single new row to compute. The threshold now looks at the work left to do. Only the schedule changes. Measured: a steady-state generation
step goes from 0.44 s to 0.24 s (`Rms` 0.15 -> 0.03 s, `Rope` 0.12 -> 0.01 s), same generation root `c350c900...`.

### 3.3 The whole program on the card (`Accel::run_all`, `int16gpu::run_program`, kernels `vearl_i16_r_*`)

For an honest run (no per-value hook) of a token input, a card that takes every operation of the program now runs it without going back to the
CPU: one arena holds all the tensors, the operations are exact integer kernels (`Rms` with the integer square root, `Rope`, `Lut`, `Mul`, `Add`,
`Bias`, `Transpose`, `LastRow`, `EmbedT`, `Softmax`, the tiled `Linear`, and `bdot_tc` for `Scores`/`Context`: one tensor-core launch for all the
heads, same hi/lo decomposition as `dot_kernel`). The tensors come back to the host once, in 64 MB blocks through pinned memory, copied into the
tensors by parallel threads; the forbidden value -32768 is searched on the card (any hit: the CPU run decides). It is used only when `tamper` is
`None`; `VEARL_RESIDENT=off` turns it off. A program with an operation outside that list (`Embed`, `Input`, `MatMulT`) or a table out of range
simply keeps the per-operation path: slower, never different. Because a run of a few hundred rows costs the card about what one row does, the
resident run recomputes the whole sequence at every generation step and does not need the previous step's tensors.

Correctness (measured): `tests/infer_gpu.rs::the_whole_program_on_the_card_is_the_cpu_program` compares every tensor of a block with every operation
(gains up to 2^30, saturating multipliers, lengths 1, 2, 15, 16, 17, 31, 33, 64, 65, 199) with the CPU; `a_generation_on_the_resident_card_gives_the_root_of_the_cpu`
compares generation roots. On the real models the trace roots are identical with and without the resident path: Qwen3-4B (16/128/512 tokens), Qwen3-0.6B,
Prover-4B and ESMC (100 tokens), and the 24-token generation root of Qwen3-4B (`c350c900...`). All inference tests of the repository pass
(`infer`, `infer_gen`, `infer_gen_net`, `infer_gen_state`, `infer_gpu`, `infer_heads`, `infer_incremental`, `infer_net`, `infer_robust`, `infer_state`, `int16`, `gpu`,
`fuzz_infer_state`).

Speed (measured, A10, Qwen3-4B, same machine, program run only, without the weight check of the CLI):

| tokens | per-operation path (before) | whole program on the card |
|---|---|---|
| 16 | about 0.6 s | 0.20 s |
| 128 | about 1.6 s | 0.34 s |
| 512 | about 4.5 s | 0.84 s (computation 0.3 s, the rest is copying 4 GB of tensors back) |

Verified generation, 32-token prompt, 64 new tokens (run + trace hashing, per step, P50 / P95 / P99): per-operation path with the fixed scheduling
0.300 / 0.330 / 0.340 s; resident 0.120 / 0.150 / 0.210 s (8.3 tokens/s at P50). At the very start of this work the same step cost about 0.47 s
(1.4 tokens/s measured end to end). The first step of a process costs 0.3 s (pinned memory, auto-tuning).

What is left in a step (about 0.12 s): copying the committed tensors back (about 100 MB per step at short context) and the Merkle hashing of the trace
on the CPU (0.03 s), then about 700 small launches. Everything the chain commits to is still computed, copied and hashed: no verification was removed.

### 3.4 Only the new rows travel and are hashed (`same_prefix`, `Trace::after`, `vearl_i16_r_fetch_segs`)

A generation step recomputes the whole sequence on the card, but the operations with one row per token (`Embed`, `EmbedT`, `Linear`, `Rms`, `Rope`,
`Lut`, `Mul`, `Add`, `Bias`, `Context`) hold, for the earlier tokens, exactly the values of the step before (a causal model reads nothing from later
tokens; this is the same rule the CPU path has always used, `reuse_val`). So:
* only the rows after the old ones are copied back from the card (gathered on the card, sent through pinned memory); the old rows are copied on
  the host from the previous trace by parallel threads, and the host vectors are no longer zero-filled (they are fully written before use);
* the Merkle leaves of the chunks that lie entirely inside the old rows are kept from the previous trace (`Trace` now stores its leaves, 1.5 % of its
  size) and only the other chunks are hashed again. The committed trace is the same: it is still the full trace of the step.

Assumption, written down: the previous trace is the honest run of the sequence one token shorter. `run_step` offers it only then (not at or just
after a step where a test cheats), and `Trace::after` refuses a trace that does not belong to the program.

Correctness (measured): `tests/infer_incremental.rs::the_trace_of_a_step_that_reuses_the_leaves_before_is_the_trace_of_a_full_hashing` compares
`Trace::after` with a full `Trace::new` at every length 1..39; the generation roots of Qwen3-4B (64 and 100 steps) are identical with the whole
new path, with the per-operation CPU path (`VEARL_RESIDENT=off`) and with every reuse turned off (`VEARL_NO_INCREMENTAL=1`): `f103e15d...`
(64 steps) and `97d4d584...` (100 steps). All the inference tests pass.

Tile-shape tuning for runs of up to 256 rows now happens when the model is loaded (`vearl_i16_warm`, `VEARL_I16_WARM=0` to skip), not inside a step:
without it the first step of every new size paid 0.5 s (P99 0.65 s).

Speed (measured, A10, Qwen3-4B, verified generation, 32-token prompt, steady state, run + trace hashing per step):

| | P50 | P95 | P99 | tokens/s at P50 |
|---|---|---|---|---|
| start of this work (one verified step) | about 0.47 s | | | 1.4 (measured end to end) |
| 3.3 whole program on the card (64 steps) | 0.120 s | 0.150 | 0.210 | 8.3 |
| 3.4 only new rows, 64 steps (context 32-96) | 0.050 s | 0.070 | (0.65, tuning) | 20 |
| 3.4 + tuning at load, 100 steps (context 32-132) | 0.060 s | 0.090 | 0.090 | 16.7 |

A step is now about 0.027 s of computation on the card (about 0.006 s of launches), 0.008 s of copying, a few ms of hashing and the host copy of the old
rows. The step grows with the context because the card recomputes every row (a few ms per 100 tokens at this size) and the attention tensors
(`Scores`, `Softmax`, `Transpose`) are whole tensors that change at every step. Not measured: energy, concurrency, a 7B+ model, contexts above 1,024.

### 3.5 Scope: the models we have, a reproducible suite, and the memory of the card

Scope decision (2026-12-21): only the models the chain actually has are tested: Qwen3-0.6B, Qwen3-Embedding-4B, Qwen3-4B, Pythagoras-Prover-4B, ESMC-6B.
Nothing at 10 billion parameters or more is built or measured.

**Suite** (`tools/perf/bench_suite.py`, `vearl-infermodel bench`): for each model and prompt length it times honest runs of the whole program and the
commitment of the trace (min / P50 / P95 / max), samples the GPU with nvidia-smi during the timed part (power, energy per run, peak memory), checks the
trace root against `bench_expected.json` (a root that changes between two builds is an arithmetic regression whatever the speed), times a verified
generation (P50 / P95 / P99 of a step) and plays a whole dispute. `--record` rewrites the reference roots, `--env VEARL_RESIDENT=off` measures the older path.
Result of the run kept in `tools/perf/results-A10-2026-12-21.json`: 12 roots checked, 0 regression.

| model / tokens | program P50 (s) | trace commitment P50 (s) | peak VRAM (MiB, with the weights) | energy per run (J, GPU only) |
|---|---|---|---|---|
| Qwen3-0.6B / 128 | 0.026 | 0.0005 | 1,333 | 2.6 |
| Qwen3-0.6B / 512 | 0.132 | 0.0007 | 2,449 | 14 |
| Qwen3-Embedding-4B / 16 | 0.024 | 0.0003 | 4,741 | 1.9 |
| Qwen3-Embedding-4B / 128 | 0.085 | 0.0003 | 5,425 | 5.9 |
| Qwen3-Embedding-4B / 512 | 0.447 | 0.0008 | 8,641 | 44 |
| Qwen3-4B / 128 | 0.081 | 0.0005 | 6,145 | 6.0 |
| Qwen3-4B / 512 | 0.446 | 0.0008 | 9,361 | 43 |
| Prover-4B / 128 | 0.082 | 0.0005 | 6,145 | 6.7 |
| ESMC-6B / 100 | 0.150 | 0.0011 | 8,723 | 15 |
| ESMC-6B / 300 | 0.551 | 0.0027 | 12,507 | 57 |

(Numbers after sections 3.5 to 3.7. The "trace commitment" column is what the host still does after the card gave the Merkle roots: building the trace tree. The first run of
the suite, before 3.6, gave program + hashing of 0.124 + 0.067 s, 0.554 + 0.222 s and 0.610 + 0.276 s for Embedding-4B at 128 and 512 tokens and ESMC at 300 residues.)

Generation (32-token prompt, 48 steps, the whole loop of a step: program, trace commitment, bookkeeping): Qwen3-4B 0.030 s per step at P50 (33 tokens/s),
0.037 s at P95, first step 0.12-0.14 s; Prover-4B 0.032 s (31 tokens/s); 3.4-3.7 J per token (GPU only, about 102 W, utilisation 65-70 %). A full dispute
on Qwen3-0.6B (48 tokens): 21 rounds, 12,052 bytes of moves, largest move 5,412 bytes. Not measured: network traffic.

For comparison, the first measurements of this project (docs/memory, per-operation path on the same card) were 25-31 s of program plus 6-10 s of hashing
for about 300 residues of ESMC: now 0.61 s and 0.28 s.

**Memory of the card.** Before, the arena for all the tensors of a run stayed allocated after the run (up to 20 GB) and was needed whole: ESMC at 1,024
residues (13.9 G values, 28 GB) did not fit a 24 GB card and fell back to the CPU (23.3 s). Now (a) an arena above 1 GiB is given back at the end of a run
(`vearl_i16_r_end`), so a miner or another job can use the memory; (b) when the tensors do not all fit, the run streams them: each tensor gets a place in
a pool from its operation to its last reader (first-fit, `FreeList`), is checked and copied to the host right after it is computed, and its place is then
reused. ESMC at 1,024 residues: 6.7 s on the card (peak 22 GB), same trace root as the CPU run (`6d5542aa...`). Qwen3-4B at 1,024 tokens (5.2 G values):
1.3 s program + 0.55 s hashing, peak 14.6 GB. If even the pool is too small the run falls back to the CPU, as before. The host still holds all the tensors
of a trace (28 GB for ESMC at 1,024): a worker for long proteins needs that much RAM; reducing it means keeping tensors on the card or on disk, which is a change of the
`Trace` design, not done.
Tests: `tests/infer_gpu_stream.rs` (a forced small pool must stream on the card with the CPU's values, a pool too small must fall back with the same values).

### 3.6 Second pass: overlapped copies, the model check, concurrency (measured, A10)

What the profile of a 512-token run (231 ms of kernels) and of a generation step (22 ms of kernels, 38 ms of wall time) showed, and what was done.
Every change below leaves every trace root and generation root unchanged (`bench_expected.json`, 0 regression) and every test green.

1. **Copy back while computing.** A thread copies each tensor to the host as soon as the card has computed it (events + two pinned staging buffers), while
   the card goes on with the next operations. Before, the card computed, then everything was copied. 512 tokens on Embedding-4B: 0.554 s -> 0.429 s. The program
   is now limited by the PCIe link of this machine (Gen4 x8: 4 GB of trace in about 0.4 s, 10 GB/s), not by the card (0.13 s of kernels).
2. **Softmax: a block per row** instead of a thread per row (it was 18 % of the kernel time of a prefill): max and sum are integers, so any order of
   reduction is exact; same division expressions as the CPU. Small gain in the end-to-end time (0.443 -> 0.425 s).
3. **Previous rows copied while the card computes.** In a generation step the rows of earlier tokens come from the step before; this host copy (7 ms) used to
   start after the card had finished. It now runs on the CPU cores during the computation of the card (`Accel::run_all` takes the previous tensors).
   Step: 0.050 s -> 0.038 s P50 (20 -> 26 tokens/s).
4. **The model is not checked again for every generation job.** `Prover::generate_sampled` ran `Model::check` (reads every weight, about 2 s on a 4B model) at the
   start of each job, while a worker checks the model once, when it loads it. `Prover::generate_checked` skips the second check and the worker uses it; the
   public `generate`/`generate_sampled` still check. A job of 48 tokens: 4.1 s -> 1.6 s (30 tokens/s over the whole job). This does not touch any
   security parameter: the check is the same function, run once per model instead of once per job (test:
   `a_generation_of_a_model_that_was_checked_at_load_is_the_same_generation`; `generate` still refuses a model that does not check).
5. **Streaming mode** (section 3.5): the forbidden-value check is read once after the last operation instead of after each one; small tensors are
   copied in one call. Still slow when the memory of the card is very short (0.2-0.4 s per generation step), which is the price of fitting.

**Where the generation step goes now** (Qwen3-4B, about 40 rows, 22 ms of card time): 15 ms in the 258 LINEAR products (3.6 GB of weights read: 240 GB/s,
40 % of the 600 GB/s of the card), the rest in 750 small kernels. In isolation (tools/perf/bench_i16, M = 36) the LINEAR kernel reads the 25 MB matrices at
300-330 GB/s, the same as cuBLASLt on the same shapes (0.085 ms against 0.080 ms): every tile shape the tuner tries ends at about the same time, so the
limit is the mainloop (one synchronisation per 64 values of K), not the tile choice. A dedicated weight-streaming kernel for M <= 64 could save about 5 ms
of the 38 ms; not done.

**Energy and concurrency** (`bench_suite.py --concurrency 2,3`; generation of Qwen3-4B, 48 tokens, same prompt):

| jobs at once | how | tokens/s of the card (total) | per job | J per token | peak VRAM |
|---|---|---|---|---|---|
| 1 | 1 process | 26-30 | 26-30 | 4.1 | 5.8 GB |
| 2 | 2 processes (2 copies of the weights) | 34-36 | 17-18 | 3.5-3.7 | 11.5 GB |
| 3 | 3 processes | 28-44 (two runs, 44 then 28: unstable) | 9-15 | 3.3-4.2 | 17.3 GB |
| 4 | 4 processes | 14 (the card is full: 3 of the 4 fall into the slow streaming mode) | 3 | 7.8 | 22 GB |
| 2 | 1 process, shared model (as a node runs jobs) | 29.8 | 15 | not measured | 5.8 GB |
| 4 | 1 process, shared model | 23.8 | 6 | not measured | 5.8 GB |

Reading: a card gives about 30 tokens/s of verified generation in total however the jobs are cut; several jobs of one node share one card context and are run one
step at a time (the lock is held for the whole step of one job), so more jobs mean the same total and a longer wait for each. Several processes that
each hold their own copy of the weights gain a little (up to 1.2-1.5x) because the card and the CPU of one process work while the other waits, at the cost
of the memory (the card is full at 4 jobs of 4B). A real gain needs one stream and one arena per job on a shared model: not done.

### 3.7 Merkle hashing of the trace on the card (BLAKE3 in CUDA, `vearl_i16_r_roots`)

A prefill used to end with the CPU hashing every tensor of the trace (0.23 s for 512 tokens on a 4B model, 0.28 s for 300 residues of ESMC, 30-40 % of the
time). The card now hashes them: one BLAKE3 `derive_key("vearl/merkle/leaf/v1")` per chunk of 1,024 values, then the levels of the perfect Merkle tree
(padded with zero hashes, `derive_key("vearl/merkle/node/v1")`), and returns **one 32-byte root per tensor** (32 KB for a whole trace). The host builds the trace
tree from those roots (`Trace::from_roots`). The chunk leaves are no longer kept in the trace: an opening hashes the tensor it opens, as before (the next step of
a generation takes the roots from the card again).

* **Same bits as the CPU, tested against the `blake3` crate**: `the_card_hashes_a_tensor_of_any_length_to_the_root_of_the_cpu` (every length from 0 to 2,100
  values and bigger ones, tensors at 2-byte-aligned places, extreme values), `a_trace_built_from_the_roots_of_the_card_is_the_trace_of_the_cpu` (every tensor
  and the trace root of whole programs), `a_prover_built_with_the_roots_of_the_card_answers_a_dispute_like_the_cpu_one` (the openings are byte for byte the
  same), and the 12 regression roots + 2 generation roots of the suite are unchanged. `VEARL_GPU_HASH=off` brings back the CPU hashing.
* **Where the trust sits**: the roots come from the same card memory as the tensors that are copied to the host. A transfer error between the card and the host
  would make the committed root differ from the host copy of the tensor; the executor would then fail its own opening in a dispute. The CPU path would have
  committed to the corrupted copy consistently. This is the same kind of hardware fault that a wrong kernel result already is (the card computes the values),
  not a new attack surface: nothing here is read from a network or from another party.
* **Performance trap found on the way**: the first version (a thread per leaf, each reading its own 2 KB) read 30 GB of memory to hash 4 GB (ncu: L2 hit rate 19 %,
  120 ms). A warp now loads the 32 blocks of its 32 leaves together, coalesced, into shared memory: 16 ms for 1.96 M leaves, 7.5x less. The levels cost 0.7 ms.
  The copy back and this kernel overlap; a blocking CUDA call on another stream cost 120 ms when it queued behind the copy, so everything here is on one stream order.
* Effect: Embedding-4B, 512 tokens: 0.425 + 0.232 s -> 0.447 + 0.001 s (-32 %); 128 tokens: 0.079 + 0.060 s -> 0.085 + 0.000 s (-39 %); ESMC 300 residues
  0.519 + 0.277 -> 0.551 + 0.003 s (-31 %); Qwen3-4B generation step 0.038 s -> 0.030 s at P50 (the incremental CPU hashing was already small; P95 0.049 -> 0.037).

### 3.8 Lean prefill: the trace stays on the card (`Accel::run_lean`, `Prover::shared_lean`)

After 3.7 a 512-token prefill of a 4B model is 0.447 s, of which 0.13 s is the card computing and 0.02 s hashing: the rest is the **copy of 4 GB of trace to host RAM**
(PCIe Gen4 x8, about 10 GB/s on this machine) that nobody reads unless a dispute happens. A worker that answers a one-pass job (embedding, protein embedding, a prompt
scored once) now uses a **lean run**: the card computes every tensor, hashes every tensor (3.7), and only the output of the last operation comes back (1.3 MB for a
4B model at 512 tokens instead of 4 GB). The host builds the trace tree from the roots exactly as before; the committed trace root is the same bit for bit.

* **When a dispute (or an `evidence` request) needs the other tensors**, the prover runs the program again (`Prover::tensors`), **compares the roots of that run with the roots it
  committed to**, and refuses to answer if they differ. A worker whose recomputation does not give its own commitment cannot defend it: it loses the dispute, it never wins one it
  should lose. The recomputed trace is kept in one process-wide slot (at most one trace of gigabytes in memory, keyed by trace root).
* **What a lean prover serves over the network**: only its result (the last operation), which is all the client (`infer-result`) reads. `GetInferSpan` for any other operation is
  refused for a lean job (`this job keeps only its result`): the request is unauthenticated, and a whole program recomputed for each one would be a way to occupy the card. Disputes,
  which are bound to stakes, do recompute. This is a behaviour change for a job computed by a lean worker; nothing on the chain changes.
* **Fallbacks**: not on the card, tensors do not all fit in card memory (streaming mode), a forbidden value, a cheating test node, `VEARL_LEAN=off`, `VEARL_GPU_HASH=off`,
  `VEARL_RESIDENT=off`: the full run of 3.3 as before. Generation jobs are not lean (each step needs the previous trace for the prefix rows).
* **Memory**: host RAM for a one-pass job drops from the whole trace (4 GB at 512 tokens for a 4B model, 28 GB for ESMC at 1,024 residues) to the output; the card needs the
  whole trace at once (it already did).
* **Tests** (`tests/infer_gpu.rs`): a lean prover has the same root as the full one and the same result span and evidence bytes (`a_lean_run_has_the_trace_of_the_full_run_...`);
  a lean prover beats a cheater at the first, a middle and the last operation, from both sides of the dispute (`a_lean_prover_wins_against_a_cheater_...`); a lean prover whose
  roots are not reproducible answers nothing (`a_lean_prover_that_cannot_reproduce_its_roots_...`); the suite checks the lean root of every case against `bench_expected.json`.

Measured on the A10 (P50 of 5-10 runs, trace root identical to the full run in every case, 0 regressions):

| model / tokens | full run (s) | lean run (s) | speed-up | energy per run (J) full -> lean | values copied to host |
|---|---|---|---|---|---|
| Qwen3-0.6B / 128 | 0.0257 | 0.0095 | x2.7 | 2.5 -> 1.2 | 129 M -> 0.13 M |
| Qwen3-0.6B / 512 | 0.1318 | 0.0423 | x3.1 | 13.5 -> 5.2 | 690 M -> 0.52 M |
| Qwen3-Embedding-4B / 16 | 0.0238 | 0.0163 | x1.5 | 1.8 -> 1.3 | 44 M -> 0.04 M |
| Qwen3-Embedding-4B / 128 | 0.0784 | 0.0383 | x2.0 | 5.8 -> 3.1 | 387 M -> 0.33 M |
| Qwen3-Embedding-4B / 512 | 0.4484 | 0.1566 | x2.9 | 43.8 -> 17.4 | 2,002 M -> 1.3 M |
| Qwen3-4B / 512 | 0.4486 | 0.1570 | x2.9 | 45.6 -> 17.4 | 2,002 M -> 0.15 M |
| Prover-4B / 128 | 0.0820 | 0.0396 | x2.1 | 6.7 -> 3.0 | 387 M -> 0.15 M |
| ESMC-6B / 100 | 0.1522 | 0.0756 | x2.0 | 26.3 -> 7.0 | 765 M -> 0.26 M |
| ESMC-6B / 300 | 0.5541 | 0.1887 | x2.9 | 57.8 -> 19.9 | 2,678 M -> 0.77 M |

Cost of a dispute for a lean worker (`vearl-infermodel lean-evidence`, Embedding-4B 512 tokens / ESMC 300 residues / Qwen3-0.6B 128): the first request that needs another tensor
costs 0.58 s / 0.74 s / 0.05 s (the program again, with its roots compared), the next ones 5-11 ms.

### 3.9 Lean generation: the card keeps the run before (`vearl_i16_r_retire`, `vearl_i16_r_prefix_dd`)

With 3.8 a generation still copied each step's trace to host RAM (every tensor the next step reuses, and the attention tensors which grow with the square of the context: 3.7 GB per step
at 900 tokens) and computed every LINEAR product for ALL rows of the sequence, although the rows of the earlier tokens are the ones of the step before. Measured before this change on
Qwen3-4B (P50 step): 26 ms with a 32-token prompt, 89 ms at 256, 200 ms at 512, 760 ms at 900.

Each step of a generation is now a lean run (3.8): the card computes and hashes every tensor and gives back the logits and the roots. The arena of the step stays on the card (a second arena
of the same size, swapped at every step and given some slack so that no `cudaMalloc` of gigabytes happens per step). The next step, whose tokens are exactly the previous ones plus one, copies the
LINEAR outputs of the earlier rows **on the card** (device to device) and computes only the new row of each LINEAR product (the weights are read once for one row instead of 512). Every other
operation is still computed in full on the card (they are cheap, and the attention tensors change layout with the length).

* **Why the old rows are the right ones**: the program is causal (every `Softmax` has `causal`, checked by `is_causal`), so the rows of the first `n-1` tokens depend only on the first `n-1` tokens; the
  saved run is used only if its token list is exactly `tokens[..n-1]` (self-validating, no id to trust). This is the same property that `same_prefix` relied on for the host copy; the roots
  prove it on every test and in the suite (the root of a generation is identical with `VEARL_LEAN=off`, with `VEARL_RESIDENT=off` and on the CPU).
* **Memory**: the card holds two arenas during a generation (4 GB each at 512 tokens for a 4B model) next to the weights; if they do not fit (900 tokens on a 24 GB card), the saved run is dropped and the
  step is a lean run without the device copy (0.56 s at 900 tokens instead of 0.76 s). The kept run is released when the generation ends (`Accel::release`, called from a guard, also on error), so a
  miner or another job sharing the card gets its memory back.
* **Only generations keep a run**: a one-pass lean job (3.8) does not (`retain` is false): nothing stays on the card after it, so a miner sharing the card is not starved between jobs.
* **Other jobs**: a job that interleaves steps with another one on the same card finds a saved run that is not its own, drops it and computes its rows (the old behaviour), so jobs do not mix.
* **Dispute**: a generation job commits only to its step roots; a dispute recomputes the step it reaches with the full path (`step_prover`), as before. The last step's trace of a lean generation is
  recomputed and checked against its roots if somebody needs it (3.8).

Measured on the A10 (suite, trace/generation roots identical, 0 regressions):

| Qwen3-4B generation | before 3.9 | after 3.9 |
|---|---|---|
| prompt 32, step P50 / P95 | 33 ms / 36 ms (30 tokens/s) | **24 ms / 26 ms (41.7 tokens/s)**, 2.2 J per token (was 3.4) |
| prompt 256 | 89 ms | **47 ms** (21 tokens/s) |
| prompt 512 | 200 ms | **94 ms** (10.6 tokens/s) |
| prompt 900 | 760 ms | 560 ms (two arenas do not fit: lean without the device copy) |
| 2 processes at once (48 steps) | 35 tokens/s total | **46 tokens/s** (two runs: 46.4, 45.9) |
| 3 processes at once | 28-44 and unstable (memory full) | **50 and 70 tokens/s** (two runs of the suite; the window of overlap is short and varies), 18 GB used |

Tests: `a_generation_that_keeps_the_trace_on_the_card_is_the_cpu_generation_at_any_length` (prompts of 1 to 20 tokens, 3 model shapes, roots and tokens equal to the CPU's) and the
check that the device copy was really used (`dev_prefix_runs`) in `a_generation_on_the_resident_card_gives_the_root_of_the_cpu` and in `tests/infer_gen_gpu.rs`, where a lean generation wins the dispute
against cheaters at six (step, operation) places from both sides and against a wrong token. `VEARL_DEV_PREFIX=off` and `VEARL_LEAN=off` bring the earlier paths back.

### 3.10 Second card: RTX 4070 SUPER (Ada sm_89, 12 GB, driver 621, CUDA 13.4, Windows 10, desktop GPU shared with the display)

Same suite, same code, Windows build (`VEARL_CUDA_ARCH=89`, MSVC). One portability fix was needed for MSVC: `tune()` returned a `std::pair` from inside an `extern "C"` block
(error C2526); it is now in an `extern "C++"` block (no change of arithmetic; re-checked on the A10, roots and times unchanged).
**Every trace root and every generation root equals the A10's and `bench_expected.json`: `regressions: 0`**, the dispute on Qwen3-0.6B is the same (loser B, 21 rounds, 12,052 bytes).
Raw results: `results-4070SUPER-2026-12-21.json` (+ `-q06.json`). Measured once, this machine was otherwise idle.

| Case (P50) | A10 | RTX 4070 SUPER |
|---|---|---|
| q06 128 tokens, lean | 9.5 ms | 10.1 ms |
| q06 512 tokens, lean | 42 ms | 66 ms |
| q4b 128 tokens, lean | 38 ms | 34 ms |
| q4b 512 tokens, full / lean | 448 / 157 ms | 539 / 206 ms |
| lm4b 512 tokens, lean | 157 ms | 205 ms |
| prover4b 128 tokens, lean | 40 ms | 35 ms |
| esmc 100 residues, full / lean | 152 / 76 ms | 232 / 98 ms |
| esmc 300 residues, lean | 189 ms | **1,175 ms (does not fit: see below)** |
| generation lm4b, short prompt (step) | 24 ms (41.7 tok/s) | 35 ms (28.6 tok/s) |
| generation prover4b (step) | 24 ms | 34 ms (29.4 tok/s) |
| generation lm4b, prompt 256 (step P50 / P95) | 47 ms | 49 / 93 ms |
| generation lm4b, prompt 512 (step) | 94 ms | 218 ms (4.6 tok/s) |

Reading: on the models that fit, the 4070 SUPER is within 0.9x-1.5x of the A10 (faster on the two 128-token 4B cases, slower where memory traffic dominates: 504 GB/s against 600 GB/s).
The gain from the lean path is the same kind (x2.5-x3 on 4B prefill at 512).
Limits of the 12 GB card, all falling back to a slower correct path (same roots), not errors:
* ESMC-6B at 300 residues: weights 6.4 GB + trace 5.4 GB do not fit, so the lean run and the card hashing are off (1.17 s, 0.25 s of it CPU hashing). 100 residues fits.
* Generation with a 512-token prompt: the two arenas of the retained step do not fit, so each step is a full lean step with no device copy (218 ms instead of 94 ms). 256 tokens: P50 is as expected but P95 is 93 ms, which suggests some steps fell back (not verified).
* Not measured here: concurrency (two 4B models do not fit in 12 GB, not tried), energy per generated token (the nvidia-smi sampling of the generation cases came back empty on this machine; prefill power and energy were recorded), and any card other than these two.

## 4. What the profile says now (the real bottlenecks, after 3.9)

1. Prefill of a long prompt (lean, 512 tokens, 4B model: 0.157 s): the card computes in 0.13 s, hashes in 0.02 s, the host does the rest. The remaining cost is the card itself: the
   LINEAR products (weights read once for 512 rows, about 100 int8 TOPS, as fast as cuBLASLt) and the attention tensors. A generation job still copies the new rows of every step.
2. Generation step (24 ms at a short prompt, 94 ms at 512 tokens): the card; at 512 tokens it is the full recomputation of the cheap row-wise operations, the attention operations over the whole context,
   the hash of the whole trace (2 G values) and the scan for forbidden values at every step. A step that touches only the new row everywhere (device-side K/V, 5 item 2) would be a few ms.
3. Jobs on one node run one after the other on the card (one context, one arena, one stream): the card is used 70 % by a single generation; two jobs of one node lose the saved run of each other (3.9).
4. There is no paged K/V storage: the K and V of the whole prefix are recomputed or re-read at every step on the card (the attention tensors are
   committed in full each step, so their growth with the context is a property of the commitment, not only of the implementation).
5. `MAX_SEQ = 1024` (`inferjob.rs`) and `MAX_LEN = 65,536` (`int16.rs`) bound the context; tensors are bounded by `MAX_TENSOR = 2^28` values.

## 5. Roadmap, ranked

Each item states the effect on consensus. "Consensus-neutral" = results bit for bit unchanged, so no migration.

| # | Item | Impact | Complexity | Crypto risk | Consensus |
|---|---|---|---|---|---|
| 1 | GPU-resident program (DONE for the operations listed in 3.3; measured x3.9 on a verified generation step, x5 on a 512-token run); `Embed`, `MatMulT`, `Input` not yet | very high | high | none (bit-exact tests pass) | neutral |
| 2 | Device-side K/V for generation (no re-upload of the prefix), then paged K/V; the generation counterpart of the lean run of 3.8 | high for long context | medium | none (same committed tensors) | neutral |
| 3 | Merkle hashing of the trace on the GPU (DONE, 3.7: BLAKE3 + tree on the card, one root per tensor back; -32 % on a 512-token prefill) | medium for prefill | medium | the hash function and the tree stay the same: testable against the CPU | neutral |
| 4 | Softmax (DONE, 3.6) / DOT kernels tiled like LINEAR; weight-streaming LINEAR for M <= 64 (about 5 ms of a 38 ms step) | small | medium | none | neutral |
| 5 | CUDA graphs + streams for the per-step sequence (launch overhead of ~700 small launches) | medium | low-medium | none | neutral |
| 6 | Raise `MAX_SEQ` (needs item 2), larger models (needs weights streaming / model packs, docs `model-packs`) | enables 7B-32B and 32k context | high | consensus constants change | **changes consensus: needs a documented migration and an isolated devnet** |
| 7 | INT4 / FP8 / BF16 and FlashAttention-style fused attention | speed | high | breaks the exact-integer commitment: only as a NEW operation kind with its own spec, never silently | **changes consensus** |
| 8 | Speculative decoding with verification | tokens/s | high | the verified trace must stay the one of the target model | **changes protocol** |
| 9 | Proof aggregation / batch verification | verification cost | high | each new assumption must be written down | **changes consensus** |

Items 1-5 do not touch the protocol; they are the next implementation steps. Items 6-9 are research with a design document first; the long-context one (items 2 and 6)
is written up in `27-long-context-design.md` (fused attention as one committed operation, streaming commitment of the trace, limits, test and devnet process).

## 6. Security notes for this work

* No verification count or security parameter was reduced; the dispute game and the re-execution rule (two executors agreeing is not a proof
  in itself, the commitments and the judge are) are untouched.
* Every kernel change is accepted only if (a) it matches the previous kernel and a CPU reference bit for bit on extreme inputs, (b) the repository
  tests pass, (c) the trace roots of the real models are unchanged.
* The tuner times launches on the live card but never changes arithmetic; the same inputs give the same outputs for every tile shape.
* Hashing and keeping the trace on the card (3.7, 3.8) adds no new party and no new message: the commitments are the same bytes. What changes is the failure mode of a faulty card or a
  non-deterministic recomputation: it can only make the executor fail to answer its own commitment, which loses a dispute; it cannot win one. `GetInferSpan` of a lean job serves the
  result only (DoS bound, 3.8).
* Nothing in this document is deployed to the public network.

## 7. Reproducing the numbers

* **Suite**: `python3 tools/perf/bench_suite.py --bin target/release/vearl-infermodel --models DIR [--only lm4b] [--concurrency 2,3] [--json out.json]`
  (see 3.5); the recorded roots are in `tools/perf/bench_expected.json`, the results of this work in `tools/perf/results-A10-2026-12-21.json` and
  `results-generation-A10-2026-12-21.json`. `--record` rewrites the roots (only for an arithmetic change that is documented).

* Kernel benchmark: `bench_i16.cu` (cuBLASLt comparison) and `diff_i16.cu` (bit-exactness), in `tools/perf`; build with
  `nvcc -O3 -arch=sm_86 -ccbin g++-13 -DKERNEL_FILE="\"vearl-core/gpu/vearl_int16.cu\"" bench_i16.cu -lcublasLt`.
* End to end: `vearl-infermodel run MODEL TOKENS` and `vearl-infermodel generate MODEL PROMPT N`, with `VEARL_INC_DEBUG=1` for the per-operation
  and per-step profile. Compare roots between builds before comparing times.

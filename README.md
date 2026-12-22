<p align="center"><img src="brand/vearl-testnet2-banner.jpg" alt="Vearl Testnet 2: every answer proven" width="720"></p>

# Vearl

**Verified compute. Every answer proven.**

Vearl is a proof-of-useful-work blockchain for GPUs. Blocks are mined with matrix products, the computation AI models are made of. Miners
can also take the jobs that clients post on the chain (AI models, rendering, linear algebra): they run them in exact integer arithmetic
and are paid only once the result has been checked or its challenge window has closed. When there is no job, mining only secures the
chain. On the testnets, jobs are paid in test tokens that have no value.

[![CI](https://github.com/vearl-verified-compute/vearl/actions/workflows/ci.yml/badge.svg)](https://github.com/vearl-verified-compute/vearl/actions/workflows/ci.yml)
[Website](https://vearl.org) · [Discord](https://discord.com/invite/8UxEtX9mE4) · [X](https://x.com/vearl_org) · [Releases](https://github.com/vearl-verified-compute/vearl/releases) · [Security policy](SECURITY.md)

> **Testnet 2 starts on Tuesday 12 January 2027 at 14:00 UTC.**
> Testnet software: not audited, its tokens have no value, and the network can be reset. Do not put real funds on it.

## Testnet 2

Testnet 1 ran in autumn 2026 and is closed. Testnet 2 is a new chain with a new job market built around four AI models of four to six
billion parameters:

| model | what it does |
|---|---|
| Qwen3-Embedding-4B | turns text into numbers that capture its meaning: search, matching, clustering |
| Qwen3-4B | writes and answers: one reply is one job, every token is committed to |
| Pythagoras-Prover-4B | proves theorems in Lean 4 |
| ESMC-6B | reads protein sequences |

Each model runs in integer arithmetic only, so two machines never differ by a rounding error: they get the same bits or one of them is
wrong.

**How a result is proven**

1. A client locks an escrow and posts a job.
2. Two executors compute it separately, without seeing each other's work, and each commits to every step.
3. If they agree, the result stands after a challenge window and the executors are paid.
4. If they disagree, a bisection game narrows the disagreement down to one value in 43 to 51 short moves, both sides counted (9 to 22 KB
   exchanged, measured on Qwen3-4B). The chain recomputes that single value, knows who lied, and takes the liar's deposit.

Anyone can recompute a result and challenge it, so a wrong answer cannot be hidden behind a faster machine. The GPU is where the work
is done; a CPU can verify a result but is far too slow to earn from it.

The design, with each claim labelled as implemented, measured, simulated or still open, is in the
[Testnet 2 whitepaper](docs/whitepaper-testnet2.md). Two design notes go deeper: 16-bit integer operations
([docs/23](docs/23-int16-arithmetic.md)) and large-model verification by blind re-execution ([docs/24](docs/24-large-model-verification.md)).

An answer is one growing proof, computed with a key-value cache on the card, for up to 32,768 tokens of prompt and answer
([docs/28](docs/28-program-version-2.md), with measures against ordinary inference engines).

Testnet 2 also brings a GPU path for executors, a chain identifier in every signed transaction (so a transaction can never be replayed on
another network) and a full round of security fixes.

**Where the code is.** This repository holds the Testnet 2 code: the 16-bit integer operations (`vearl-core/src/int16.rs`), the
verified-inference engine (`infer.rs`, `inferjob.rs`, `inferworker.rs`), the GPU executor (`vearl-core/gpu/vearl_int16.cu`,
`int16gpu.rs`), the model exporters and simulations (`vearl-core/tools/`), the benchmark suite (`vearl-core/tools/perf/`) and the website
of Testnet 2 (`site-t2/`), an inference API with its clients (`gateway/`, `sdk/`), on top of the Testnet 1 code base (consensus, the compute market, the miner, the node and the wallet). The
model weight files are too big to be stored here: they are published at launch, with the miner build and the download manifest.

## How the chain works

- **The work.** Each block is won by a lottery over int8 tile products (NoisyGEMM-T, `docs/02` and `docs/07`). A tile is checked by
  recomputing it, a whole product by a Merkle opening and a Freivalds test, a wrong entry by a fraud proof of one cell.
- **The market.** A client locks an escrow and posts a job, a worker claims it and publishes the result with a bond, and anyone can prove
  a mistake and take the bond. Data availability is enforced on chain (`docs/07`, `docs/10`).
- **Verifiable AI.** Quantized networks are written as programs of verifiable operations, run on the chain, and checked bit for bit against
  an independent engine (`docs/11`, `docs/12`).
- **Two implementations.** The consensus is also implemented independently in Python (`vearl-core/tools/`) and both are checked against
  frozen test vectors (`docs/09`).

Claims in the documents are labelled `[PROVEN]`, `[HYPOTHESIS]`, `[RESEARCH]` or `[AUDIT ACTION]`. Nothing here claims "no possible attack",
"anonymity" or "ASIC resistance".

## Run a miner or a node

Ready-to-run Windows and Linux builds (miner, node, wallet, command-line tools) are attached to each
[release](https://github.com/vearl-verified-compute/vearl/releases) with their SHA-256 checksums. Vearl is built for **NVIDIA GPUs of the
Ampere generation or newer** (RTX 30 series and later, A10, A100, H100) with the current NVIDIA driver.

`vearl-miner` is the one program a miner opens: it creates a wallet, joins the network and mines with the whole GPU. An optional add-on
lets the same GPU also mine Quantus (QTC); it is off unless you install it and say yes (`docs/15` section 4 bis, `docs/17`). Running a
network from scratch (genesis, seed node, faucet, explorer) is in `docs/06`, pools are in `docs/16`.

## Build and test

```bash
cd vearl-core
cargo build --release                       # CPU build (add --features gpu with the CUDA toolkit installed: docs/15)
cargo test --release                        # protocol, market, network, fuzzing and the frozen vectors
cargo test --release --features gpu         # adds the GPU executor tests (an NVIDIA card and the CUDA toolkit)
cargo run --release --bin devnet            # a complete local demonstration (nodes, market, fraud proof)
```

More demos (inference, rendering, linear algebra, endurance, chain split and merge) are in `docs/18-demos-and-models.md`.

## Repository layout

| path | content |
|---|---|
| `vearl-core/src/` | the Rust implementation: consensus (`work`, `chain`, `state`), verifiable compute (`mlp`, `tiled`, `prog`, `l2`, `render2`, `render3`), network (`net`, `secure`, `api`, `pool`), wallet, miner |
| `vearl-core/src/bin/` | the programs: `node`, `vearl-miner`, `vearl-cli`, `vearl-wallet`, `vearl-genesis`, `vearl-faucet`, `vearl-pool`, `vearl-poolminer` and the test-vector generators |
| `vearl-wallet-gui/` | Vearl Wallet: the wallet with a window (Windows, Linux), same wallet files as `vearl-wallet` |
| `vearl-core/gpu/` | CUDA kernels (tensor cores, batched mining, rendering), bit for bit identical to the CPU code |
| `vearl-core/tests/` | integration tests and the frozen consensus vectors in `tests/vectors/` |
| `vearl-core/tools/` | independent Python implementations, model quantization and training scripts, demos |
| `vearl-core/models/` | small demonstration models (see its README) |
| `docs/` | specification, design, threat model, economics and guides |
| `site/` | the website of Testnet 1, the explorer, the job page and the faucet page |
| `site-t2/` | the website of Testnet 2: the four models, the protocol, the whitepaper |
| `deploy/` | install scripts, systemd units, nginx configuration, release packaging, job gateway, monitoring |
| `brand/` | logo, mark and banners |

## Documentation

| document | content |
|---|---|
| `docs/00`, `docs/01` | the candidate architecture and the state of the art |
| `docs/whitepaper-testnet2.md` | **Testnet 2 whitepaper**: re-execution, exact integer models, the four models, the GPU path, economics, limits |
| `docs/23`, `docs/24` | Testnet 2 design notes: 16-bit integer operations; verifying large models by blind re-execution |
| `docs/26`, `docs/27` | Testnet 2 performance: audit, results measured on two GPUs, roadmap; design of longer contexts |
| `docs/02` | **design v1**: work, market, security, roadmap, GPU performance |
| `docs/03` | attack analysis of the work (a low-rank flaw was found and fixed) |
| `docs/04`, `docs/05` | economics and difficulty retargeting; compute types and what is verifiable |
| `docs/06` | running a network: deployment, wallet, faucet, launch checklist |
| `docs/07` | **normative specification**: work layer, chain, market, byte by byte, frozen vectors |
| `docs/08` | peer-to-peer network specification and chain selection |
| `docs/09` | **threat model and audit file**: covered, partial and open items with reproducible evidence |
| `docs/10` | level 2 jobs: Monte Carlo and 3D rendering, audits by sampling |
| `docs/11`, `docs/12` | measured verifiable inference; embeddings, serial inference and large linear algebra |
| `docs/13`, `docs/14` | consensus (reorganizations, ASERT, attack simulations); chain cryptography and light clients |
| `docs/15`, `docs/16`, `docs/17` | miner guide; pool protocol; protection of the development fee of the optional add-on |
| `docs/18` | demos, models and tools |
| `docs/19` | contributors program of Testnet 1: how contributions are counted (a plan, not a promise) |
| `docs/20`, `docs/21`, `docs/22` | the wallet window; relay for miners behind a router; signed miner updates |
| `docs/28`, `docs/29` | program version 2, the format of the models of Testnet 2 (long contexts, one trace per answer); inference API and its receipts |
| `docs/30`, `docs/31` | verification methods compared (re-execution, proofs, confidential GPUs); who can read a request |
| `docs/34` | supply chain, keys, incidents |
| `docs/35` | technical roadmap |
| `docs/tokenomics/` | supply and emission tables |

## Security, contributing, license

- Report vulnerabilities privately to security@vearl.org (`SECURITY.md`).
- Contributions are welcome: see `CONTRIBUTING.md` (everything in English, tests with every change, consensus changes need a discussion first).
- License: Apache License 2.0 (`LICENSE`, `NOTICE`). Third-party models, data and assets keep their own terms: `THIRD-PARTY-NOTICES.md`.
- Vearl is a separate project with its own code. Testnet tokens have no value and nothing here is investment advice.

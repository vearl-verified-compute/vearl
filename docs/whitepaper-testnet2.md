# Vearl Testnet 2 whitepaper

*Useful work, checked by strangers.* Draft 0.3, 22 December 2026.

Testnet 2 starts on Tuesday 12 January 2027 at 14:00 UTC. This paper describes its design and says, claim by claim, how much evidence
stands behind it. The code it describes is published step by step in this repository; the same paper is on [vearl.org](https://vearl.org).
The shorter design notes it builds on are [docs/23](23-int16-arithmetic.md) (16-bit integer operations) and
[docs/24](24-large-model-verification.md) (large-model verification by blind re-execution).

## Contents

1. [Abstract](#abstract)
2. [Why re-execute](#why-re-execute)
3. [System overview](#system-overview)
4. [The proof of work](#the-proof-of-work)
5. [Chain consensus](#chain-consensus)
6. [Exact integer models](#exact-integer-models)
7. [Verification by re-execution](#verification-by-re-execution)
8. [Writing text in one job](#writing-text-in-one-job)
9. [The four models](#the-four-models)
10. [The GPU path](#the-gpu-path)
11. [The compute market](#the-compute-market)
12. [Economics](#economics)
13. [Cryptography and network](#cryptography-and-network)
14. [Security analysis](#security-analysis)
15. [Implementation and evidence](#implementation-and-evidence)
16. [Limitations](#limitations)
17. [Status and roadmap](#status-and-roadmap)

Appendices: [Parameters](#parameters) · [Sources cited](#sources-cited)

## Abstract

Vearl is a proof-of-work blockchain whose work can be a paying client's computation. Miners multiply integer matrices on GPUs; every 16 × 16 tile of a noised product is a lottery ticket, and a ticket under the target is a block. Testnet 1 proved the idea on small models, where the chain could check every result itself.

**Testnet 2 raises the size of the models by a factor of about a thousand.** Four open models of four to six billion parameters run as verified jobs: an embedding model, a chat model, a Lean 4 theorem prover and a protein language model. One answer is hundreds of billions of multiply-adds, far too much for a chain to redo, so the guarantee changes. Executors compute each job twice, independently and in secret; if they agree, the answer stands; if they disagree, the chain walks down the computation with the two sides until it reaches one single number, recomputes it, and knows who lied.

This only works because every model runs in **exact integer arithmetic**: two honest machines, CPU or GPU, produce the same bits, so a difference is always a lie or a fault, never rounding.

**4 open models, 4 to 6 billion parameters · about 50 moves to find one wrong value · up to 22 KB of evidence for a whole dispute · 0 bits of difference between two GPUs and a CPU**

> **Status.** Vearl is a testnet. The code has not been reviewed by a third party, and several security arguments in this paper are empirical or simulated, not proven. Testnet tokens have no value, are not for sale and are not an investment. Nothing here is financial advice.

**Author.** Clovis Anicet, founder of Vearl. Vearl is a separate project with its own code and is not an official project of any other network. Contact: contact@vearl.org.

### How to read this paper

Claims carry a label that says how strong the evidence is.

| Label | Meaning |
| --- | --- |
| `[IMPLEMENTED]` | In the reference node and covered by tests. |
| `[MEASURED]` | Run on real hardware, numbers reported. |
| `[SIMULATED]` | Result of a reproducible model, not a proof. |
| `[HYPOTHESIS]` | Assumed, not demonstrated. |
| `[OPEN]` | Not solved. |
| `[LITERATURE]` | Established result from published work. |

Vearl is the name of the project and of its reference implementation. The testnet unit is the VRL, divisible into 10<sup>8</sup> base units.

## Why re-execute

### The cost of hashing, and the two problems of useful work

Proof of work secures a ledger by making block production expensive. In Bitcoin the expense is SHA-256 hashing, and it has no use outside the block. Replacing hashing with computation that somebody wants is an old idea, and it meets two hard problems.

**Verification must be cheap.** Every node must be able to check that a block holds valid work, and a client must be able to check its own result, without redoing the computation. Matrix multiplication is one of the few heavy workloads where a probabilistic check costs a small fraction of the work `[LITERATURE]`. **Usefulness cannot be proven.** A protocol can check that a product was computed correctly, not that anybody wanted it. Vearl therefore claims only **fee-bound useful work**: a result counts as useful when a client paid, and burned a share of the payment, for that exact computation.

### What Testnet 1 could do, and where it stopped

In Testnet 1 the work was a noised matrix product, and a client checked a result with a Freivalds test, which costs about *n*<sup>2</sup> operations instead of *n*<sup>3</sup>. One wrong value could be proven on chain with a proof of about a kilobyte. Programs of up to 240 operations ran as verified jobs, and jobs chained, which reached models of about 0.6 billion parameters (ten chained jobs for one embedding). It was enough to verify a vision transformer, a 110-million-parameter text encoder and a small story-writing model, each bit for bit against an independent engine `[MEASURED]`.

It did not reach the models people actually use. A four-billion-parameter model has hundreds of operations on tensors of tens of millions of numbers. Checking each product by Freivalds would move about 8 GB and take about an hour per pass (a design estimate, `[HYPOTHESIS]`), while re-executing is cheaper and simpler once the arithmetic is exact.

### The Testnet 2 answer

The security argument becomes **exact determinism plus a judge that can decide one tiny operation**, not statistics on a sample of products. Three design goals follow.

- **Verified and verifiable.** No result is paid on trust and there is no optimistic mode. Any third party holding the model can reproduce a result bit for bit.
- **Security with an empty market.** Every valid block earns the same base reward whatever the work class, so the chain is as secure with no clients as with many.
- **A small, auditable surface.** Standard cryptographic primitives only, a byte-level specification, and independent implementations of the judge.

The noisy matrix-multiplication proof of work builds on Komargodski, Schen and Weinstein `[LITERATURE]` [1], who show how low-rank noise from a public seed turns an arbitrary product into a lottery at almost no overhead. Vearl keeps that idea and changes who owns the inputs: they come from escrowed jobs, not from the miner. Pass [3] studies the economics of useful proof of work; the separation here between security (block reward) and usefulness (client fees) follows that reading.

## System overview

### Participants

| Role | What it does |
| --- | --- |
| Client | Posts a job: a model id, an input and an escrow. Reads the answer and, for embedding models, finishes it with a short public step. |
| Executor | A worker that holds a model and has posted a bond. Computes jobs it is drawn for, commits to the result, reveals it, and answers disputes. |
| Miner | Any node that produces blocks. An executor is a miner that also serves models. With no client demand, miners work on matrices derived from the protocol. |
| Validator | Every full node. Recomputes one tile per block, applies transactions, and enforces every rule in this paper. |
| Watcher / challenger | Anyone who holds a model. Recomputes agreed jobs and opens a dispute against a wrong one, earning half of the cheater's stake. |
| Light client | Checks headers, the proof of work and account balances without the full state. |

### Two kinds of work, one chain

Every block declares the class of work it contains. The class decides which matrices the validator recomputes against: **native** work (matrices derived from the epoch number, mineable by anyone), or the matrices of a client job, a tiled product or a tensor program (mineable only by the worker of that job). Because the base reward is identical for every class, the market can be empty and the chain is exactly as secure as it would be without it. The useful classes add a rebate that can never exceed what the client burned at creation.

Testnet 2 adds a new kind of job on top: **inference jobs** on large models, described from section 07. They are ordinary transactions in the ordinary chain, with their own state machine, and the executors earn the escrow of the job in addition to the block rewards their GPUs win.

### A job at a glance

#### Submit

The client posts the model id, the input and an escrow. 10 % is burned.

#### Draw

Two blocks later, the chain draws the executors, weighted by their stake.

#### Commit and reveal

Each drawn executor computes alone, commits to a hash, then reveals.

#### Agreement

Identical results: the answer is agreed by independent executions and can be used.

#### Window

Five minutes in which anyone holding the model can challenge.

#### Settle

No dispute: the executors are paid and the bonds are released.

## The proof of work

The mining work is the one specified in the Testnet 1 paper. It is summarised here because everything else rests on it.

### Noised product and tickets

Work is defined over two *n* × *n* matrices *A* and *B* of signed 8-bit integers, committed by Merkle roots over rows and columns. A per-attempt seed σ is derived from the parent block, the miner, the work class, an extra nonce, the transaction root and the timestamp. From σ, four small matrices with entries in {−1, 0, 1} give a low-rank noise (rank *r* ≤ 63, so noised entries still fit in 8 bits):

```
A′ = A + EL·ER      B′ = B + FL·FR      C′ = A′ · B′   (exact int32)
```

Each 16 × 16 tile of *C′* is one attempt. The inner dimension is summed in chunks; after each chunk the 256 accumulators are folded into a 64-word state by XOR with a rotation, and the final state is hashed once with BLAKE3. The attempt wins if the first 8 bytes of the hash, read big-endian, are below the target. Folding is what lets a GPU mine at tensor-core speed: hashing every partial sum would cost more than the multiplication.

The seed commits to the miner and to the transactions, so changing the beneficiary or the transactions invalidates the work `[IMPLEMENTED]`. The noise is removed afterwards in *O*(*n*<sup>2</sup>*r*) operations, which recovers the exact product *A·B* the client asked for.

### Cheap verification

A block carries a proof: the 16 rows of *A* and 16 columns of *B* that the winning tile needs, with Merkle paths to the committed roots. A validator checks the paths, re-derives the noise, recomputes that one tile and compares the hash: *O*(16<sup>2</sup>·*n*) instead of *O*(*n*<sup>3</sup>). A proof is about 6 KiB at *n* = 128 `[MEASURED]`.

### A flaw we found, and the rule that closes it

A client that is also the worker can commit matrices of very low rank, in the extreme all zeros. Partial sums of such a product are much cheaper, so each attempt costs less than honest work and the attacker gets more tickets per unit of energy. We implemented the attack and its jackpots are bit-identical to honest ones: with rank 16 and a folding interval of 256 an attempt cost 0.06 times the honest computation `[MEASURED]`. The gain is about *fold\_k* / *r*, so it vanishes when the folding interval does not exceed the noise rank. A genesis block is rejected unless *fold\_k* ≤ 1.05 × rank `[IMPLEMENTED]`.

> **Still open.** The folding step has no formal security analysis: it is the most original and least tested component, and the first place an auditor should look. Structured inputs other than low rank (Toeplitz, circulant, block-sparse) have not been analysed either `[OPEN]`.

On an NVIDIA A10, our CUDA kernel reaches 68 to 79 million attempts per second at *n* = 128 to 512, with about 9 % overhead against the plain product of the same kernel. That kernel is itself about 2.3 times slower than cuBLAS on the same card `[MEASURED]`.

## Chain consensus

### Accounts and blocks

The ledger is account based: an account is a 32-byte public key with a balance and a nonce. A transaction carries the sender, a sequential nonce, a fee and a typed body, and is signed over its canonical encoding. **The chain identifier is part of every signature**, so a transaction signed for one network is invalid on another. Fees go to the miner of the including block. A block with one invalid transaction is invalid as a whole, and holds at most 256 transactions and 4 MiB.

The header holds the version, height, parent hash, timestamp (strictly greater than the parent's), the miner key, the work class and extra nonce, the winning tile and its jackpot, the transaction root, the target, the roots of the matrices worked on, and the root of all live accounts after the block, so a balance can be proven to a light client.

### Fork choice and difficulty

The canonical chain is the valid chain with the greatest cumulative work, where a block is worth 2<sup>64</sup> / (target + 1). A challenger replaces the current chain only with strictly more work. The target follows **ASERT** `[LITERATURE]` [8], an exponential rule anchored to an ideal schedule:

```
target = anchor_target · 2^((Δt − T·(Δh + 1)) / halflife)      T = 10 s,  halflife = 900 s
```

Testnet 2 blocks come every **10 seconds** (30 in the first drafts of Testnet 1). Because the target depends only on how far real time has drifted from the schedule, there is no sliding window for an intermittent miner to game. We measured by simulation that an on/off miner slows a LWMA rule by 23 % and an ASERT rule by 0.1 % `[SIMULATED]`, and checked our implementation against the 29 official reference vectors and against an independent Python implementation on 50,000 random inputs `[MEASURED]`.

### Reorganisations

A node keeps full-state snapshots every 48 blocks and can rewind to any height by replaying at most 47 blocks. On a fork it finds the common ancestor, downloads only the diverging branch (one fork sync at a time, at most 8,192 blocks) and reorganises atomically: if anything is invalid, the original chain is restored exactly. After a reorganisation, the transactions of the abandoned blocks return to the queue in nonce order, together with the pending ones. An optional deep-reorganisation brake, modelled on ECIP-1100 [9], is off by default: liveness matters more on a young network.

### Monetary invariant

After every block the node checks that the sum of balances, open escrows, stakes and bonds, and everything ever burned equals the genesis allocation plus everything ever minted. It is verified in tests, in fuzzing and in the independent implementations `[IMPLEMENTED]`, and after every step of every inference test.

### What consensus does not provide

- **No finality.** Reorganisations are braked, not impossible.
- **No protection against selfish mining.** Our simulation puts the profitable threshold near one third of the hash power, as in any Nakamoto chain [11] `[OPEN]`.
- **No protection against a majority of the work**, and a small security budget at launch (section 12).

## Exact integer models

### Why a new number format

Testnet 1 computed with 8-bit activations. A 0.6-billion-parameter model reached a cosine of only 0.77 with its floating-point original in that format, despite many model-specific tricks. With **8-bit weights and 16-bit activations**, one scale per output row of every matrix, the same family of models reaches 0.996 to 0.998 with none of them `[MEASURED]`.

### The operations

An activation is an int16 in [−32767, 32767], a weight an int8 in [−127, 127]. A real scale ratio is written *m*·2<sup>−*s*</sup>, with *m* and *s* integers computed once, off chain, and part of the model. No floating point takes part in any result. A model is a list of operations from a small closed set:

| Operation | What it does |
| --- | --- |
| Linear | weights × activations, one dot product per output, scaled by its row multiplier and shift, then saturated. |
| MatMul, Scores, Context | activation × activation products, including grouped-head attention. |
| RmsNorm | exact integer square root over a group of features. |
| Rope | rotary position encoding with integer cos and sin tables. |
| Softmax | integer, from a fixed exponential table, causal or bidirectional. |
| Attention | Scores, Softmax and Context in one operation: only its output is committed. The models of Testnet 2 use it. |
| Tail | keeps the last rows, so what follows is computed only for the tokens that are generated. |
| Lut, Mul, Add, Bias | table lookups (SiLU and others), products, saturating sums. |

Every operation has the property that **one output value can be recomputed from a small number of inputs**: a cell of a linear layer is one dot product of at most 10,000 terms, and the largest judged object is one softmax row or one normalisation group. That is what a judge needs.

### Same bits everywhere

Matrix products are cut into bytes and into runs of at most 1,024 terms, so every partial sum of the GPU's 32-bit units is an integer below 2<sup>24</sup>, hence exact in any order of summation. The CPU reference, a numpy engine and the GPU give identical integers on whole models `[MEASURED]`, and two implementations of the judge (Python and Rust) agree on frozen vectors `[IMPLEMENTED]`.

### From a float model to an integer model

Once, off chain, in floating point: the gains of the normalisations are folded into the matrices that follow them, the residual stream is rotated by a fixed orthogonal matrix (both exact), every matrix is rounded to int8 with one scale per row, and activation scales are taken from calibration texts. The result is the integer model: matrices, multipliers and shifts, gains, one table per layer, the position tables and the embedding table. The client turns the verified integer state into the usual unit vector with a short public step (final norm and unrotation).

Exactness is not accuracy. An integer copy is close to its original, never identical, and we publish the measured distance for every model (section 09). A model whose activations have huge outliers can fail outright: a simulated 8-bit trial on a 124-million-parameter language model, with no training, gave a perplexity of 1,345 against 99.

## Verification by re-execution

### Objects

**Model.** `model_id = H("vearl/model/v1", arch_hash, weights_root)`. The architecture is the list of operations (649 to 1,841 entries), stored on chain. The weights are a Merkle root over the int8 rows and their multipliers: about 4 GB that are **not** on chain, distributed as content-addressed packs, which anyone can check against the root. In Testnet 2 the four models are fixed in the genesis; open registration comes after, because the chain cannot tell a bad model from a good one.

**Holders.** A worker declares the models it holds with a bond. It runs conformance vectors first and refuses to declare a model it does not reproduce. Not answering a drawn job costs part of the bond.

**The trace.** Executing a model produces one output tensor per operation (about 20 per layer). Each tensor is a Merkle tree over chunks of 1,024 int16 values; the **trace root** is the Merkle root over the tensor roots, in operation order. Only the trace root and the result go on chain. An executor does not have to keep the whole trace: in a dispute it computes again what is asked.

### The normal case

1. **Submit.** Escrow locked; the market's 10 % burn stays.
2. **Draw.** Two blocks after the submission, a seed `H(block_hash(height + 2), job_id)` picks *k* distinct holders weighted by stake (*k* = 2, or 3 for large escrows). Nobody, the client included, knows the draw before that block exists.
3. **Commit.** Each drawn worker computes the whole trace **alone** and posts `H(trace_root ‖ result ‖ salt)`. Commitments stay hidden until all have committed, which stops a lazy worker from copying.
4. **Reveal.** Each posts its root, result and salt; the chain checks them against the commitment.
5. **Agreement.** All roots and results identical: the result is marked **agreed by *k* independent executions** and the client may use it at once.
6. **Challenge window.** About five minutes (30 blocks) in which any holder may dispute.
7. **Settle.** No dispute: executors are paid (price minus fee, split equally) and bonds are released. **Payment never happens before the window closes.**

### Disagreement: bisection down to one operation

If two revealed roots differ, the two workers play against the chain, which stores only hashes and recomputes one operation at the end.

![A dispute narrows a trace of hundreds of operations to one recomputed cell](figures/testnet2-dispute.svg)

*The disagreement is always in the half that differs. Each round halves what is left to look at, so the chain never needs the model, only the hashes and one cell.*

1. **Walk down the trace.** At each round the chain holds a node where the two disagree. Each posts the two children (64 bytes). The chain keeps the half that differs. About ten rounds for a model of 652 operations. Each side has one clock for the whole dispute, like chess players: 180 blocks (half an hour), and never less than 12 blocks for one answer. A side whose clock runs out loses.
2. **Walk down the tensor.** Inside the first operation whose output differs, the same descent over its chunks of 1,024 values.
3. **Open one cell.** The party that is right opens the differing value with Merkle paths, the input rows that cell depends on (against the agreed earlier roots) and the weight row (against the weights root).
4. **Judge.** The chain recomputes that cell with the integer code of section 06. The party whose value is not the recomputed one **loses its stake: half to the winner, half burned**. If both are wrong, both lose.

If the operation is an attention, whose value depends on every earlier token, the two sides first post the partial results of that one value (scores, then weights, then sums) and split again, so the judge never reads a whole row.

On a real model, with one wrong value in Qwen3-4B, a dispute ends in **43 to 51 moves, both sides counted, and 9 to 22 KB in total** `[MEASURED]`. The clock matters: with only a few blocks for each answer, a cheater that also mines could win by leaving one answer out of its blocks. In simulation that wins 80 % of the disputes with 20 % of the mining power; with the clock, none up to 30 %, 0.3 % at 40 % and 17 % at 45 % `[SIMULATED]`. An accusation of a correct trace fails at step 4, because the judge recomputes the same value, so a wrong challenger loses its own challenge bond. The judged object is bounded, and the number of disputes judged per block is limited.

### Public challenge

A holder that recomputed a job and got a different root can open `Challenge` during the window against one of the executors, which the chain picks by the seed, with the same bisection. Reward: half the loser's stake; cost if wrong: its own bond. This covers the case where all *k* drawn workers collude or share a bug. Security needs **one honest holder who bothers to recompute**, which the reward pays for `[HYPOTHESIS]`: it relies on at least one honest, well-equipped watcher per model. The project runs watchers during the testnet.

### Late copies are harmless

Both holders of a model, and both sides of a dispute, send the same step (`Draw`, `Close`, `Settle`, a move), so one copy always loses. A sender's nonces are a sequence, so a late copy could hold back its next `Commit` and cost its stake; we measured 7 failures in 60 runs of the two-executor test. The consensus rule is now that a step another node already made is valid and has **no effect**: the sender pays its fee, nothing else happens. After the change, 0 failures in 60 runs `[MEASURED]`.

## Writing text in one job

A text of *N* tokens used to cost *N* jobs, about 70 seconds each on the chain: a 700-token proof took hours. A **generation job** makes the whole reply one job, with the same blind executions, commit and reveal, dispute and window.

### What an executor commits to

The whole reply is **one growing trace**. The prompt fills the first rows of every operation, and each generated token adds one row to each. An earlier row never changes when a token is added, so an executor keeps the keys and values it already has on its card and computes only the new row, as ordinary inference engines do. The executor reveals a **generation root** over the tokens and the root of that single trace.

### Dispute

- **Same trace, different tokens:** one party's token is not the arg-max of the logits it comes from. The judge takes **the whole row of logits opened against the trace** (about 300 KB for a 150,000-word vocabulary), computes the arg-max and compares. Five moves in all `[MEASURED]`.
- **Different traces:** the ordinary game of the previous section, on the part of the trace that comes from the tokens both sides agree on.
- A claim that is no possible generation (too many tokens, a token outside the vocabulary, a token after the stop token) loses at once.

### Cost, early stop and sampling

Every row is computed and hashed once, so the price is the compute of one pass over the prompt and the reply. The first design of Testnet 2 committed to one whole trace per token and to every attention score: at 900 tokens of context, one token took 0.555 s on an A10. It now takes 0.019 s, for the same tokens `[MEASURED]`.

**Early stop is refunded.** The chain knows only the agreed root, so a job with a stop token settles with a claim of the tokens and the trace root, which must hash to the agreed root. The executors are paid in proportion to the steps actually run, and the rest goes back to the client.

**Sampling** is integer too. Among the *top\_k* (2 to 256) highest logits, each gets a weight that halves every 16 units of raw logit below the best, and the draw is `blake3(job id, step) mod total weight`. The judge recomputes the draw from the opened row exactly, so a wrong token is still decided by one row. The seed is public: a reproducible choice, not a secret one. The context limit is **32,768 tokens** (prompt and answer together); quality was measured up to 16,384.

## The four models

The four models were chosen to be as different as possible, to stress the same machinery in four ways: meaning, writing, formal proof and biology. Each one is released by its authors under an open licence or with their agreement, and Vearl runs integer-quantized copies that credit the originals.

| Model | Kind | Operations | Size on disk | Distance from the float original |
| --- | --- | --- | --- | --- |
| Qwen3-Embedding-4B | Text embedding, 2,560 numbers | 649 | 4.12 GiB | Cosine 0.998. STS-B Spearman 0.8693 against 0.8687. |
| Qwen3-4B | Chat, one new row per token | 652 | 4.48 GiB | Perplexity 16.87 against 17.47. Same next token in 93 % of positions. |
| Pythagoras-Prover-4B | Lean 4 proofs | 652 | 4.48 GiB | Perplexity 4.735 against 4.703. Same next token in 94.6 %. |
| ESMC-6B | Protein language model, 80 layers | 1,841 | 5.93 GiB | Residue cosine 0.9989. Pooled embedding cosine 0.99975. |

All figures `[MEASURED]` on the integer copies.

### Notes per model

- **Qwen3-Embedding-4B** [13]: the answer is the last hidden state as an int16 vector, finished by the client with the final norm and unrotation, a public step. Checked against numpy to 2·10<sup>−14</sup>.
- **Qwen3-4B and Pythagoras-Prover-4B**: the verified output of a step is the integer logits of the last position and the client, or the generation job, takes the arg-max or the sampled token. For the prover, Lean checks the proof and Vearl checks that the model really produced it.
- **ESMC-6B**: the LayerNorms become RMS norms by centering the stream, their biases become `Bias` operations, attention is bidirectional, and the final LayerNorm is a client step. A job returns one vector per residue, or a mean over them.

The previous-generation models of Testnet 1 (a 33-million-parameter story model, a vision transformer, a 110-million-parameter encoder) are not carried over: they belong to the first testnet and its genesis.

Model files are distributed in parts of 1.5 GiB with a signed list of hashes. The download is not trusted: the node recomputes the model id from the loaded file and serves only a model whose id is in the genesis, so a swapped or corrupted file can never make a worker answer for the wrong model.

## The GPU path

A node built with GPU support puts the weights of each model it serves on an NVIDIA card and runs the whole program there. The keys and values of the attention stay in its memory, and the trace is hashed on the card too. The judge of a dispute runs on the CPU of every node. **Nothing changes in the protocol**: the values are those of the CPU code, value for value.

### How it stays exact

Int8 tensor cores multiply signed bytes only. An int16 value is split into two signed planes, *v* = 256·hi + lo + 128, and the terms in 128 are added back from the sums of the rows. Every partial sum is an exact 32-bit integer for up to 65,536 terms. The recombination, the multiplier, the shift and the saturation are 64-bit integer arithmetic.

### Safety

- At load, the card runs a **self-test** against the reference functions with the largest magnitudes and the longest sums. A card that differs is not used.
- Any failure during a job (no memory, a driver error) makes the CPU take the job over, with the same result and far more slowly.
- With no GPU, the CPU gives the same answer, so that anyone can check a result. It is a verification path, not a way to earn: the protocol is built for GPUs.

### Measured speed

| Qwen3-4B on an NVIDIA A10, commitments included | First token | Each next token |
| --- | --- | --- |
| 512 tokens of context | 0.12 s | 17 ms |
| 4,096 tokens | 1.4 s | 18 ms |
| 16,000 tokens | 9.6 s | 23 ms |

`[MEASURED]` on one card, one request. With 32 requests together, 887 tokens per second. The same model on 30 processor cores takes 1.3 s per token. Against an ordinary engine that proves nothing (llama.cpp with weights of the same size, same card), a verified token takes 1.5 to 1.6 times as long and reading a prompt 1.5 to 2.7 times `[MEASURED]`: details in docs/28.

The four models give the same trace root and output on CPU and GPU, and a private network where one executor was an NVIDIA A10 on Linux and the other an RTX 4070 SUPER on Windows agreed on a Qwen3-4B reply and settled it `[MEASURED]`. It takes 4 to 6.5 GB of video memory for the file of each model, plus room for the work itself: a 12 GB card ran Qwen3-4B on 16,000 tokens, and a 24 GB card ran ESMC-6B on 1,000 residues.

> **Two cards, not all.** The same trace roots come out of an A10 (compute capability 8.6, Linux) and an RTX 4070 SUPER (8.9, Windows), at 512, 4,096 and 16,000 tokens `[MEASURED]`. Data-centre cards of the 8.0 and 9.0 families and the RTX 50 series were not measured `[OPEN]`; a card runs a self-test before it is used.

## The compute market

The market is part of the protocol, not an application on top of it. Every rule below is enforced by validators.

### Job transactions

An inference job moves through `Submit` (or `SubmitGen` / `SubmitSample`), `Hold` and `Unhold` for the workers' bonds, `Draw`, `Commit`, `Reveal`, `Close`, then `Move` and `Challenge` in a dispute, and finally `Settle` (`SettleGen` for an early stop). A silent party loses its stake at `Close` and the job is drawn again without it, up to three tries. The earlier tensor-program market (escrow, claim, post, accept, fraud, data availability) is unchanged from Testnet 1 and uses the same ledger.

### Why the window counts blocks and seconds

A design flaw found in Testnet 1: a window measured in blocks only closes in under a second when blocks come back to back, and a cheating worker was paid before anyone could verify. Windows in Testnet 2 depend on both blocks and seconds, and they scale with the length of the text: the executors get one more unit of time for every 4,096 tokens, so the public challenge window scales the same way (a long result could otherwise not be re-run and challenged in time).

### Usefulness and the rebate

A block of a useful class earns the base reward plus a rebate of at most half the base, from a budget that starts at the amount the client burned. A wash trader who is both client and worker of its own job pays the 10 % burn and can recover at most that amount, so it never earns more than mining native work `[IMPLEMENTED]`. The burn is not a revenue mechanism: its role is to bound the rebate.

## Economics

> **Read first.** Nothing here predicts a price, a demand or a profit. Parameters are testnet values chosen to exercise the mechanisms and have not been calibrated with market data. Testnet tokens have no value.

### Price of a job

A flat minimum would let a 6-billion-parameter job on 300 residues cost as much as a toy. The chain therefore refuses a `Submit` whose escrow is under:

```
floor_price = MIN_ESCROW + ceil(GMAC) · k · PRICE_PER_GMAC      MIN_ESCROW = 1 VRL,  PRICE_PER_GMAC = 0.001 VRL
```

where GMAC is the number of billions of multiply-accumulates of one execution (linear layers, attention scores and context). For *k* = 2:

| Model | Input | Compute | Floor price |
| --- | --- | --- | --- |
| Qwen3-Embedding-4B | 8 / 200 tokens | 29 / 733 GMAC | 1.06 / 2.47 VRL |
| Qwen3-4B | 8 / 200 tokens | 29 / 733 GMAC | 1.06 / 2.47 VRL |
| Pythagoras-Prover-4B | 500 tokens | 1,854 GMAC | 4.71 VRL |
| ESMC-6B | 100 / 300 residues | 638 / 1,940 GMAC | 2.28 / 4.88 VRL |

### Who pays whom

- **Security** is paid by the block reward, identical for every class of work.
- **Usefulness** is paid by clients: 10 % of every escrow is burned at creation, each executor locks a stake equal to the net escrow (at least 1 VRL), and after the window the net escrow is shared equally between the executors.
- **Cheating** costs at least what it pays: the most a liar can win is the job's price, the least it can lose is the same amount. The loser's stake is split half to the honest parties, half burned.
- A worker's default bond of 5 VRL serves jobs up to about 5.5 VRL; a higher bond serves bigger jobs.

### Client policy

Below 20 VRL at stake, *k* = 2 and the result may be used at **agreed**: two blind executions agree, and a wrong result can still be challenged until the window ends. From 20 VRL, *k* = 3 and the client waits for **settled**. If an attacker holds a share *f* of the deposits, the chance that all *k* drawn executors are the attacker's is about *f<sup>k</sup>*: 1 % for *f* = 10 % and *k* = 2, 0.1 % for *k* = 3; beyond that the public challenge applies.

### Block reward and emission

The reward of a block of height *h* is max(*R<sub>0</sub>* ≫ ⌊*h* / 3,153,600⌋, tail), with *R<sub>0</sub>* = 6.66666666 VRL and a tail of 0.16666666 VRL per block on the testnet. At 10-second blocks, 3,153,600 blocks are one year.

| Year | Reward per block | Emitted in the year | Cumulative |
| --- | --- | --- | --- |
| 1 | 6.66666666 | 21,024,000 | 21,024,000 |
| 2 | 3.33333333 | 10,512,000 | 31,536,000 |
| 3 | 1.66666666 | 5,256,000 | 36,792,000 |
| 4 | 0.83333333 | 2,628,000 | 39,420,000 |
| 5 | 0.41666666 | 1,314,000 | 40,734,000 |

### The mainnet plan

The tail exists only on the testnet. For the mainnet the team plans to remove it: the reward keeps halving every year until it reaches zero, and the number of VRL can never exceed **56,064,000**. This is a plan, not implemented code, and the figures may change.

| Share | Of the maximum | VRL | How it is created |
| --- | --- | --- | --- |
| Mining | 75 % | 42,048,000 | Block by block, 100 % of every block to the miner |
| Team and foundation | 10 % | 5,606,400 | At genesis, public; 12-month cliff, then linear over 36 months |
| Ecosystem and grants | 8 % | 4,485,120 | At genesis, public; released in announced tranches |
| Testnet contributors | 7 % | 3,924,480 | Shared by five public testnets |

Testnet 2 is the second of the five: **1.05 % of the maximum supply, 588,672 VRL**, against 0.7 % (392,448 VRL) for Testnet 1. It runs for two weeks, from 12 to 26 January 2027. The rules for its share are published with the launch announcement.

### The security budget is small at launch

The cost of an attack is tied to issuance times price. In a model where a rented GPU costs 0.50 dollars an hour, a hypothetical token price of 0.10 dollars attracts about 1,455 GPUs to compete for the issuance, so matching the honest network costs about 730 dollars an hour `[SIMULATED]`. No parameter creates security without economic value behind the token. Strategic behaviour, price volatility, bandwidth and storage costs, real demand, competition for the same GPUs and regulation are not modelled, and no sale of any token is planned or implied.

## Cryptography and network

### Standard pieces, nothing homemade

| Purpose | Primitive |
| --- | --- |
| Hashing, Merkle trees, key derivation | BLAKE3 [7], with a distinct context string for every use (`vearl/merkle/leaf/v1`, `vearl/jackpot/v2`, `vearl/model/v1` and so on) |
| Account signatures | Ed25519 [10] with strict verification, chain identifier bound into the signed message |
| Post-quantum accounts | SLH-DSA-SHAKE-128s, FIPS 205 [5]: 7,856-byte signatures, about 1.6 s to sign, 1.6 ms to verify |
| Peer channel | Noise XX with X25519, ChaCha20-Poly1305 and BLAKE2s [6] |
| Wallet file | Argon2id and ChaCha20-Poly1305, 24-word recovery phrase |
| Addresses | Bech32m: `vrl1…` classic, `vrlq1…` post-quantum |

The signature length selects the scheme (64 bytes or 7,856 bytes, anything else is refused); the 32-byte public key stays the address in both cases. An independent verifier written from the FIPS 205 text agreed with the Rust crate on 16 of 16 verdicts `[MEASURED]`. The Rust crate has not been audited, the peer channel is not post-quantum, and a classic public key already published stays exposed to a future quantum computer until funds move to a post-quantum account.

### Network

- **Transport.** TCP carrying a Noise XX channel; a peer's identity is its static key, and operators can pin it. An application message is at most 16 MiB, and the send queue of each connection is limited in **bytes** (32 MiB per connection, 192 MiB per node).
- **Handshake.** Each side sends its genesis hash, height and cumulative work. A different genesis closes the connection. The dial-back address is the peer's own IP and announced port, only literal public-looking addresses, and the list of known peers is capped.
- **Admission.** At most 24 inbound connections, 2 per IP and 4 per /16 subnet; 6 outbound, never two in the same /16. This raises the cost of an eclipse attack, and is not a Sybil defence `[OPEN]`.
- **Rate limits.** A token bucket per peer, with a cost per message kind for clients (1 to 10 tokens: requests that read the chain or rebuild proofs under the node's lock cost more). Invalid messages accumulate a score that ends in a ban.
- **Uploads.** Job data and models are accepted only by a worker node, or from the machine itself.

Everything is public or visible to the worker: the chain provides no confidentiality, and the input of a job is in a transaction. IP addresses of peers are visible.

## Security analysis

The threat model considers a hostile peer, a miner trying to get blocks with less work, an executor that cheats, copies or stalls, a client that accuses falsely, a Sybil or eclipse attacker, and a local attacker. Protection against a majority of the work is not part of the model.

| Attack | Answer |
| --- | --- |
| Return a cheaper, wrong result | Its root differs from the blind honest replica. Bisection, one judged operation, stake lost. |
| Copy another executor | Commit before reveal, and the draw is unknown before block *height + 2*. |
| Fill the holder set with Sybils | The draw is weighted by **bond**, not by count: all *k* seats cost about *f<sup>k</sup>*; beyond that, the public challenge. |
| Grind the draw | The seed is a block hash found by proof of work: a try costs a block, which is not worth it for a job price. |
| Executors and client collude to refund the escrow | The escrow goes to the executors, never back to the client: no gain. |
| Stall a dispute | Each side has one clock of 180 blocks for the whole dispute. A side whose clock runs out loses. |
| Huge dispute transactions | A bounded judged object (one cell, one softmax row), at most `MAX_SEQ` tokens, and a cap on disputes judged per block. |
| Swap a weight in the model | The weights are bound to the model id by a Merkle root; the file is re-checked at load. |
| Replay a transaction on another network | The chain identifier is part of every signature. |
| Honest worker with a GPU bug | Self-test at load. A bisection ends on a CPU-reference judgement; a partial first-time slash on the testnet limits the cost. |
| Pay before the window | Payment only after the window, which counts blocks and seconds and scales with the job. |
| Wash trading for rebates | The rebate is bounded by the burn. |

### The audit of December 2026

A read-through of the whole code by threat class (unauthenticated client, hostile peer, malicious job client, malicious executor, local attacker), with a fix and a regression test for each finding, produced **sixteen fixes**. The main ones:

- An operation list in a request that could make a node build a huge reply: now non-empty, at most 256, no duplicates.
- Send queues limited in messages, not bytes: a client that asked for large replies and never read them could fill a node's memory.
- Anonymous uploads of job data and models accepted by any node.
- Fork downloads of up to 200,000 blocks buffered at once, and several at the same time.
- An arithmetic panic inside a transaction (release builds keep overflow checks): a panic now makes the transaction refused, and a reorganisation can no longer be left half done.
- The public explorer API: full chain scans per request, cache bypass with junk parameters. Now per-visitor and global token buckets and a normalised cache.
- The miner's self-update: predictable temporary names, a plain-HTTP redirect, and on Linux a binary deleted before it ran.
- Key files written with the default permissions, then restricted: now created with mode 0600 from the start.
- A challenge window that did not scale with long generations (above).

Dependencies were audited too: a handshake denial of service in the Noise library and a stack overflow in the JSON library were fixed by upgrades. Known vulnerabilities are now checked at every change of the code. Two advisories remain: one in a curve library, for a backend that a stable compiler never builds (the build refuses any other compiler), and one for an unmaintained serialisation crate whose layout fixes the wire format. A later review found that an honest party could be refused its last proof in a dispute about a wrong token; it is fixed since release rc29, before any network ran such jobs. All of this is the work of the authors, not of a third party.

> **Reminder.** Vearl makes no claim to be resistant to ASICs: an int8 matrix kernel sits exactly where accelerators already exist. The main defence is real demand, since the same GPUs serve AI workloads. The design does not claim that no attack exists, total anonymity, or that it is better than other proofs of useful work in practice; superiority must be shown by measurements.

## Implementation and evidence

The reference implementation is written in Rust with a CUDA kernel. It holds the node, the wallet, a command-line client, an HTTP API with an explorer, a faucet and a miner, and the code is public. This section lists which claims rest on which checks, so reviewers can re-run them.

### What the code has

- **The reference run and the judge are the same function** (`compute_cell`), fed either by the executor's tensors or by openings checked against committed roots. A bulk, multi-threaded executor is tested cell by cell against it.
- **Dispute tests** with a cheater at each of the ten operations of a test model (as side A and as side B), both sides wrong at the same cell, the first differing cell, a different input, junk in the padding, and forged moves and evidence.
- **Job state tests**: honest agreement and payment after the window, a cheater at several operations, a silent executor, executors colluding and caught by a public challenge, a wrong challenge, three executions with one wrong, a silent party mid-dispute. The supply invariant is checked after each step.
- **An incremental executor** checked against the full run at every length, a GPU path checked against the CPU on small and real shapes, and concurrent jobs.

### Robustness

- Every request a worker answers and every transaction of the inference state machine is fuzzed: the transactions of three real life cycles (honest, cheater at a late step, wrong token) are mutated, re-signed and applied to every state the cycle went through, about 655,000 mutants per seed, with no panic and money conserved `[MEASURED]`.
- A network fuzzer sends each inference message and an inference transaction of every kind. An unchecked addition in a span computation that was a remote panic with overflow checks on is now checked.
- A job that is over drops its prompt and keeps its length: otherwise a flood of cheap jobs would grow every node's state for ever.

### A limit of this evidence

The code, the specification and the second implementations were written by the same party. The checks show that the pieces agree with each other, not that they are free of a mistake that they would all make together. A third-party implementer and an external audit are still needed `[OPEN]`.

## Limitations

What this paper does not claim.

- **Useful means paid and burned, not proven useful.** A client can pay for useless computation at the price of the burn.
- **Exact is not right.** The chain proves that a model ran as written, not that its answer is true. An integer copy is close to its original and never identical.
- **Two GPU models measured.** Bit-exactness is measured on an NVIDIA A10 (Linux), an RTX 4070 SUPER (Windows) and the reference CPU. Other GPU families are not measured.
- **The protection against collusion depends on watchers.** If all drawn executors lie in the same way, one honest holder must recompute in time. Nothing forces anyone to watch, except a reward.
- **Prompts are public.** A job's input is in a transaction. Private inputs are out of scope.
- **32,768 tokens.** Prompt and answer together. Reading a long prompt stays slow: 9.6 s before the first token at 16,000 tokens on an A10.
- **Four models, fixed in the genesis.** Open registration needs a deposit, a public reproduction and a delay, and comes later.
- **Greedy or top-*k* sampling only.**
- **No outside audit, no finality, no defence against selfish mining**, a small security budget at launch, and the folding step of the work has no formal proof.
- **Economic parameters are placeholders** (prices, bonds, windows, the split of a lost stake) to be tuned from measurements.

## Status and roadmap

1. Done

   ### Closed testnet

   Chain, compute market and small verified models, measured on rented GPUs.
2. 23 Oct – 20 Nov 2026

   ### Testnet 1

   The first public testnet: 1,053 miners, a faucet, an explorer, pools.
3. 12 Jan 2027 · 14:00 UTC

   ### Testnet 2

   Two weeks, until 26 January. Large models, verified by blind re-execution. A new genesis. Contributor pool: 1.05 % of the maximum mainnet supply.
4. Planned

   ### Testnets 3 to 5

   Open model registration, an outside audit, then the mainnet candidate.

Open work before a mainnet: determinism on more GPU architectures; faster reading of long prompts; a fee schedule per byte and an adaptive price floor; open registration of models; confidentiality of inputs; a third-party audit of the cryptography, the folding step, the consensus rules and the dispute game; and an independent second implementation. A mainnet should exist only if the security properties above have been demonstrated and reviewed. There is no date for it, and the testnet chain can be reset at any time.

Miners who help secure the public testnets receive VRL on mainnet as a thank-you: the team commits 7 % of the maximum mainnet supply to the contributors of five public testnets. No mainnet date, price or value is promised.

> This is a living document. Where it differs from the behaviour of the software, the software on the testnet is the reference, and we want to hear about it. Corrections are welcome, especially from reviewers with a security or distributed-systems background. Nothing in this paper is an offer to sell anything or investment advice. Testnet tokens have no value.

## Parameters

Values of the Testnet 2 design. The work parameters are the ones of the Testnet 1 paper; those marked genesis are part of the genesis hash, and changing them creates a different chain.

| Parameter | Value | Note |
| --- | --- | --- |
| Work parameters (genesis) | *n* 128, tile 16, rank 63, *fold\_k* 64 | Security rule: *fold\_k* ≤ 1.05 × rank |
| Target block time | 10 s | ASERT, halflife 900 s |
| Block limits | 256 transactions, 4 MiB | Consensus |
| Initial reward, halving, tail | 6.66666666 · 3,153,600 blocks · 0.16666666 | VRL; testnet. Mainnet plan: no tail, capped at 56,064,000 |
| Job burn | 10 % of the escrow | Bounds the rebate |
| Executors per job | 2 (3 for large escrows) | Chosen by the client |
| Draw delay | 2 blocks after the submission | Weighted by free bond |
| Stake per executor | max(1 VRL, net escrow) | Default bond 5 VRL |
| Challenge window | 30 blocks, about 5 minutes | Scales with the length of a generation |
| Dispute clock | 180 blocks per side, at least 12 per answer | A side whose clock runs out loses |
| Price per billion multiply-adds | 0.001 VRL | Floor = 1 VRL + compute |
| Trace chunk | 1,024 int16 values | Tensor Merkle leaf |
| Context | 32,768 tokens | Prompt and answer together |
| Sampling | *top\_k* 2 to 256 | Integer weights, public seed |
| Snapshots | every 48 blocks | Reorganisation depth bounded by replay of 47 blocks |
| Peer limits | 24 in, 6 out, 2 per IP, 4 per /16 | Local rule |
| Message size, send queue | 16 MiB, 32 MiB per connection | Local rule |

## Sources cited

1. I. Komargodski, I. Schen, O. Weinstein. *Proofs of Useful Work from Arbitrary Matrix Multiplication.* arXiv:2504.09971; IACR ePrint 2025/685.
2. *The Usefulness Gap in Proof-of-Useful-Work.* arXiv:2606.04819, June 2026. A single third-party study, cited for its argument; its measurements were not reproduced here.
3. R. Pass. *The Economics of Proof-of-Useful-Work.* arXiv:2606.06700.
4. R. Freivalds. *Probabilistic machines can use less running time.* IFIP Congress, 1977.
5. NIST. *FIPS 205: Stateless Hash-Based Digital Signature Standard.* 2024.
6. T. Perrin. *The Noise Protocol Framework.* noiseprotocol.org.
7. J. O'Connor, J.-P. Aumasson, S. Neves, Z. Wilcox-O'Hearn. *BLAKE3: one function, fast everywhere.*
8. Bitcoin Cash Node. *aserti3-2d difficulty adjustment algorithm (ASERT)*, specification and test vectors, 2020.
9. Ethereum Classic. *ECIP-1100: Modified Exponential Subjective Scoring (MESS).*
10. D. J. Bernstein et al. *Ed25519;* IETF RFC 8032. See also RFC 9106 (Argon2), RFC 8439 (ChaCha20-Poly1305) and BIP-350 (Bech32m).
11. I. Eyal, E. G. Sirer. *Majority is not enough: Bitcoin mining is vulnerable.* 2014.
12. Zawy12. *LWMA difficulty algorithm.* GitHub.
13. Qwen Team. *Qwen3 Technical Report.* arXiv:2505.09388, 2025.


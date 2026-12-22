# 30 — What it costs to verify, and the other ways to do it

**Status: Research only, except section 1 (measured on our code). Nothing here is planned for a given date.** Figures of other systems are the ones their authors publish; we have not reproduced them, and the models and cards differ, so the ratios are orders of magnitude.

## 1. Our cost today (A10, Qwen3-4B, version 2 of the program)

| | |
|---|---|
| commitment to every operation, during the run | inside the figures of docs/28 section 7 |
| a job of the chain, k = 2 | 2 executions, plus the watchers' (0.1 if one result in ten is checked): **about 2.1 times one execution**, 2.3 for the client with the 10 % burn |
| checking a finished answer again | one pass over the known tokens. Example: 83 tokens made in 1.41 s through the API, checked in 0.12 s |
| a dispute | 45 to 51 moves, 12 to 18 kB on chain (346 kB for a wrong token), the judge recomputes one cell |

What this buys and what it does not: the result is exact and any holder of the model can reproduce it, **but** the safety of a settled result rests on one honest watcher, on its answers entering the chain, and on the stake being worth more than the lie.

## 2. The other families

| | overhead over plain inference | who must be honest | checking | limits today |
|---|---|---|---|---|
| **ours**: blind re-execution, exact integers, bisection | ~2.1 | one watcher per model, and a majority of the mining | needs the model and a card | the prompt of a job is public; the model must be public |
| Refereed delegation, Verde / RepOps (Arun et al., arXiv 2502.19405) | at least 2; floating point made reproducible, ~30 % on large matrix products and ~60 % on a 1B model according to the authors | one of the providers | same family as ours | same as ours |
| zk-SNARK, FlashProve (Rinberg et al., Nov. 2026, arXiv 2612.06371; figures from the presentation page of the authors) | ~70 to 95 times the GPU time; 110 tokens/s on one H100, 400B mixture of experts (17B used per token) | nobody | 17 s on a CPU, 19 MB per request of 1,024 tokens | contexts of 1,024 tokens; exact integer model, greedy decoding; research prototype. Hides the weights |
| zk-SNARK, zk-Sable (arXiv 2612.01392) | 134 to 708 times | nobody | 1 s, 0.8 MB per client | 4 x 4,096 or 1 x 16,384 tokens, answers of 16 tokens, greedy; perplexity 1.9 to 8.3 % above the original |
| zk virtual machines (general) | not looked at in figures for models of this size; the specialised provers above exist because the general ones are far slower | nobody | short | |
| Confidential GPU (H100 and later) | a few percent when serving (under 7 % in arXiv 2409.03992, 4 to 8 % in arXiv 2509.18886) | the maker of the chip, its keys, its firmware | an attestation | only data-centre cards: excludes the cards of our miners |

## 3. What follows for Vearl

1. **Two years ago a proof cost thousands of times the computation or more; it is now below one hundred.** Saying "zero-knowledge is impossible for language models" would be false, and our documents must not say it.
2. At ~2 against ~70 to 95, re-execution remains the cheap way for *public* models and *public* prompts. It is not better in general: it asks for an honest watcher, and proofs do not.
3. Our arithmetic suits both. The specialised provers prove an exact integer version of the model; ours already is one (int8 weights, int16 activations, tables). A proof of the same root would not change the commitment that clients hold.
4. The useful order of work, if this is taken up: **(a)** a proof of ONE disputed operation instead of the last moves of a dispute: small gain, the dispute is already 18 kB. Not worth it. **(b)** proofs after the fact, asked by a client that pays for them, for the few answers whose stake is far above the escrow: this is where section 1 is weak. **(c)** proofs for every answer: not at these costs.
5. Before (b): count the constraints of our operations (softmax by tables, RMS norm with an integer square root, 48-bit accumulators) in the field of an existing open prover. **Not done; no estimate is given.**

## 4. Cheaper commitments, without cryptography

Done: hashing on the card, an unfinished chunk kept per operation, one trace for a whole generation (docs/28). Looked at and set aside: committing to a sample of the operations only (it weakens the dispute: an error outside the sample has no address); a faster hash (the hash of the chain is BLAKE3 everywhere; a second one is one more assumption). Possible: checking the signatures of a block in batches (ed25519 batch verification must follow exactly the same acceptance rule as single verification, otherwise two nodes may disagree on a block: a consensus risk for a small gain, blocks being limited to 256 transactions). Not done, on purpose.

# 31 — Who can read a request

**Today, plainly: a prompt sent as a job of the chain is public, for ever. A prompt sent to an inference service is read by its operator.** Vearl brings *integrity* (the answer is what the model gives), not *confidentiality*. No text of ours may suggest otherwise.

| where | who reads the prompt | who reads the answer |
|---|---|---|
| job of the chain (`infer-submit*`, `settle: true`) | everybody, for ever | anybody who asks an executor; everybody can compute it |
| inference API (docs/29), `provisional` | the operator of the service | the same |
| the network's nodes | sizes and dates of the messages between nodes are visible to an observer; the content is encrypted (Noise) but it is what the chain publishes anyway | |

## What is done
Texts are neither written to disk nor logged by the gateway (tested). Beginnings are reused on the card inside one scope only, one per client and `user` (tested: `infer_v2_gpu`, `test_scopes_do_not_mix_clients`); otherwise the time of the first token would tell a client whether another one had sent the same beginning. `settle` demands `publish_prompt: true`. Memory of the card is given back when a sequence ends; it is **not** wiped, and another process of the same machine is trusted.

## Ways to do better, and why none is ready

* **Commit to the prompt, reveal it to the executors only.** The drawn executors still read it (2 or 3 strangers), a public challenge becomes impossible without revealing it, so the last line of defence disappears. This trades integrity for a weak confidentiality: **not recommended**.
* **Confidential GPUs.** A few percent of overhead, real protection against the operator of the machine, but the maker must be trusted and only data-centre cards have it. Possible for a separate class of executors, never as the only guarantee of correctness. *Planned: nothing. Worth a prototype if a customer asks for it.*
* **Proofs with hidden input.** The prover itself sees the prompt: this hides it from the chain, not from the one who computes.
* **Homomorphic encryption, secure multi-party computation.** Hide the prompt from the one who computes; for models of billions of weights the cost is far beyond what a client would accept. Not studied in figures.
* **Run it at home.** `vearl-engine` with the same public model gives the same bits: for a confidential text this is the answer today.

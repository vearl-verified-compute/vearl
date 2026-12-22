# 29 — Inference API with receipts

**Status: Implemented, tested locally (pretended engine in `gateway/test_api.py`, real 4B model on one A10). Not deployed. The settlement path was tested on a private chain of three nodes (`gateway/e2e_settle.py`).**

An HTTP service with the usual chat and completion endpoints (`/v1/chat/completions`, `/v1/completions`). Existing clients work by changing the address and the key. What it adds: every answer carries a **receipt**, the commitment to the whole computation, that anybody holding the model can check.

```
client ── HTTPS (your TLS proxy) ── gateway/vearl_api.py ── vearl-engine (loopback) ── card
                                          └── vearl-cli ── node: only for answers that become jobs of the chain
```

## 1. What the state of an answer means

| state | who computed it | what you may rely on |
|---|---|---|
| `provisional` | one executor | nothing yet: the receipt lets you (or anybody) check. Same trust as any hosted model, plus a proof of what was claimed |
| `submitted` | — | the request is a job of the chain, not computed there yet |
| `agreed` | 2 or 3 executors drawn by stake, blind to one another | they found the same root as the receipt. Can still be challenged |
| `settled` | same | the challenge window is over. See docs/24 section 6 for the conditions: at least one honest holder of the model must be watching |
| `failed` | — | the job did not end, or ended on another root: **do not use the answer** |

A receipt is not a proof in the cryptographic sense of a zk-proof: checking it means computing the answer again (in one pass, so faster than making it).

## 2. Endpoints

| | |
|---|---|
| `POST /v1/chat/completions`, `POST /v1/completions` | The format that most clients speak, `stream` included. Accepted: `messages`/`prompt`, `max_tokens` (`max_completion_tokens`), `temperature`, `seed`, `stop` (4 texts), `user`, `stream_options.include_usage`. **Everything else that would change the answer is refused with an error**, never ignored: `tools`, `n > 1`, `top_p < 1`, penalties, `logit_bias`, `logprobs`, `response_format` |
| `GET /v1/models` | |
| `POST /v1/vearl/estimate` | tokens and highest cost of a request, without running it |
| `GET /v1/vearl/receipts/{id}` | receipt and present state |
| `POST /v1/vearl/verify` | the service computes the answer again. Convenient, but it is the service checking itself: use your own engine when it matters |
| `GET /v1/vearl/usage`, `GET /v1/vearl/webhook-secret` | |
| `GET /healthz`, `GET /metrics` | `metrics`: from the machine itself only |

Options of the `vearl` object of a request: `settle` (make a job of the chain of it), `publish_prompt: true` (required with `settle`: **the prompt becomes public for ever**), `webhook` (https, public address), `return_prompt_tokens` (needed to check the answer), `thinking` (models with a reasoning mode).

Sampling: `temperature` maps to the integer sampler of docs/24 section 17 among the 64 best tokens. The `seed` is in the receipt, so a sampled answer can be checked too. With `settle` only `temperature: 0` is accepted, because the chain chooses its own seed.

## 3. Limits, keys, repeated requests

Keys: `vearl_api.py key create NAME --rpm 60 --daily-tokens 1000000`. Only their SHA-256 is stored. Requests in progress count against the daily limit, so parallel requests cannot pass it together. A request sent again with the same `Idempotency-Key` gets the first reply (10 minutes, in memory); the clients do it on their own.

Errors: 400 invalid or unsupported, 401 key, 404, 413 more than 2 MiB, 429 limit (`Retry-After`), 502 the engine stopped before the end, 503 no place free. **A stream that fails ends with an `error` event and without `[DONE]`.**

Webhooks: `Vearl-Signature` = HMAC-SHA256(secret, `timestamp.body`) in hexadecimal; refuse a timestamp older than 5 minutes (`webhook_is_genuine` in both clients). Private addresses are refused, and the address that was checked is the one that is called. Four tries.

## 4. What the operator of a service can see

**The operator sees every prompt and every answer.** The service does not write them to disk or to its logs (a test checks the files), but a client has to believe that. Beginnings of prompts are reused on the card inside one client (key + `user`) only: sharing them between clients would let one measure what another has asked. A job of the chain is public. See `docs/31`.

## 5. Running it

```
vearl-infermodel fuse model.vmodel model.v2.vmodel 32768 1000000     # once: version 2 of the program (positions, rope theta)
vearl-engine model.v2.vmodel --active 32
pip install -r gateway/requirements.txt
python3 gateway/vearl_api.py --config api.json serve                  # gateway/api.example.json
```
`logit_scale` of the configuration is the `s_logit` of the export of the model; a wrong value only changes the meaning of `temperature`. The engine refuses to listen on anything but the loopback address.

## 6. Clients

`sdk/python` (`from vearl import Vearl`) and `sdk/typescript` (Node 22.18+, Deno, Bun), no dependency. Neither is on PyPI or npm. Examples: `sdk/examples/chatbot.py`, `rag.py`, `semantic_search.py`, `auditable_labels.py`
(labels for a study that a reviewer computes again), `verify_answer.py`.

```python
v = Vearl("https://api.example", "vk-...")
a = v.chat("qwen3-4b", "What is a Merkle tree?", check=True)
v.check(a, engine="http://127.0.0.1:8700")        # your engine: trusts nobody
b = v.chat("qwen3-4b", "A public question", settle=True, publish_prompt=True)
v.wait(b, until="settled")
```

### Embeddings

`POST /v1/embeddings` (`input`: a text or up to 256, `dimensions`, `encoding_format`), from an engine started with the public last step of the model:
`vearl-engine embedding.v2.vmodel --listen 127.0.0.1:8701 --finish finish.bin`, and `"kind": "embedding"` in the configuration. Every vector comes with the receipt of its own computation. The
receipt covers the integers up to the state of the last token; the last step (a norm and a rotation) is in floating point and public: a check compares the roots, then the vectors to 1e-5.

Measured with Qwen3-Embedding-4B on 690 texts of up to 730 tokens (this repository's documentation and six questions): cosine with the original model in bf16 0.9967 on average, 0.9887 at worst; for the six
questions, 4 or 5 of the first 5 passages are the same. Six questions are not a quality benchmark.

## 7. Measured (one A10, Qwen3-4B, version 2, nothing else on the machine, 2026-12-22, before the attention was rewritten: docs/28 section 7)

Every client sends another prompt (nothing shared), through the API, commitments included; `gateway/bench/load.py`.

| prompt / answer | clients | tokens/s | first token p50 / p95 | whole answer p50 / p95 | card | energy of the card |
|---|---|---|---|---|---|---|
| 512 / 128 | 1 | 53 | 136 ms | 2.4 s | 7.0 GB | 2.62 J per token |
| 512 / 128 | 8 | 246 | 505 / 1,202 ms | 4.1 / 4.8 s | 8.5 GB | 0.58 |
| 512 / 128 | 32 | 432 | 1,520 / 4,797 ms | 8.6 / 12.4 s | 11.3 GB | 0.34 |
| 4,000 / 64 | 1 | 19 | 1,795 ms | 3.4 s | 8.9 GB | 7.7 |
| 4,000 / 64 | 8 | 29 | 9.3 / 15.2 s | 16.7 / 17.4 s | 13.4 GB | 5.1 |

Two to 64 answers per line: the p95 are rough. No error.

**Settlement** (`gateway/e2e_settle.py`, 3 real nodes, two of them executors, private chain, same card): agreed 10 blocks after the answer, settled 60 blocks later (window of 60 s, blocks of one second).
With blocks of 10 s and a window of 5 minutes, count about 2 minutes, then 5 to 6 more. *An estimate, not measured.*

Before it computes, a request with `settle` asks the chain for the price and for what the executors have at stake: it is refused at once (400 or 503) when the job could not be taken.

## 8. Not done

Tools, structured outputs, images, settlement of an embedding on the chain through this API, several machines behind one key counter (the limits are kept by one process), payment by the client.

//! The GPU execution of the matrix products (`int16gpu`) gives the values of the CPU code, tensor for tensor. Needs an NVIDIA GPU
//! (`cargo test --release --features gpu --test infer_gpu`).
#![cfg(feature = "gpu")]
use std::sync::Arc;
use vearl_core::infer::*;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() % (hi - lo + 1) as u64) as i64
    }
}

struct Shape {
    d: usize,
    heads: usize,
    kv: usize,
    hd: usize,
    vocab: usize,
    maxt: usize,
    /// multipliers large enough to saturate often (the clamp is part of what must agree)
    hot: bool,
}

/// One attention block and a logits head: every operation the GPU handles (Linear, MatMulT, Scores, Context) and some it does not.
fn model(c: &Shape, seed: u64) -> Model {
    let mut rng = Rng(seed);
    let hot = c.hot;
    let mut mat = |rows: usize, cols: usize| WMat {
        rows,
        cols,
        w: (0..rows * cols).map(|_| rng.range(-127, 127) as i8).collect(),
        m: (0..rows).map(|_| if hot { rng.range(20000, 32767) } else { rng.range(2000, 9000) } as u16).collect(),
        s: (0..rows).map(|_| if hot { rng.range(14, 20) } else { rng.range(24, 28) } as u8).collect(),
    };
    let (d, q, k) = (c.d, c.heads * c.hd, c.kv * c.hd);
    let mats = vec![mat(q, d), mat(k, d), mat(k, d), mat(d, q), mat(c.vocab, d), mat(d, d)];
    let half = c.hd / 2;
    let (mut cos, mut sin) = (vec![], vec![]);
    for t in 0..c.maxt {
        for i in 0..half {
            let a = t as f64 * 0.31 / (1.0 + i as f64);
            cos.push((16384.0 * a.cos()).round() as i16);
            sin.push((16384.0 * a.sin()).round() as i16);
        }
    }
    let mut r2 = Rng(seed ^ 99);
    let embed: Vec<i16> = (0..c.vocab * d).map(|_| r2.range(-32767, 32767) as i16).collect();
    let tables = vec![cos, sin, embed];
    let (heads, kv, hd) = (c.heads as u32, c.kv as u32, c.hd as u32);
    let program = Program {
        ops: vec![
            Op::EmbedT { table: 2, cols: d as u32 },                                              // 0
            Op::Linear { x: 0, w: 0 },                                                            // 1 q
            Op::Linear { x: 0, w: 1 },                                                            // 2 k
            Op::Linear { x: 0, w: 2 },                                                            // 3 v
            Op::Rope { x: 1, head: hd, cos: 0, sin: 1 },                                          // 4
            Op::Rope { x: 2, head: hd, cos: 0, sin: 1 },                                          // 5
            Op::Scores { q: 4, k: 5, heads, kv_heads: kv, hd, m: 1, s: 16 },                      // 6
            Op::Softmax { x: 6, m: 40, s: 8, causal: true },                                      // 7
            Op::Transpose { x: 3 },                                                               // 8
            Op::Context { p: 7, vt: 8, heads, kv_heads: kv, hd, m: 16000, s: 29 },                // 9
            Op::Linear { x: 9, w: 3 },                                                            // 10
            Op::MatMulT { a: 10, b: 0, m: 32767, s: if hot { 24 } else { 40 } },                  // 11 (t x t)
            Op::Linear { x: 10, w: 5 },                                                           // 12
            Op::Add { a: 0, b: 12, ma: 20000, mb: 20000, s: 15 },                                 // 13
            Op::LastRow { x: 13 },                                                                // 14
            Op::Linear { x: 14, w: 4 },                                                           // 15 logits
        ],
        mats: mats.iter().map(|m| MatSpec { rows: m.rows as u32, cols: m.cols as u32 }).collect(),
        tables: tables.iter().map(|t| TableSpec { len: t.len() as u32, root: tensor_root(t) }).collect(),
    };
    Model::new(program, mats, tables)
}

fn toks(n: usize, vocab: usize, seed: u64) -> Vec<u32> {
    let mut r = Rng(seed);
    (0..n).map(|_| r.range(0, vocab as i64 - 1) as u32).collect()
}

fn shapes() -> Vec<Shape> {
    vec![
        // small, nothing a multiple of 16
        Shape { d: 37, heads: 3, kv: 1, hd: 10, vocab: 101, maxt: 40, hot: true },
        Shape { d: 64, heads: 4, kv: 2, hd: 16, vocab: 50, maxt: 40, hot: false },
        // larger than one warp tile in every direction
        Shape { d: 301, heads: 6, kv: 3, hd: 66, vocab: 2003, maxt: 200, hot: true },
        Shape { d: 256, heads: 8, kv: 8, hd: 32, vocab: 517, maxt: 200, hot: false },
    ]
}

fn on_gpu(c: &Shape, seed: u64) -> Model {
    let mut m = model(c, seed);
    let on = m.accelerate().expect("this test needs a GPU");
    assert!(on.starts_with("GPU"));
    m
}

#[test]
fn every_tensor_is_the_one_of_the_cpu() {
    let before = vearl_core::int16gpu::ops_done();
    for (i, c) in shapes().iter().enumerate() {
        let (cpu, gpu) = (model(c, 7 + i as u64), on_gpu(c, 7 + i as u64));
        cpu.check().unwrap();
        for n in [1usize, 2, 15, 16, 17, 33, c.maxt - 1] {
            let input = Input::Tokens(toks(n, c.vocab, n as u64));
            let a = run_input(&cpu, &input, &mut |_, _, v| v).unwrap();
            let b = run_input(&gpu, &input, &mut |_, _, v| v).unwrap();
            for (k, (x, y)) in a.iter().zip(&b).enumerate() {
                assert!(x == y, "shape {i}, {n} tokens, operation {k} ({:?}) differs", cpu.program.ops[k]);
            }
        }
    }
    // 5 Linear + MatMulT + Scores + Context (at least; Softmax too) for each of the 7 lengths of the 4 shapes: none fell back to the CPU
    assert!(vearl_core::int16gpu::ops_done() - before >= 8 * 7 * 4);
}

#[test]
fn a_generation_gives_the_same_root_with_the_run_before_reused() {
    for (i, c) in shapes().iter().enumerate().take(3) {
        let (cpu, gpu) = (Arc::new(model(c, 70 + i as u64)), Arc::new(on_gpu(c, 70 + i as u64)));
        let w = Arc::new(cpu.weights_tree());
        let prompt = toks(9, c.vocab, 3);
        let a = Prover::generate(cpu, w.clone(), prompt.clone(), 8, None, None).unwrap();
        let b = Prover::generate(gpu, w, prompt, 8, None, None).unwrap();
        assert_eq!(a.claim().unwrap().tokens, b.claim().unwrap().tokens, "shape {i}");
        assert_eq!(a.root(), b.root(), "shape {i}");
    }
}

#[test]
fn two_jobs_at_once_do_not_mix_their_data() {
    let list = shapes();
    let gpu = Arc::new(on_gpu(&list[2], 5));
    let cpu = model(&list[2], 5);
    let want: Vec<_> = (0..4u64).map(|j| run_input(&cpu, &Input::Tokens(toks(60 + j as usize, 2003, j)), &mut |_, _, v| v).unwrap()).collect();
    std::thread::scope(|sc| {
        for (j, w) in want.iter().enumerate() {
            let gpu = gpu.clone();
            sc.spawn(move || {
                for _ in 0..5 {
                    assert!(&run_input(&gpu, &Input::Tokens(toks(60 + j, 2003, j as u64)), &mut |_, _, v| v).unwrap() == w);
                }
            });
        }
    });
}

/// A whole transformer block with every operation that a card can run without leaving the card (`Accel::run_all`): norms with one gain
/// per feature and with a single gain, rotary tables, attention, a tabulated activation, a product, a bias, residual sums.
fn model_full(c: &Shape, seed: u64) -> Model {
    let mut rng = Rng(seed);
    let hot = c.hot;
    let mut mat = |rows: usize, cols: usize| WMat {
        rows,
        cols,
        w: (0..rows * cols).map(|_| rng.range(-127, 127) as i8).collect(),
        m: (0..rows).map(|_| if hot { rng.range(20000, 32767) } else { rng.range(2000, 9000) } as u16).collect(),
        s: (0..rows).map(|_| if hot { rng.range(14, 20) } else { rng.range(24, 28) } as u8).collect(),
    };
    let (d, q, k) = (c.d, c.heads * c.hd, c.kv * c.hd);
    let mats = vec![mat(q, d), mat(k, d), mat(k, d), mat(d, q), mat(c.vocab, d), mat(d, d)];
    let half = c.hd / 2;
    let (mut cos, mut sin) = (vec![], vec![]);
    for t in 0..c.maxt {
        for i in 0..half {
            let a = t as f64 * 0.31 / (1.0 + i as f64);
            cos.push((16384.0 * a.cos()).round() as i16);
            sin.push((16384.0 * a.sin()).round() as i16);
        }
    }
    let mut r2 = Rng(seed ^ 99);
    let embed: Vec<i16> = (0..c.vocab * d).map(|_| r2.range(-32767, 32767) as i16).collect();
    let lut: Vec<i16> = (0..1usize << 16).map(|_| r2.range(-32767, 32767) as i16).collect();
    let bias: Vec<i16> = (0..d).map(|_| r2.range(-4000, 4000) as i16).collect();
    let tables = vec![cos, sin, embed, lut, bias];
    let gain_d: Vec<i64> = (0..d).map(|_| r2.range(-700, 700)).collect();
    let gain_hd: Vec<i64> = (0..c.hd).map(|_| if hot { r2.range(-(1 << 30), 1 << 30) } else { r2.range(100, 600) }).collect();
    let (heads, kv, hd) = (c.heads as u32, c.kv as u32, c.hd as u32);
    let program = Program {
        ops: vec![
            Op::EmbedT { table: 2, cols: d as u32 },                                         // 0
            Op::Rms { x: 0, group: d as u32, gain: gain_d },                                 // 1
            Op::Linear { x: 1, w: 0 },                                                       // 2 q
            Op::Linear { x: 1, w: 1 },                                                       // 3 k
            Op::Linear { x: 1, w: 2 },                                                       // 4 v
            Op::Rms { x: 2, group: hd, gain: vec![300] },                                    // 5 one gain for all
            Op::Rms { x: 3, group: hd, gain: gain_hd },                                      // 6
            Op::Rope { x: 5, head: hd, cos: 0, sin: 1 },                                     // 7
            Op::Rope { x: 6, head: hd, cos: 0, sin: 1 },                                     // 8
            Op::Scores { q: 7, k: 8, heads, kv_heads: kv, hd, m: 1, s: 16 },                 // 9
            Op::Softmax { x: 9, m: 40, s: 8, causal: true },                                 // 10
            Op::Transpose { x: 4 },                                                          // 11
            Op::Context { p: 10, vt: 11, heads, kv_heads: kv, hd, m: 16000, s: 29 },         // 12
            Op::Linear { x: 12, w: 3 },                                                      // 13
            Op::Add { a: 0, b: 13, ma: 20000, mb: 20000, s: 15 },                            // 14
            Op::Linear { x: 14, w: 5 },                                                      // 15
            Op::Lut { x: 15, table: 3 },                                                     // 16
            Op::Mul { a: 15, b: 16, m: 30000, s: 14 },                                       // 17
            Op::Bias { x: 17, table: 4 },                                                    // 18
            Op::Add { a: 14, b: 18, ma: 32767, mb: 9000, s: 15 },                            // 19
            Op::LastRow { x: 19 },                                                           // 20
            Op::Linear { x: 20, w: 4 },                                                      // 21 logits
        ],
        mats: mats.iter().map(|m| MatSpec { rows: m.rows as u32, cols: m.cols as u32 }).collect(),
        tables: tables.iter().map(|t| TableSpec { len: t.len() as u32, root: tensor_root(t) }).collect(),
    };
    Model::new(program, mats, tables)
}

#[test]
fn the_whole_program_on_the_card_is_the_cpu_program() {
    for (i, c) in shapes().iter().enumerate() {
        let cpu = model_full(c, 31 + i as u64);
        let mut gpu = model_full(c, 31 + i as u64);
        assert!(gpu.accelerate().unwrap().starts_with("GPU"));
        cpu.check().unwrap();
        for n in [1usize, 2, 15, 16, 17, 31, 33, 64, 65, c.maxt - 1].into_iter().filter(|n| *n < c.maxt) {
            let input = Input::Tokens(toks(n, c.vocab, 100 + n as u64));
            let a = run_input(&cpu, &input, &mut |_, _, v| v).unwrap(); // the CPU, operation by operation
            let before = vearl_core::int16gpu::ops_done();
            let b = run_honest(&gpu, &input).unwrap(); // the card, the whole program
            assert!(vearl_core::int16gpu::ops_done() - before >= cpu.program.ops.len() as u64, "shape {i}, {n} tokens: the run did not stay on the card");
            for (k, (x, y)) in a.iter().zip(&b).enumerate() {
                assert!(x == y, "shape {i}, {n} tokens, operation {k} ({:?}) differs", cpu.program.ops[k]);
            }
        }
    }
}

#[test]
fn a_generation_on_the_resident_card_gives_the_root_of_the_cpu() {
    for (i, c) in shapes().iter().enumerate().take(3) {
        let (cpu, mut gpu) = (model_full(c, 90 + i as u64), model_full(c, 90 + i as u64));
        gpu.accelerate().unwrap();
        let (cpu, gpu) = (Arc::new(cpu), Arc::new(gpu));
        let w = Arc::new(cpu.weights_tree());
        let prompt = toks(9, c.vocab, 3);
        let a = Prover::generate(cpu, w.clone(), prompt.clone(), 8, None, None).unwrap();
        let b = Prover::generate(gpu, w, prompt, 8, None, None).unwrap();
        assert_eq!(a.claim().unwrap().tokens, b.claim().unwrap().tokens, "shape {i}");
        assert_eq!(a.root(), b.root(), "shape {i}");
    }
}

#[test]
fn the_card_hashes_a_tensor_of_any_length_to_the_root_of_the_cpu() {
    // BLAKE3 on the card (leaves of 1,024 values, the tree above them) against the blake3 crate: every length from 0 to 2,100 values (every length of the last
    // chunk, one and several chunks, a tree that needs padding), then bigger ones; the tensors lie one after the other in the arena, the first at an odd place
    // so that half of them start at a place that is 2-byte aligned only
    let mut rng = Rng(77);
    let mut lens: Vec<usize> = (0..=2100).collect();
    lens.extend([4095, 4096, 4097, 5000, 1024 * 17 + 13, 1024 * 64, 1024 * 64 + 1, 1024 * 100 + 1023, 70_001, 300_000]);
    let tensors: Vec<Vec<i16>> = lens.iter().map(|n| (0..*n).map(|_| rng.next() as u16 as i16).collect()).collect();
    let got = vearl_core::int16gpu::roots_on_card_for_tests(&tensors, 0).expect("the card hashes");
    assert_eq!(got.len(), tensors.len());
    for (k, t) in tensors.iter().enumerate() {
        assert!(got[k] == tensor_root(t), "tensor {k} of {} values: the root of the card is not the root of the CPU", t.len());
    }
    // the extreme values, and the same value everywhere (a hash must not depend on what is in the neighbour tensors)
    let odd: Vec<Vec<i16>> = vec![vec![i16::MAX; 1025], vec![-32767; 1023], vec![0; 2048], vec![1; 1], vec![i16::MIN; 5]];
    let got = vearl_core::int16gpu::roots_on_card_for_tests(&odd, 0).expect("the card hashes");
    for (k, t) in odd.iter().enumerate() {
        assert!(got[k] == tensor_root(t), "extreme tensor {k}");
    }
}

#[test]
fn a_trace_built_from_the_roots_of_the_card_is_the_trace_of_the_cpu() {
    for (i, c) in shapes().iter().enumerate() {
        let mut gpu = model_full(c, 131 + i as u64);
        gpu.accelerate().unwrap();
        gpu.check().unwrap();
        for n in [1usize, 2, 17, 33, 64, c.maxt - 1].into_iter().filter(|n| *n < c.maxt) {
            let input = Input::Tokens(toks(n, c.vocab, 300 + n as u64));
            let (tensors, roots) = run_honest_traced(&gpu, &input).unwrap();
            let roots = roots.unwrap_or_else(|| panic!("shape {i}, {n} tokens: the card did not hash"));
            let from_card = Trace::from_roots(tensors.clone(), roots);
            let from_cpu = Trace::new(tensors);
            assert!(from_card.roots == from_cpu.roots, "shape {i}, {n} tokens: tensor roots");
            assert!(from_card.root() == from_cpu.root(), "shape {i}, {n} tokens: trace root");
        }
    }
}

#[test]
fn a_prover_built_with_the_roots_of_the_card_answers_a_dispute_like_the_cpu_one() {
    // the openings hash the tensors on demand, so a trace without chunk leaves must give the same openings (the same bytes) as one with them
    let c = &shapes()[1];
    let mut gpu = model_full(c, 171);
    gpu.accelerate().unwrap();
    gpu.check().unwrap();
    let model = Arc::new(gpu);
    let w = Arc::new(model.weights_tree());
    let tokens = toks(20, c.vocab, 5);
    let (tensors, roots) = run_honest_traced(&model, &Input::Tokens(tokens.clone())).unwrap();
    assert!(roots.is_some());
    let a = Prover::shared_traced(model.clone(), w.clone(), tensors.clone(), roots, tokens.clone());
    let b = Prover::shared_traced(model.clone(), w, tensors, None, tokens);
    assert_eq!(a.root(), b.root());
    for op in [3usize, 7, 10] {
        let (x, y) = (a.open_span(op, 0, 40).unwrap(), b.open_span(op, 0, 40).unwrap());
        assert_eq!(bincode::serialize(&x).unwrap(), bincode::serialize(&y).unwrap(), "opening of operation {op}");
    }
}

fn lean_prover(model: &Arc<Model>, w: &Arc<vearl_core::crypto::MerkleTree>, tokens: &[u32]) -> Prover {
    let (tensors, roots, held) = run_lean_traced(model, tokens, false).unwrap().expect("the card takes a lean run");
    assert_eq!(held.iter().filter(|h| **h).count(), 1, "only the output is held");
    assert!(tensors.iter().zip(&held).all(|(t, h)| *h == !t.is_empty()), "the host holds what it says it holds");
    Prover::shared_lean(model.clone(), w.clone(), tensors, roots, held, tokens.to_vec())
}

#[test]
fn a_lean_run_has_the_trace_of_the_full_run_and_computes_the_rest_again_when_asked() {
    for (i, c) in shapes().iter().enumerate().take(3) {
        let mut g = model_full(c, 211 + i as u64);
        g.accelerate().unwrap();
        g.check().unwrap();
        let model = Arc::new(g);
        let w = Arc::new(model.weights_tree());
        for n in [1usize, 5, 20] {
            let tokens = toks(n, c.vocab, 40 + n as u64);
            let full = Prover::shared(model.clone(), w.clone(), run_honest(&model, &Input::Tokens(tokens.clone())).unwrap(), tokens.clone());
            let lean = lean_prover(&model, &w, &tokens);
            assert_eq!(full.root(), lean.root(), "shape {i}, {n} tokens");
            assert!(lean.trace.roots == full.trace.roots);
            let last = model.program.ops.len() - 1;
            let sh = model.program.shapes_for(n).unwrap();
            let len = (sh[last].0 * sh[last].1).min(50);
            let (a, b) = (full.open_span(last, 0, len).unwrap(), lean.open_span(last, 0, len).unwrap());
            assert_eq!(bincode::serialize(&a).unwrap(), bincode::serialize(&b).unwrap(), "shape {i}, {n} tokens, span of the result");
            for op in [0, 3.min(last - 1), last - 1] {
                assert!(lean.open_span(op, 0, 1).is_err(), "a lean job serves only its result (operation {op})");
            }
            for op in [2usize, 5.min(last), last] {
                let cell = (op * 131 + 17) % (sh[op].0 * sh[op].1);
                let (a, b) = (full.evidence(op, cell).unwrap(), lean.evidence(op, cell).unwrap());
                assert_eq!(bincode::serialize(&a).unwrap(), bincode::serialize(&b).unwrap(), "shape {i}, {n} tokens, evidence of operation {op}");
            }
        }
    }
}

#[test]
fn a_lean_prover_wins_against_a_cheater_and_loses_to_an_honest_one_that_differs() {
    let c = &shapes()[1];
    let mut g = model_full(c, 251);
    g.accelerate().unwrap();
    g.check().unwrap();
    let model = Arc::new(g);
    let w = Arc::new(model.weights_tree());
    let tokens = toks(7, c.vocab, 9);
    let ctx = Ctx::for_tokens(model.program.clone(), model.weights_root(), tokens.clone()).unwrap();
    let shapes = model.program.shapes_for(tokens.len()).unwrap();
    let play = |a: &Prover, b: &Prover| {
        let mut d = Dispute::new(ctx.clone(), a.trace.root(), b.trace.root()).unwrap();
        for _ in 0..300 {
            if let Some(l) = d.outcome() {
                return l;
            }
            for (p, pr) in [(Party::A, a), (Party::B, b)] {
                if let Some(mv) = pr.next_move(&d, p) {
                    d.mv(p, mv).unwrap_or_else(|e| panic!("{p:?}: {e}"));
                }
            }
        }
        panic!("the dispute does not end");
    };
    let lean = lean_prover(&model, &w, &tokens);
    for k in [1usize, 4, model.program.ops.len() - 1] {
        let cell = (k * 131 + 17) % (shapes[k].0 * shapes[k].1);
        let cheat = run_input(&model, &Input::Tokens(tokens.clone()), &mut |kk, cc, v| if kk == k && cc == cell { if v >= 32766 { v - 1 } else { v + 1 } } else { v }).unwrap();
        let ch = Prover::shared(model.clone(), w.clone(), cheat, tokens.clone());
        assert_ne!(ch.root(), lean.root(), "operation {k}");
        assert_eq!(play(&lean, &ch), Loser::B, "operation {k}: the cheater loses");
        assert_eq!(play(&ch, &lean), Loser::A, "operation {k}: the cheater loses");
    }
}

#[test]
fn a_lean_prover_that_cannot_reproduce_its_roots_answers_nothing() {
    let c = &shapes()[0];
    let mut g = model_full(c, 261);
    g.accelerate().unwrap();
    g.check().unwrap();
    let model = Arc::new(g);
    let w = Arc::new(model.weights_tree());
    let tokens = toks(6, c.vocab, 2);
    let (tensors, mut roots, held) = run_lean_traced(&model, &tokens, false).unwrap().unwrap();
    roots[2][0] ^= 1; // a commitment that the program does not give
    let lean = Prover::shared_lean(model.clone(), w, tensors, roots, held, tokens);
    assert!(lean.evidence(3, 0).is_err());
    assert!(lean.open_span(1, 0, 4).is_err(), "the tensor that was not kept is not served");
}

#[test]
fn a_generation_that_keeps_the_trace_on_the_card_is_the_cpu_generation_at_any_length() {
    // the rows of the earlier tokens come from the run the card kept, the new rows from the card: every step root and every token is the CPU's, for prompts of 1 token up
    // to a few dozen, with a sampler too, and a dispute at a step of such a generation is answered by a trace computed again
    for (i, c) in shapes().iter().enumerate().take(3) {
        let (cpu, mut gpu) = (model_full(c, 300 + i as u64), model_full(c, 300 + i as u64));
        gpu.accelerate().unwrap();
        let (cpu, gpu) = (Arc::new(cpu), Arc::new(gpu));
        let w = Arc::new(cpu.weights_tree());
        for plen in [1usize, 2, 7, 20] {
            let prompt = toks(plen, c.vocab, 11 + plen as u64);
            let steps = (c.maxt - plen - 1).min(10) as u32;
            let a = Prover::generate(cpu.clone(), w.clone(), prompt.clone(), steps, None, None).unwrap();
            let before = vearl_core::int16gpu::dev_prefix_runs();
            let b = Prover::generate(gpu.clone(), w.clone(), prompt.clone(), steps, None, None).unwrap();
            assert!(steps < 2 || vearl_core::int16gpu::dev_prefix_runs() > before, "shape {i}, prompt {plen}: the steps did not use the run the card kept");
            assert_eq!(a.claim().unwrap().tokens, b.claim().unwrap().tokens, "shape {i}, prompt {plen}");
            assert_eq!(a.claim().unwrap().steps_root, b.claim().unwrap().steps_root, "shape {i}, prompt {plen}");
            assert_eq!(a.root(), b.root(), "shape {i}, prompt {plen}");
        }
    }
}

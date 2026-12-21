//! The streaming mode of the whole-program GPU run (the tensors do not all fit in the memory of the card): same values as the CPU. Alone in its file
//! because it sets a process-wide pool size. Needs an NVIDIA GPU (`cargo test --release --features gpu --test infer_gpu_stream`).
#![cfg(feature = "gpu")]
use std::sync::{Arc, Mutex};

/// The pool size is process-wide: the two tests that set it must not overlap.
static POOL: Mutex<()> = Mutex::new(());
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
fn a_card_too_small_for_all_the_tensors_streams_them_and_gives_the_same_values() {
    let _one_at_a_time = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let mut streamed = 0;
    // the pool is just big enough for the tensors that are alive at the same time: the others are given back as soon as nobody reads them
    for (i, c) in shapes().iter().enumerate().take(3) {
        let cpu = model_full(c, 51 + i as u64);
        let mut gpu = model_full(c, 51 + i as u64);
        gpu.accelerate().unwrap();
        for n in [2usize, 17, 33, c.maxt - 1] {
            let input = Input::Tokens(toks(n, c.vocab, 200 + n as u64));
            let want = run_input(&cpu, &input, &mut |_, _, v| v).unwrap();
            let total: usize = want.iter().map(|t| t.len()).sum();
            // a pool of a third of the tensors, but never smaller than 4 of the biggest ones (the live ones at a time); smaller pools are covered below
            let biggest = want.iter().map(|t| t.len()).max().unwrap();
            for pool_values in [(total / 3).max(4 * biggest)] {
                if pool_values >= total {
                    continue;
                }
                vearl_core::int16gpu::set_pool_limit_for_tests(2 * pool_values as u64);
                let before = vearl_core::int16gpu::ops_done();
                let got = run_honest(&gpu, &input).unwrap();
                let on_card = vearl_core::int16gpu::ops_done() - before >= cpu.program.ops.len() as u64;
                vearl_core::int16gpu::set_pool_limit_for_tests(0);
                assert!(got == want, "shape {i}, {n} tokens, pool {pool_values}: the values differ");
                assert!(on_card, "shape {i}, {n} tokens, pool {pool_values} of {total}: the run fell back to the CPU instead of streaming");
                streamed += 1;
            }
        }
    }
    assert!(streamed >= 3, "the streaming mode was exercised only {streamed} times");
}

#[test]
fn a_pool_that_is_too_small_makes_the_run_fall_back_to_the_cpu_with_the_same_values() {
    let _one_at_a_time = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let c = &shapes()[1];
    let cpu = model_full(c, 61);
    let mut gpu = model_full(c, 61);
    gpu.accelerate().unwrap();
    let input = Input::Tokens(toks(20, c.vocab, 9));
    let want = run_input(&cpu, &input, &mut |_, _, v| v).unwrap();
    vearl_core::int16gpu::set_pool_limit_for_tests(64); // 32 values: nothing fits
    let got = run_honest(&gpu, &input).unwrap();
    vearl_core::int16gpu::set_pool_limit_for_tests(0);
    assert!(got == want);
}

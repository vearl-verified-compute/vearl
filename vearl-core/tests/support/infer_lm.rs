//! A small language model in the verified format (token embedding, one attention block, a head giving ONE row of logits), shared by the
//! generation tests (infer_gen.rs, infer_gen_state.rs).
#![allow(dead_code)]
use vearl_core::crypto::*;
use vearl_core::infer::*;

const D: usize = 64;
const HEADS: usize = 4;
const KV: usize = 2;
const HD: usize = 16;
pub const VOCAB: usize = 50;
const MAXT: usize = 40;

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

pub fn model() -> Model {
    let mut rng = Rng(0xC0FFEE_1234_5678);
    let mut mat = |rows: usize, cols: usize| WMat {
        rows,
        cols,
        w: (0..rows * cols).map(|_| rng.range(-127, 127) as i8).collect(),
        m: (0..rows).map(|_| rng.range(2000, 9000) as u16).collect(),
        s: (0..rows).map(|_| rng.range(24, 28) as u8).collect(),
    };
    let mats = vec![mat(D, D), mat(KV * HD, D), mat(KV * HD, D), mat(D, D), mat(VOCAB, D)]; // q, k, v, o, head
    let half = HD / 2;
    let (mut cos, mut sin) = (vec![], vec![]);
    for t in 0..MAXT {
        for i in 0..half {
            let a = t as f64 * 0.31 / (1.0 + i as f64);
            cos.push((16384.0 * a.cos()).round() as i16);
            sin.push((16384.0 * a.sin()).round() as i16);
        }
    }
    let mut r2 = Rng(99);
    let embed: Vec<i16> = (0..VOCAB * D).map(|_| r2.range(-9000, 9000) as i16).collect();
    let bias: Vec<i16> = (0..VOCAB as i64).map(|i| (i * 211 - 4000) as i16).collect();
    let tables = vec![cos, sin, embed, bias];
    let program = Program {
        ops: vec![
            Op::EmbedT { table: 2, cols: D as u32 },                                                          // 0 words
            Op::Rms { x: 0, group: D as u32, gain: vec![300] },                                               // 1
            Op::Linear { x: 1, w: 0 },                                                                        // 2 q
            Op::Linear { x: 1, w: 1 },                                                                        // 3 k
            Op::Linear { x: 1, w: 2 },                                                                        // 4 v
            Op::Rms { x: 2, group: HD as u32, gain: (0..HD as i64).map(|i| 250 + 3 * i).collect() },          // 5 q norm per head
            Op::Rms { x: 3, group: HD as u32, gain: (0..HD as i64).map(|i| 260 + 2 * i).collect() },          // 6 k norm per head
            Op::Rope { x: 5, head: HD as u32, cos: 0, sin: 1 },                                               // 7
            Op::Rope { x: 6, head: HD as u32, cos: 0, sin: 1 },                                               // 8
            Op::Scores { q: 7, k: 8, heads: HEADS as u32, kv_heads: KV as u32, hd: HD as u32, m: 900, s: 20 }, // 9
            Op::Softmax { x: 9, m: 40, s: 8, causal: true },                                                  // 10
            Op::Transpose { x: 4 },                                                                           // 11
            Op::Context { p: 10, vt: 11, heads: HEADS as u32, kv_heads: KV as u32, hd: HD as u32, m: 16000, s: 15 }, // 12
            Op::Linear { x: 12, w: 3 },                                                                       // 13
            Op::Add { a: 0, b: 13, ma: 20000, mb: 20000, s: 15 },                                            // 14
            Op::LastRow { x: 14 },                                                                            // 15
            Op::Rms { x: 15, group: D as u32, gain: vec![300] },                                              // 16
            Op::Linear { x: 16, w: 4 },                                                                       // 17 logits
            Op::Bias { x: 17, table: 3 },                                                                     // 18
        ],
        mats: mats.iter().map(|m| MatSpec { rows: m.rows as u32, cols: m.cols as u32 }).collect(),
        tables: tables.iter().map(|t| TableSpec { len: t.len() as u32, root: tensor_root(t) }).collect(),
    };
    Model::new(program, mats, tables)
}

pub fn toks(n: usize) -> Vec<u32> {
    let mut r = Rng(5);
    (0..n).map(|_| r.range(0, VOCAB as i64 - 1) as u32).collect()
}



//! A small model with every operation kind, whose first operation embeds public tokens (shared by the infer tests).
#![allow(dead_code)]
use vearl_core::crypto::*;
use vearl_core::infer::*;

pub const MAXT: usize = 40; // positions of the Rope tables
pub const D: usize = 64;

pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() % (hi - lo + 1) as u64) as i64
    }
}

pub fn token_model() -> Model {
    let mut rng = Rng(0x9E3779B97F4A7C15);
    let mut mat = |rows: usize, cols: usize, m_lo: i64, m_hi: i64, s_lo: i64, s_hi: i64| WMat {
        rows,
        cols,
        w: (0..rows * cols).map(|_| rng.range(-127, 127) as i8).collect(),
        m: (0..rows).map(|_| rng.range(m_lo, m_hi) as u16).collect(),
        s: (0..rows).map(|_| rng.range(s_lo, s_hi) as u8).collect(),
    };
    let mats = vec![mat(D, D, 2000, 9000, 24, 28), mat(32, D, 2000, 9000, 24, 28), mat(50, D, 20000, 32000, 10, 10)];
    let half = 16;
    let (mut cos, mut sin) = (vec![], vec![]);
    for t in 0..MAXT {
        for i in 0..half {
            let a = t as f64 * 0.37 / (1.0 + i as f64);
            cos.push((16384.0 * a.cos()).round() as i16);
            sin.push((16384.0 * a.sin()).round() as i16);
        }
    }
    let lut: Vec<i16> = (0..65536i32).map(|i| ((i - 32768) / 2) as i16).collect();
    let tables = vec![cos, sin, lut];
    let program = Program {
        ops: vec![
            Op::Embed { mat: 2 },
            Op::Rms { x: 0, group: D as u32, gain: (0..D as i64).map(|i| 300 + 7 * i).collect() },
            Op::Linear { x: 1, w: 0 },
            Op::Rope { x: 2, head: 32, cos: 0, sin: 1 },
            Op::MatMulT { a: 3, b: 3, m: 900, s: 22 },
            Op::Softmax { x: 4, m: 40, s: 8, causal: true },
            Op::Lut { x: 2, table: 2 },
            Op::Mul { a: 6, b: 2, m: 1000, s: 20 },
            Op::Add { a: 7, b: 1, ma: 20000, mb: 20000, s: 15 },
            Op::Linear { x: 8, w: 1 },
        ],
        mats: mats.iter().map(|m| MatSpec { rows: m.rows as u32, cols: m.cols as u32 }).collect(),
        tables: tables.iter().map(|t| TableSpec { len: t.len() as u32, root: tensor_root(t) }).collect(),
    };
    Model::new(program, mats, tables)
}

pub fn tokens(n: usize, seed: u64) -> Vec<u32> {
    let mut r = Rng(seed);
    (0..n).map(|_| r.range(0, 49) as u32).collect()
}

pub fn bump(v: i16) -> i16 {
    if v >= 32766 {
        v - 1
    } else {
        v + 1
    }
}

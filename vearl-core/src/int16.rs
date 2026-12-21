//! The 16-bit integer operations for large models (draft, docs/23): what a JUDGE needs to recompute one disputed output.
//!
//! NOT part of consensus yet: no transaction refers to this module. Second implementation of `tools/int16_ops.py`, in the
//! language of the chain; `tests/int16.rs` checks both against the same vectors. Every function is pure integer arithmetic,
//! refuses parameters outside the bounds that keep 64-bit arithmetic exact, and costs at most one row or one group.

use crate::prog::isqrt;

#[path = "int16_exp2.rs"]
mod exp2;
pub use exp2::EXP2_Q30;

/// Largest magnitude of an activation.
pub const LIM: i64 = 32767;
/// Longest row, column or group an operation may read (keeps every sum below 2^63).
pub const MAX_LEN: usize = 1 << 16;
/// Largest per-feature gain of a normalisation.
pub const MAX_GAIN: i64 = 1 << 40;
const EXP_CUT: i64 = 24 * 256;

pub type Res<T> = Result<T, &'static str>;

fn act(v: i16) -> Res<i64> {
    if v == i16::MIN {
        return Err("activation outside [-32767, 32767]");
    }
    Ok(v as i64)
}

fn weight(w: i8) -> Res<i64> {
    if w == i8::MIN {
        return Err("weight outside [-127, 127]");
    }
    Ok(w as i64)
}

fn params(m: u16, s: u8) -> Res<(i64, u32)> {
    if m > 32767 || s == 0 || s > 62 {
        return Err("multiplier above 32767 or shift outside 1..=62");
    }
    Ok((m as i64, s as u32))
}

fn len(n: usize) -> Res<()> {
    if n == 0 || n > MAX_LEN {
        return Err("empty or oversized row");
    }
    Ok(())
}

/// Rounding half up: floor((v + 2^(s-1)) / 2^s), s >= 1.
fn rhu(v: i64, s: u32) -> i64 {
    (v + (1i64 << (s - 1))) >> s
}

fn sat(v: i64) -> i16 {
    v.clamp(-LIM, LIM) as i16
}

/// Nearest integer of a / r, halves upward, r > 0.
fn rdiv(a: i64, r: i64) -> i64 {
    (2 * a + r).div_euclid(2 * r)
}

/// One output of a product with a weight matrix: sat(rhu(m * sum_k w[k] x[k], s)).
pub fn linear_cell(w_row: &[i8], x: &[i16], m: u16, s: u8) -> Res<i16> {
    let (m, s) = params(m, s)?;
    len(x.len())?;
    if w_row.len() != x.len() {
        return Err("lengths differ");
    }
    let mut z = 0i64;
    for (w, v) in w_row.iter().zip(x) {
        z += weight(*w)? * act(*v)?;
    }
    Ok(sat(rhu(z * m, s)))
}

/// One output of a product of two activations: sat(rhu(m * sum_k a[k] b[k], s)).
pub fn matmul_cell(a_row: &[i16], b_col: &[i16], m: u16, s: u8) -> Res<i16> {
    let (m, s) = params(m, s)?;
    len(a_row.len())?;
    if a_row.len() != b_col.len() {
        return Err("lengths differ");
    }
    let mut z = 0i64;
    for (a, b) in a_row.iter().zip(b_col) {
        z += act(*a)? * act(*b)?;
    }
    Ok(sat(rhu(z * m, s)))
}

/// One group of an RMS normalisation: r = max(1, isqrt(floor(sum v^2 * 65536 / group))), out = sat(nearest(v * gain / r)).
/// `gain` has one entry per feature of the group, or a single entry for all of them.
pub fn rmsnorm_group(v: &[i16], gain: &[i64]) -> Res<Vec<i16>> {
    len(v.len())?;
    if gain.len() != 1 && gain.len() != v.len() {
        return Err("one gain per feature, or a single one");
    }
    if gain.iter().any(|g| g.unsigned_abs() > MAX_GAIN as u64) {
        return Err("gain out of range");
    }
    let mut sq = 0i64;
    for x in v {
        let x = act(*x)?;
        sq += x * x;
    }
    let r = isqrt(((sq as u64) << 16) / v.len() as u64).max(1) as i64;
    Ok(v.iter().enumerate().map(|(i, x)| sat(rdiv(*x as i64 * gain[if gain.len() == 1 { 0 } else { i }], r))).collect())
}

/// The rotary position embedding of one head of one token; `cos`, `sin`: half a head each, in units of 2^-14.
pub fn rope_head(x: &[i16], cos: &[i16], sin: &[i16]) -> Res<Vec<i16>> {
    len(x.len())?;
    let half = x.len() / 2;
    if x.len() % 2 != 0 || cos.len() != half || sin.len() != half {
        return Err("lengths differ");
    }
    if cos.iter().chain(sin).any(|c| c.unsigned_abs() > 16384) {
        return Err("table value above 1");
    }
    let mut out = vec![0i16; x.len()];
    for i in 0..half {
        let (a, b, c, d) = (act(x[i])?, act(x[half + i])?, cos[i] as i64, sin[i] as i64);
        out[i] = sat(rhu(a * c - b * d, 14));
        out[half + i] = sat(rhu(b * c + a * d, 14));
    }
    Ok(out)
}

/// The integer softmax of one query over the keys it sees (for causal attention: the keys 0..=q).
pub fn softmax_row(scores: &[i16], m: u16, s: u8) -> Res<Vec<i16>> {
    let (m, s) = params(m, s)?;
    len(scores.len())?;
    let mut top = i64::MIN;
    for v in scores {
        top = top.max(act(*v)?);
    }
    let e: Vec<i64> = scores
        .iter()
        .map(|v| {
            let idx = rhu((top - *v as i64) * m, s);
            if idx < EXP_CUT {
                EXP2_Q30[(idx & 255) as usize] >> (idx >> 8)
            } else {
                0
            }
        })
        .collect();
    let sum: i64 = e.iter().sum(); // at least 2^30: the largest score gives idx = 0
    Ok(e.iter().map(|x| rdiv(x * LIM, sum) as i16).collect())
}

/// Tabulated activation function: table[x + 32768], 65,536 entries.
pub fn lut(table: &[i16], x: i16) -> Res<i16> {
    if table.len() != 1 << 16 {
        return Err("a table has 65536 entries");
    }
    Ok(table[(act(x)? + 32768) as usize])
}

/// Product of two activations: sat(rhu(a * b * m, s)).
pub fn mul_cell(a: i16, b: i16, m: u16, s: u8) -> Res<i16> {
    let (m, s) = params(m, s)?;
    Ok(sat(rhu(act(a)? * act(b)? * m, s)))
}

/// Sum of two activations of different scales: sat(rhu(a * ma + b * mb, s)).
pub fn add_cell(a: i16, b: i16, ma: u16, mb: u16, s: u8) -> Res<i16> {
    let (ma, s) = params(ma, s)?;
    let (mb, _) = params(mb, 1)?;
    Ok(sat(rhu(act(a)? * ma + act(b)? * mb, s)))
}

/// The last step of every product: sat(rhu(z * m, s)) from the exact sum `z` (bulk execution; same arithmetic as `linear_cell`).
pub fn scale_sat(z: i64, m: u16, s: u8) -> Res<i16> {
    let (m, s) = params(m, s)?;
    Ok(sat(rhu(z * m, s)))
}

/// Exact dot product of an int8 row with an int16 row (both already checked to avoid -128 / -32768): blocks of 256 terms fit in 32 bits.
pub fn dot_i8_i16(w: &[i8], x: &[i16]) -> i64 {
    let mut tot = 0i64;
    for (wc, xc) in w.chunks(256).zip(x.chunks(256)) {
        // 256 products of an int8 and an int16 (at most 127 * 32,767) sum to less than 2^31: no overflow is possible, so the wrapping operations
        // say what they are (and keep `overflow-checks` from getting in the way of the vectorised loop)
        let mut a = 0i32;
        for (p, q) in wc.iter().zip(xc) {
            a = a.wrapping_add((*p as i32).wrapping_mul(*q as i32));
        }
        tot += a as i64;
    }
    tot
}

/// Exact dot product of two int16 rows (already checked to avoid -32768).
pub fn dot_i16(a: &[i16], b: &[i16]) -> i64 {
    // |product| < 2^30 and a row has at most 65,536 terms: the sum stays far below 2^63
    a.iter().zip(b).fold(0i64, |t, (p, q)| t.wrapping_add((*p as i64).wrapping_mul(*q as i64)))
}

/// True when a slice holds the forbidden value -32768.
pub fn has_min(v: &[i16]) -> bool {
    // no early exit inside a block: the loop is vectorised (tensors of tens of millions of values are scanned)
    v.chunks(4096).any(|c| c.iter().fold(false, |found, x| found | (*x == i16::MIN)))
}

/// A bias added to an activation of the same scale: sat(a + b).
pub fn bias_cell(a: i16, b: i16) -> Res<i16> {
    Ok(sat(act(a)? + act(b)?))
}

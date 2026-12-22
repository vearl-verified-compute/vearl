//! Large-model inference verified by re-execution and, when two executions disagree, by a dispute that ends on ONE
//! operation judged by the chain (docs/24). Draft: NOT part of consensus yet, no transaction refers to this module.
//!
//! What is here, all pure integer arithmetic and hashing:
//!   - `Program`: the architecture of a model as a list of 16-bit integer operations (docs/23), small enough for a chain;
//!   - `Model`: the program plus its weights (int8 rows with a multiplier and a shift) and side tables (Rope, activation functions);
//!   - `run`: the reference execution; every operation output is a tensor committed by a Merkle root over chunks of 1,024 values;
//!   - `Trace`: the Merkle tree over those tensor roots, in operation order: its root is what an executor publishes;
//!   - `Dispute`: the game between two executors whose trace roots differ. It walks down the trace tree, then down the tensor
//!     tree of the first differing operation, then compares one chunk, and ends with the recomputation of one cell by the same
//!     code as the reference execution (the judge reads only what the parties opened against committed roots);
//!   - `Prover`: the honest behaviour of an executor in that game (the worker side, used by the tests).

use crate::relock::Relock;
use crate::crypto::*;
use crate::int16;
use serde::{Deserialize, Serialize};
use std::sync::{Arc, Mutex};

/// Values per leaf of a tensor tree.
pub const CHUNK: usize = 1024;
pub const MAX_OPS: usize = 1 << 16;
/// Largest tensor (values): keeps every index in 32 bits.
pub const MAX_TENSOR: usize = 1 << 28;
pub const LUT_LEN: usize = 1 << 16;

pub type Res<T> = Result<T, String>;

fn bad<T>(m: &str) -> Res<T> {
    Err(m.to_string())
}

fn ie(e: &'static str) -> String {
    e.to_string()
}

// ------------------------------------------------------------------ the program

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub enum Op {
    /// An input tensor fixed by the job and known to the chain (development and small models).
    Input { rows: u32, cols: u32 },
    /// The tokens of the job (public, on chain) embedded through row `token` of matrix `mat`:
    /// out[t][c] = linear_cell([row[c]], [1], m, s) with the multiplier and shift of that row. One row per token.
    Embed { mat: u32 },
    /// out[t][n] = linear_cell(row n of matrix `w`, x[t]); the multiplier and the shift belong to the weight row.
    Linear { x: u32, w: u32 },
    /// out[i][j] = matmul_cell(a[i], b[j]): `b` holds the columns as rows (transposed).
    MatMulT { a: u32, b: u32, m: u16, s: u8 },
    /// Per token, groups of `group` features; `gain` has `group` entries or one.
    Rms { x: u32, group: u32, gain: Vec<i64> },
    /// Per head of size `head`; tables `cos`, `sin` hold `rows * head / 2` entries (one row of half a head per token).
    Rope { x: u32, head: u32, cos: u32, sin: u32 },
    /// Per row; causal: the row r belongs to token t = r % columns, sees columns 0..=t and the others are 0 (the rows of several heads are stacked).
    Softmax { x: u32, m: u16, s: u8, causal: bool },
    Lut { x: u32, table: u32 },
    Mul { a: u32, b: u32, m: u16, s: u8 },
    Add { a: u32, b: u32, ma: u16, mb: u16, s: u8 },
    /// Like `Embed` with the word vectors in a side table of int16 values (`vocab * cols` entries): out[t][c] = table[token * cols + c].
    EmbedT { table: u32, cols: u32 },
    /// Attention scores of every head: `q` is (T, heads*hd), `k` is (T, kv_heads*hd) (several query heads share a key head);
    /// out is (heads*T, T): row h*T + i, column j = matmul_cell(q[i] of head h, k[j] of head h / (heads/kv_heads)).
    Scores { q: u32, k: u32, heads: u32, kv_heads: u32, hd: u32, m: u16, s: u8 },
    /// Attention context of every head: `p` is (heads*T, T), `vt` is the TRANSPOSED values (kv_heads*hd, T); out is (T, heads*hd):
    /// out[i][h*hd + c] = matmul_cell(p[h*T + i], vt[(h / (heads/kv_heads))*hd + c]).
    Context { p: u32, vt: u32, heads: u32, kv_heads: u32, hd: u32, m: u16, s: u8 },
    /// out[j][i] = x[i][j].
    Transpose { x: u32 },
    /// The last row of `x` (the state of the last token): out is (1, cols).
    LastRow { x: u32 },
    /// out[t][c] = sat(x[t][c] + table[c]): a bias vector in the units of the output (`table` has one entry per column).
    Bias { x: u32, table: u32 },
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct MatSpec {
    pub rows: u32,
    pub cols: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct TableSpec {
    pub len: u32,
    /// `tensor_root` of the values.
    pub root: Hash,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Program {
    pub ops: Vec<Op>,
    pub mats: Vec<MatSpec>,
    pub tables: Vec<TableSpec>,
}

impl Program {
    pub fn arch_hash(&self) -> Hash {
        h("vearl/infer/arch/v1", &[&bincode::serialize(self).expect("program")])
    }

    /// Number of words of the vocabulary when the program starts from tokens (0 otherwise).
    pub fn vocab(&self) -> usize {
        match self.ops.first() {
            Some(Op::Embed { mat }) => self.mats.get(*mat as usize).map_or(0, |m| m.rows as usize),
            Some(Op::EmbedT { table, cols }) => self.tables.get(*table as usize).map_or(0, |t| (t.len / cols) as usize),
            _ => 0,
        }
    }

    /// Multiply-accumulates of one execution on `t_in` tokens (the matrix products: linear layers, attention scores and context). It is
    /// what a job costs an executor, up to a small factor: the chain prices a job from it (`inferjob::floor_price`).
    pub fn macs_for(&self, t_in: usize) -> Res<u64> {
        let sh = self.shapes_for(t_in)?;
        let mut total: u128 = 0;
        for (k, op) in self.ops.iter().enumerate() {
            let (r, c) = sh[k];
            total += match op {
                Op::Linear { w, .. } => (r as u128) * (c as u128) * (self.mats[*w as usize].cols as u128),
                Op::MatMulT { a, .. } => (r as u128) * (c as u128) * (sh[*a as usize].1 as u128),
                Op::Scores { hd, .. } => (r as u128) * (c as u128) * (*hd as u128),
                Op::Context { p, .. } => (r as u128) * (c as u128) * (sh[*p as usize].1 as u128),
                _ => 0,
            };
        }
        Ok(total.min(u64::MAX as u128) as u64)
    }

    pub fn total_rows(&self) -> usize {
        self.mats.iter().map(|m| m.rows as usize).sum()
    }

    pub fn row_base(&self, mat: usize) -> usize {
        self.mats[..mat].iter().map(|m| m.rows as usize).sum()
    }

    /// Shape (rows, cols) of the output of every operation; refuses a program that reads an operation not yet computed,
    /// that mixes incompatible shapes or that exceeds the bounds.
    pub fn shapes(&self) -> Res<Vec<(usize, usize)>> {
        self.shapes_for(0)
    }

    /// Like `shapes` for a job of `t_in` tokens (ignored when the first operation is a fixed `Input`).
    pub fn shapes_for(&self, t_in: usize) -> Res<Vec<(usize, usize)>> {
        if self.ops.is_empty() || self.ops.len() > MAX_OPS {
            return bad("a program has 1 to 65,536 operations");
        }
        if !matches!(self.ops[0], Op::Input { .. } | Op::Embed { .. } | Op::EmbedT { .. }) {
            return bad("the first operation is the input");
        }
        let mut sh: Vec<(usize, usize)> = Vec::with_capacity(self.ops.len());
        for (k, op) in self.ops.iter().enumerate() {
            let get = |i: u32| -> Res<(usize, usize)> {
                if (i as usize) >= k {
                    return bad("an operation reads one that is not computed yet");
                }
                Ok(sh[i as usize])
            };
            let s = match op {
                Op::Input { rows, cols } => {
                    if k != 0 {
                        return bad("only the first operation is the input");
                    }
                    (*rows as usize, *cols as usize)
                }
                Op::Embed { mat } => {
                    if k != 0 {
                        return bad("only the first operation is the input");
                    }
                    let m = self.mats.get(*mat as usize).ok_or_else(|| "no such matrix".to_string())?;
                    (t_in, m.cols as usize)
                }
                Op::EmbedT { table, cols } => {
                    if k != 0 {
                        return bad("only the first operation is the input");
                    }
                    let spec = self.tables.get(*table as usize).ok_or_else(|| "no such table".to_string())?;
                    if *cols == 0 || *cols as usize > int16::MAX_LEN || spec.len % *cols != 0 || spec.len == 0 {
                        return bad("embed: the table holds whole rows");
                    }
                    (t_in, *cols as usize)
                }
                Op::Linear { x, w } => {
                    let (t, kk) = get(*x)?;
                    let m = self.mats.get(*w as usize).ok_or_else(|| "no such matrix".to_string())?;
                    if m.cols as usize != kk {
                        return bad("linear: the matrix and the input do not match");
                    }
                    (t, m.rows as usize)
                }
                Op::MatMulT { a, b, m, s } => {
                    let (t, ka) = get(*a)?;
                    let (n, kb) = get(*b)?;
                    if ka != kb || *m > 32767 || *s == 0 || *s > 62 {
                        return bad("matmul: shapes or parameters");
                    }
                    (t, n)
                }
                Op::Transpose { x } => {
                    let (r, c) = get(*x)?;
                    (c, r)
                }
                Op::LastRow { x } => (1, get(*x)?.1),
                Op::Bias { x, table } => {
                    let sx = get(*x)?;
                    let spec = self.tables.get(*table as usize).ok_or_else(|| "no such table".to_string())?;
                    if spec.len as usize != sx.1 {
                        return bad("bias: one entry per column");
                    }
                    sx
                }
                Op::Scores { q, k: kx, heads, kv_heads, hd, m, s } => {
                    let ((t, dq), (t2, dk)) = (get(*q)?, get(*kx)?);
                    let (h, kv, d) = (*heads as usize, *kv_heads as usize, *hd as usize);
                    if h == 0 || kv == 0 || h % kv != 0 || d == 0 || d > int16::MAX_LEN || t != t2 || dq != h * d || dk != kv * d || *m > 32767 || *s == 0 || *s > 62 {
                        return bad("scores: shapes or parameters");
                    }
                    (h * t, t)
                }
                Op::Context { p, vt, heads, kv_heads, hd, m, s } => {
                    let ((rows, t), (vr, vc)) = (get(*p)?, get(*vt)?);
                    let (h, kv, d) = (*heads as usize, *kv_heads as usize, *hd as usize);
                    if h == 0 || kv == 0 || h % kv != 0 || d == 0 || rows != h * t || vr != kv * d || vc != t || t > int16::MAX_LEN || *m > 32767 || *s == 0 || *s > 62 {
                        return bad("context: shapes or parameters");
                    }
                    (t, h * d)
                }
                Op::Rms { x, group, gain } => {
                    let (t, d) = get(*x)?;
                    let g = *group as usize;
                    if g == 0 || d % g != 0 || (gain.len() != 1 && gain.len() != g) || gain.iter().any(|v| v.unsigned_abs() > int16::MAX_GAIN as u64) {
                        return bad("rms: group or gain");
                    }
                    (t, d)
                }
                Op::Rope { x, head, cos, sin } => {
                    let (t, d) = get(*x)?;
                    let hd = *head as usize;
                    if hd == 0 || hd % 2 != 0 || d % hd != 0 {
                        return bad("rope: head size");
                    }
                    for tb in [cos, sin] {
                        let spec = self.tables.get(*tb as usize).ok_or_else(|| "no such table".to_string())?;
                        if (spec.len as usize) < t * hd / 2 {
                            return bad("rope: a table has one row of half a head per token position");
                        }
                    }
                    (t, d)
                }
                Op::Softmax { x, m, s, causal } => {
                    let (t, c) = get(*x)?;
                    if *m > 32767 || *s == 0 || *s > 62 || (*causal && t > c && t % c != 0) {
                        return bad("softmax: parameters");
                    }
                    (t, c)
                }
                Op::Lut { x, table } => {
                    let sx = get(*x)?;
                    let spec = self.tables.get(*table as usize).ok_or_else(|| "no such table".to_string())?;
                    if spec.len as usize != LUT_LEN {
                        return bad("a lookup table has 65,536 entries");
                    }
                    sx
                }
                Op::Mul { a, b, m, s } => {
                    let (sa, sb) = (get(*a)?, get(*b)?);
                    if sa != sb || *m > 32767 || *s == 0 || *s > 62 {
                        return bad("mul: shapes or parameters");
                    }
                    sa
                }
                Op::Add { a, b, ma, mb, s } => {
                    let (sa, sb) = (get(*a)?, get(*b)?);
                    if sa != sb || *ma > 32767 || *mb > 32767 || *s == 0 || *s > 62 {
                        return bad("add: shapes or parameters");
                    }
                    sa
                }
            };
            if s.0 == 0 || s.1 == 0 || s.0.checked_mul(s.1).map_or(true, |n| n > MAX_TENSOR) {
                return bad("an empty or oversized tensor");
            }
            sh.push(s);
        }
        for m in &self.mats {
            if m.rows == 0 || m.cols == 0 || m.cols as usize > int16::MAX_LEN {
                return bad("a matrix row has 1 to 65,536 entries");
            }
        }
        Ok(sh)
    }
}

// ------------------------------------------------------------------ weights, tables, commitments

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WMat {
    pub rows: usize,
    pub cols: usize,
    pub w: Vec<i8>,
    pub m: Vec<u16>,
    pub s: Vec<u8>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Model {
    pub program: Program,
    pub mats: Vec<WMat>,
    pub tables: Vec<Vec<i16>>,
    /// Set by `accelerate` (a GPU holding a copy of these weights): the model must not be changed afterwards.
    #[serde(skip)]
    pub(crate) accel: Option<Arc<dyn Accel>>,
}

/// A faster execution of the heavy operations (`int16gpu`). It must give exactly the values of the CPU code below: an executor that
/// commits one different value loses its stake.
pub trait Accel: Send + Sync + std::fmt::Debug {
    /// The whole output of operation `k`, the rows before `first_row` excepted (the caller has them from the run before and copies
    /// them); `None`: not handled here, the CPU computes it.
    fn compute(&self, model: &Model, shapes: &[(usize, usize)], k: usize, tensors: &[Vec<i16>], first_row: usize) -> Option<Res<Vec<i16>>>;

    /// EVERY tensor of the program for a token input, computed on the card without going back to the CPU between operations; `None`: the program
    /// or the run is not one this implementation takes (an operation it does not know, a forbidden value, not enough memory), the CPU runs it.
    /// `first_row[k]`: the rows of tensor `k` before it are not computed on the card: they are the first `first_row[k]` rows of tensor `k` of `prev`
    /// (the run before), which the implementation copies itself, while the card computes (`prev` is `Some` whenever a `first_row` is not 0).
    fn run_all(&self, _model: &Model, _shapes: &[(usize, usize)], _tokens: &[u32], _first_row: &[usize], _prev: Option<&[Vec<i16>]>) -> Option<RunAll> {
        None
    }

    /// Like `run_all` for a program started from tokens, but only the tensors with `keep[k]` come back to the host (the others are empty vectors); the Merkle
    /// roots of ALL the tensors, hashed on the card, come back, and without them the answer is `None` (a lean run with nothing to commit to is useless).
    /// The caller can compute the dropped tensors again, bit for bit, when a dispute needs them.
    /// `retain`: the run is a step of a generation, the next one will be this run plus a token: the card keeps this run's tensors for it (until `release`).
    fn run_lean(&self, _model: &Model, _shapes: &[(usize, usize)], _tokens: &[u32], _keep: &[bool], _retain: bool) -> Option<RunAll> {
        None
    }

    /// Gives back what the card kept between two lean runs (the run before of a generation): called when the generation is over.
    fn release(&self) {}
}

/// What a card gives back for a whole program: the tensors and, when it hashed them, the Merkle root of every tensor (`roots[k]` is `tensor_root` of tensor
/// `k`, exactly what the CPU computes; `Trace::from_roots` builds the trace from them, and a count that does not match is not used).
pub struct RunAll {
    pub tensors: Vec<Vec<i16>>,
    pub roots: Option<Vec<Hash>>,
}

fn weight_leaf(global_row: usize, mat: usize, row: usize, m: u16, s: u8, data: &[i8]) -> Hash {
    let mut b = Vec::with_capacity(11 + data.len());
    b.extend_from_slice(&(mat as u32).to_le_bytes());
    b.extend_from_slice(&(row as u32).to_le_bytes());
    b.extend_from_slice(&m.to_le_bytes());
    b.push(s);
    b.extend(data.iter().map(|v| *v as u8));
    leaf_hash(global_row as u64, &b)
}

pub fn n_chunks(n: usize) -> usize {
    n.div_ceil(CHUNK)
}

fn chunk_len(total: usize, c: usize) -> usize {
    CHUNK.min(total - c * CHUNK)
}

fn chunk_bytes(v: &[i16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn chunk_leaf(c: usize, vals: &[i16]) -> Hash {
    leaf_hash(c as u64, &chunk_bytes(vals))
}

pub fn tensor_tree(vals: &[i16]) -> MerkleTree {
    MerkleTree::new(vals.chunks(CHUNK).enumerate().map(|(c, v)| chunk_leaf(c, v)).collect())
}

pub fn tensor_root(vals: &[i16]) -> Hash {
    MerkleTree::root_of(vals.chunks(CHUNK).enumerate().map(|(c, v)| chunk_leaf(c, v)).collect())
}

pub fn trace_leaf(op: usize, root: &Hash) -> Hash {
    h("vearl/infer/trace/v1", &[&(op as u64).to_le_bytes(), root])
}

/// The leaves (hashes of the chunks) and the root of every tensor of a trace, on all the cores (gigabytes for a long prompt on a large model).
/// `keep[k]`: leaves of the first chunks of tensor `k` that are known already (same values, same chunk numbers): they are not hashed again.
fn tensor_leaves(tensors: &[Vec<i16>], keep: &[&[Hash]]) -> (Vec<Vec<Hash>>, Vec<Hash>) {
    let one = |i: usize| -> (Vec<Hash>, Hash) {
        let t = &tensors[i];
        let mut leaves: Vec<Hash> = keep.get(i).map_or(vec![], |k| k.to_vec());
        for (c, v) in t.chunks(CHUNK).enumerate().skip(leaves.len()) {
            leaves.push(chunk_leaf(c, v));
        }
        let root = MerkleTree::root_of_st(leaves.clone());
        (leaves, root)
    };
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get()).min(32);
    let mut out: Vec<(Vec<Hash>, Hash)> = Vec::with_capacity(tensors.len());
    if cpus == 1 || tensors.iter().map(|t| t.len()).sum::<usize>() < 1 << 18 {
        out.extend((0..tensors.len()).map(one));
    } else {
        let next = std::sync::atomic::AtomicUsize::new(0);
        let mut slots: Vec<Option<(Vec<Hash>, Hash)>> = (0..tensors.len()).map(|_| None).collect();
        std::thread::scope(|sc| {
            let workers: Vec<_> = (0..cpus)
                .map(|_| {
                    sc.spawn(|| {
                        let mut mine = vec![];
                        loop {
                            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if i >= tensors.len() {
                                break;
                            }
                            mine.push((i, one(i)));
                        }
                        mine
                    })
                })
                .collect();
            for w in workers {
                for (i, r) in w.join().expect("a hashing thread failed") {
                    slots[i] = Some(r);
                }
            }
        });
        out.extend(slots.into_iter().map(|s| s.expect("a tensor was not hashed")));
    }
    out.into_iter().unzip()
}

impl Model {
    /// A model file: the program, the weights and the tables in one `bincode` file (small models; the packs of the big ones come later).
    pub fn save(&self, path: &std::path::Path) -> Res<()> {
        std::fs::write(path, bincode::serialize(self).map_err(|e| e.to_string())?).map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn load(path: &std::path::Path) -> Res<Model> {
        let m: Model = bincode::deserialize(&std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?).map_err(|e| e.to_string())?;
        m.check()?;
        Ok(m)
    }

    /// A model on the CPU; `check` says whether the data is what the program says.
    pub fn new(program: Program, mats: Vec<WMat>, tables: Vec<Vec<i16>>) -> Model {
        Model { program, mats, tables, accel: None }
    }

    /// Uses an NVIDIA GPU for the matrix products when this build and this machine have one (the results are the same). The
    /// environment variable `VEARL_INFER_GPU` chooses the device (a CUDA index) or turns it off (`off`).
    pub fn accelerate(&mut self) -> Res<String> {
        let choice = std::env::var("VEARL_INFER_GPU").unwrap_or_default();
        if choice.trim() == "off" {
            return bad("turned off by VEARL_INFER_GPU");
        }
        #[cfg(feature = "gpu")]
        {
            let device = match choice.trim().parse::<usize>() {
                Ok(d) => d,
                Err(_) => *crate::gpu::mining_devices().first().ok_or("no usable GPU")?,
            };
            let gpu = crate::int16gpu::GpuModel::load(self, device)?;
            self.accel = Some(Arc::new(gpu));
            Ok(format!("GPU {device}"))
        }
        #[cfg(not(feature = "gpu"))]
        bad("this build has no GPU support")
    }

    /// Checks that the data is what the program says: sizes, ranges, table roots.
    pub fn check(&self) -> Res<()> {
        self.program.shapes_for(1)?;
        if self.mats.len() != self.program.mats.len() || self.tables.len() != self.program.tables.len() {
            return bad("the data does not match the program");
        }
        for (d, sp) in self.mats.iter().zip(&self.program.mats) {
            if d.rows != sp.rows as usize || d.cols != sp.cols as usize || d.w.len() != d.rows * d.cols || d.m.len() != d.rows || d.s.len() != d.rows {
                return bad("a matrix does not match its specification");
            }
            if d.w.iter().any(|v| *v == i8::MIN) || d.m.iter().any(|m| *m > 32767) || d.s.iter().any(|s| *s == 0 || *s > 62) {
                return bad("a weight, multiplier or shift is out of range");
            }
        }
        for (t, sp) in self.tables.iter().zip(&self.program.tables) {
            if t.len() != sp.len as usize || t.iter().any(|v| *v == i16::MIN) || tensor_root(t) != sp.root {
                return bad("a table does not match its specification");
            }
        }
        Ok(())
    }

    fn weight_leaves(&self) -> Vec<Hash> {
        let mut out = Vec::with_capacity(self.program.total_rows());
        let mut g = 0;
        for (mi, d) in self.mats.iter().enumerate() {
            for r in 0..d.rows {
                out.push(weight_leaf(g, mi, r, d.m[r], d.s[r], &d.w[r * d.cols..(r + 1) * d.cols]));
                g += 1;
            }
        }
        out
    }

    pub fn weights_tree(&self) -> MerkleTree {
        MerkleTree::new(self.weight_leaves())
    }

    pub fn weights_root(&self) -> Hash {
        MerkleTree::root_of(self.weight_leaves())
    }

    /// `model_id = H(arch, weights_root)`.
    pub fn id(&self) -> Hash {
        h("vearl/model/v1", &[&self.program.arch_hash(), &self.weights_root()])
    }
}

// ------------------------------------------------------------------ one cell, read through a `Source`

/// Where the values a cell depends on come from: the executor's tensors (reference execution) or the openings of a party (judge).
pub trait Source {
    /// Token `t` of the job's input (public, on the chain).
    fn token(&mut self, t: usize) -> Res<u32>;
    fn tensor(&mut self, src: usize, lo: usize, len: usize) -> Res<Vec<i16>>;
    fn weight(&mut self, mat: usize, row: usize) -> Res<(Vec<i8>, u16, u8)>;
    fn table(&mut self, id: usize, lo: usize, len: usize) -> Res<Vec<i16>>;
}

/// The value of cell `cell` (row-major) of operation `k`. THIS is the judge: the reference execution calls the same function.
pub fn compute_cell(p: &Program, shapes: &[(usize, usize)], k: usize, cell: usize, s: &mut dyn Source) -> Res<i16> {
    let (rows, cols) = shapes[k];
    if cell >= rows * cols {
        return bad("cell out of the tensor");
    }
    let (t, c) = (cell / cols, cell % cols);
    match &p.ops[k] {
        Op::Input { .. } => bad("the input is not computed"),
        Op::Embed { mat } => {
            let tok = s.token(t)? as usize;
            let (row, m, sh) = s.weight(*mat as usize, tok)?;
            let w = row.get(c..c + 1).ok_or_else(|| "column out of the row".to_string())?;
            int16::linear_cell(w, &[1], m, sh).map_err(ie)
        }
        Op::Linear { x, w } => {
            let kk = shapes[*x as usize].1;
            let xs = s.tensor(*x as usize, t * kk, kk)?;
            let (row, m, sh) = s.weight(*w as usize, c)?;
            int16::linear_cell(&row, &xs, m, sh).map_err(ie)
        }
        Op::MatMulT { a, b, m, s: sh } => {
            let kk = shapes[*a as usize].1;
            let ar = s.tensor(*a as usize, t * kk, kk)?;
            let br = s.tensor(*b as usize, c * kk, kk)?;
            int16::matmul_cell(&ar, &br, *m, *sh).map_err(ie)
        }
        Op::Rms { x, group, gain } => {
            let (g, d) = (*group as usize, cols);
            let v = s.tensor(*x as usize, t * d + (c / g) * g, g)?;
            Ok(int16::rmsnorm_group(&v, gain).map_err(ie)?[c % g])
        }
        Op::Rope { x, head, cos, sin } => {
            let (hd, d) = (*head as usize, cols);
            let half = hd / 2;
            let v = s.tensor(*x as usize, t * d + (c / hd) * hd, hd)?;
            let co = s.table(*cos as usize, t * half, half)?;
            let si = s.table(*sin as usize, t * half, half)?;
            Ok(int16::rope_head(&v, &co, &si).map_err(ie)?[c % hd])
        }
        Op::Softmax { x, m, s: sh, causal } => {
            let seen = if *causal { t % cols + 1 } else { cols };
            if c >= seen {
                return Ok(0);
            }
            let v = s.tensor(*x as usize, t * cols, seen)?;
            Ok(int16::softmax_row(&v, *m, *sh).map_err(ie)?[c])
        }
        Op::Lut { x, table } => {
            let v = s.tensor(*x as usize, cell, 1)?[0];
            if v == i16::MIN {
                return bad("activation outside [-32767, 32767]");
            }
            let e = s.table(*table as usize, (v as i32 + 32768) as usize, 1)?[0];
            if e == i16::MIN {
                return bad("table entry outside [-32767, 32767]");
            }
            Ok(e)
        }
        Op::Mul { a, b, m, s: sh } => {
            let av = s.tensor(*a as usize, cell, 1)?[0];
            let bv = s.tensor(*b as usize, cell, 1)?[0];
            int16::mul_cell(av, bv, *m, *sh).map_err(ie)
        }
        Op::Add { a, b, ma, mb, s: sh } => {
            let av = s.tensor(*a as usize, cell, 1)?[0];
            let bv = s.tensor(*b as usize, cell, 1)?[0];
            int16::add_cell(av, bv, *ma, *mb, *sh).map_err(ie)
        }
        Op::EmbedT { table, cols: ec } => {
            let tok = s.token(t)? as usize;
            Ok(s.table(*table as usize, tok * *ec as usize + c, 1)?[0])
        }
        Op::Transpose { x } => {
            let (_, xc) = shapes[*x as usize];
            Ok(s.tensor(*x as usize, c * xc + t, 1)?[0])
        }
        Op::LastRow { x } => {
            let (xr, xc) = shapes[*x as usize];
            Ok(s.tensor(*x as usize, (xr - 1) * xc + c, 1)?[0])
        }
        Op::Bias { x, table } => {
            let v = s.tensor(*x as usize, cell, 1)?[0];
            let b = s.table(*table as usize, c, 1)?[0];
            int16::bias_cell(v, b).map_err(ie)
        }
        Op::Scores { q, k: kx, heads, kv_heads, hd, m, s: sh } => {
            let (h, d, tt) = (t / shapes[*q as usize].0, *hd as usize, shapes[*q as usize].0);
            let (i, g) = (t % tt, h / (*heads / *kv_heads) as usize);
            let a = s.tensor(*q as usize, i * shapes[*q as usize].1 + h * d, d)?;
            let b = s.tensor(*kx as usize, c * shapes[*kx as usize].1 + g * d, d)?;
            int16::matmul_cell(&a, &b, *m, *sh).map_err(ie)
        }
        Op::Context { p, vt, heads, kv_heads, hd, m, s: sh } => {
            let d = *hd as usize;
            let tk = shapes[*p as usize].1;
            let (h, cc) = (c / d, c % d);
            let g = h / (*heads / *kv_heads) as usize;
            let a = s.tensor(*p as usize, (h * rows + t) * tk, tk)?;
            let b = s.tensor(*vt as usize, (g * d + cc) * tk, tk)?;
            int16::matmul_cell(&a, &b, *m, *sh).map_err(ie)
        }
    }
}

struct Direct<'a> {
    model: &'a Model,
    tensors: &'a [Vec<i16>],
    tokens: &'a [u32],
}

impl Source for Direct<'_> {
    fn token(&mut self, t: usize) -> Res<u32> {
        self.tokens.get(t).copied().ok_or_else(|| "token out of range".to_string())
    }
    fn tensor(&mut self, src: usize, lo: usize, len: usize) -> Res<Vec<i16>> {
        self.tensors.get(src).and_then(|t| t.get(lo..lo.checked_add(len)?)).map(|v| v.to_vec()).ok_or_else(|| "tensor out of range".to_string())
    }
    fn weight(&mut self, mat: usize, row: usize) -> Res<(Vec<i8>, u16, u8)> {
        let d = self.model.mats.get(mat).ok_or_else(|| "no such matrix".to_string())?;
        if row >= d.rows {
            return bad("no such row");
        }
        Ok((d.w[row * d.cols..(row + 1) * d.cols].to_vec(), d.m[row], d.s[row]))
    }
    fn table(&mut self, id: usize, lo: usize, len: usize) -> Res<Vec<i16>> {
        self.model.tables.get(id).and_then(|t| t.get(lo..lo.checked_add(len)?)).map(|v| v.to_vec()).ok_or_else(|| "table out of range".to_string())
    }
}

/// The reference execution of a model on an input: every operation output, in order.
pub fn run(model: &Model, input: &[i16]) -> Res<Vec<Vec<i16>>> {
    run_with(model, input, &mut |_, _, v| v)
}

/// Like `run`, with a hook that may replace any output value (used by the tests to play a cheating executor, which then
/// computes the rest of the model from its own wrong values).
pub fn run_with(model: &Model, input: &[i16], tamper: &mut dyn FnMut(usize, usize, i16) -> i16) -> Res<Vec<Vec<i16>>> {
    run_input(model, &Input::Tensor(input.to_vec()), tamper)
}

/// The input of a job: a tensor fixed by the job (small models, tests) or the public token ids embedded by operation 0.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub enum Input {
    Tensor(Vec<i16>),
    Tokens(Vec<u32>),
}

pub fn run_input(model: &Model, input: &Input, tamper: &mut dyn FnMut(usize, usize, i16) -> i16) -> Res<Vec<Vec<i16>>> {
    run_input_inc(model, input, tamper, None)
}

/// What a generation step may take from the run of the step before it (same prompt and tokens, one token shorter).
///
/// A causal model computes every position from the positions before it only, so the rows of the earlier tokens are the same values in both
/// runs: the new run computes only the new row of each tensor, the new column of the attention scores and the new row of the softmax. The
/// result is cell for cell the one of a full run (a test compares them on every step); only the work changes, from quadratic in the length
/// to linear. The protocol is untouched: the trace that is committed to is the full one.
pub struct Prev<'a> {
    pub tensors: &'a [Vec<i16>],
    pub shapes: Vec<(usize, usize)>,
}

/// How many leading values of the output of `op` are the same as in the run of the sequence one token shorter: the operations with one row per
/// token (and the same columns) keep all the rows of the earlier tokens, a causal model reads nothing from the later ones. 0 for the others.
pub(crate) fn same_prefix(op: &Op, new: (usize, usize), old: (usize, usize)) -> usize {
    let one_row_per_token = matches!(
        op,
        Op::Embed { .. } | Op::EmbedT { .. } | Op::Linear { .. } | Op::Rms { .. } | Op::Rope { .. } | Op::Lut { .. } | Op::Mul { .. } | Op::Add { .. } | Op::Bias { .. } | Op::Context { .. }
    );
    if one_row_per_token && new.1 == old.1 && new.0 == old.0 + 1 {
        old.0 * old.1
    } else {
        0
    }
}

/// The value of cell (r, c) of operation `op`'s output if the run before already holds it (`new` and `old` are the output shapes now and then).
fn reuse_val(op: &Op, new: (usize, usize), old: (usize, usize), oldt: &[i16], r: usize, c: usize) -> Option<i16> {
    match op {
        // one row per token, the same columns
        Op::Embed { .. } | Op::EmbedT { .. } | Op::Linear { .. } | Op::Rms { .. } | Op::Rope { .. } | Op::Lut { .. } | Op::Mul { .. } | Op::Add { .. } | Op::Bias { .. } | Op::Context { .. } => {
            if new.1 == old.1 && new.0 == old.0 + 1 && r < old.0 {
                Some(oldt[r * old.1 + c])
            } else {
                None
            }
        }
        // (heads * T, T): row h * T + i, column j
        Op::Scores { heads, .. } => {
            let (tn, to, h) = (new.1, old.1, *heads as usize);
            if tn == to + 1 && new.0 == h * tn && old.0 == h * to {
                let (hh, i) = (r / tn, r % tn);
                if i < to && c < to {
                    return Some(oldt[(hh * to + i) * to + c]);
                }
            }
            None
        }
        Op::Softmax { causal: true, .. } => {
            let (tn, to) = (new.1, old.1);
            if tn == to + 1 && tn > 0 && new.0 % tn == 0 && old.0 == new.0 / tn * to {
                let (hh, i) = (r / tn, r % tn);
                if i < to {
                    // the row of an earlier token sees only the columns up to its own: the new column is a masked 0
                    return Some(if c < to { oldt[(hh * to + i) * to + c] } else { 0 });
                }
            }
            None
        }
        Op::Transpose { .. } => {
            if new.0 == old.0 && new.1 == old.1 + 1 && c < old.1 {
                Some(oldt[r * old.1 + c])
            } else {
                None
            }
        }
        _ => None,
    }
}

pub fn run_input_inc(model: &Model, input: &Input, tamper: &mut dyn FnMut(usize, usize, i16) -> i16, prev: Option<&Prev>) -> Res<Vec<Vec<i16>>> {
    model.check()?;
    run_input_core(model, input, Some(tamper), prev)
}

/// An honest run (nobody changes a value): `run_input` without the per-value hook, which lets a card run the whole program.
pub fn run_honest(model: &Model, input: &Input) -> Res<Vec<Vec<i16>>> {
    model.check()?;
    run_input_core(model, input, None, None)
}

/// A lean honest run of a program that starts from tokens: only the output of the last operation comes back to the host, every other tensor stays on the card, which
/// gives the Merkle root of every tensor. Returns the tensors (the others are empty vectors), the roots and which ones are held; `None` when the card does not take this
/// run (no card, not enough memory to keep every tensor at once, a forbidden value): the caller runs `run_loaded_traced`. For a worker that answers a job, not for tests of cheaters.
pub fn run_lean_traced(model: &Model, tokens: &[u32], retain: bool) -> Res<Option<(Vec<Vec<i16>>, Vec<Hash>, Vec<bool>)>> {
    if tokens.is_empty() || std::env::var("VEARL_LEAN").map_or(false, |v| v.trim() == "off") || std::env::var("VEARL_RESIDENT").map_or(false, |v| v.trim() == "off") {
        return Ok(None);
    }
    let Some(acc) = model.accel.as_ref() else { return Ok(None) };
    if !matches!(model.program.ops[0], Op::Embed { .. } | Op::EmbedT { .. }) {
        return Ok(None);
    }
    let shapes = model.program.shapes_for(tokens.len())?;
    if tokens.iter().any(|x| *x as usize >= model.program.vocab()) {
        return bad("a token is not in the vocabulary");
    }
    let mut keep = vec![false; shapes.len()];
    *keep.last_mut().unwrap() = true;
    Ok(acc.run_lean(model, &shapes, tokens, &keep, retain).and_then(|r| r.roots.map(|roots| (r.tensors, roots, keep))).filter(|(t, roots, _)| t.len() == shapes.len() && roots.len() == shapes.len()))
}

/// `run_honest_prechecked` that also returns the Merkle roots of the tensors when the card hashed them (`Trace::from_roots` takes both).
pub fn run_honest_traced(model: &Model, input: &Input) -> Res<(Vec<Vec<i16>>, Option<Vec<Hash>>)> {
    run_input_core_t(model, input, None, None)
}

/// `run_honest` for a model that the caller has checked already (`Model::check`): what a worker does for each job; for benchmarks.
pub fn run_honest_prechecked(model: &Model, input: &Input) -> Res<Vec<Vec<i16>>> {
    run_input_core(model, input, None, None)
}

/// `run_loaded` that also returns the Merkle roots of the tensors when the card hashed them.
pub(crate) fn run_loaded_traced(model: &Model, input: &Input, tamper: Tamper) -> Res<(Vec<Vec<i16>>, Option<Vec<Hash>>)> {
    run_input_core_t(model, input, tamper, None)
}

/// `run_input` for a model that has been checked already (`Model::load` does it): what a worker runs for each job.
pub(crate) fn run_loaded(model: &Model, input: &Input, tamper: Tamper) -> Res<Vec<Vec<i16>>> {
    run_input_core(model, input, tamper, None)
}

/// TEST ONLY: changes values of the outputs (an executor that cheats). `None` for honest runs: a call per value would cost seconds.
pub(crate) type Tamper<'a> = Option<&'a mut dyn FnMut(usize, usize, i16) -> i16>;

/// `run_input_inc` for a model that has been checked already (`Model::check` reads every weight and hashes the tables: seconds for a 4B model,
/// which a generation must not pay at every step).
fn run_input_core(model: &Model, input: &Input, tamper: Tamper, prev: Option<&Prev>) -> Res<Vec<Vec<i16>>> {
    run_input_core_t(model, input, tamper, prev).map(|r| r.0)
}

/// `run_input_core` that also returns the Merkle roots of the tensors when the card hashed them.
fn run_input_core_t(model: &Model, input: &Input, mut tamper: Tamper, prev: Option<&Prev>) -> Res<(Vec<Vec<i16>>, Option<Vec<Hash>>)> {
    let shapes = model.program.shapes_for(match input {
        Input::Tokens(t) => t.len(),
        Input::Tensor(_) => 0,
    })?;
    let (mut tensors, tokens): (Vec<Vec<i16>>, &[u32]) = match (&model.program.ops[0], input) {
        (Op::Input { .. }, Input::Tensor(v)) => {
            if v.len() != shapes[0].0 * shapes[0].1 || v.iter().any(|x| *x == i16::MIN) {
                return bad("the input does not match the first operation");
            }
            (vec![v.clone()], &[])
        }
        (Op::Embed { .. } | Op::EmbedT { .. }, Input::Tokens(t)) => {
            if t.iter().any(|x| *x as usize >= model.program.vocab()) {
                return bad("a token is not in the vocabulary");
            }
            (vec![], t)
        }
        _ => return bad("the input is not the kind the first operation reads"),
    };
    let dbg = std::env::var_os("VEARL_INC_DEBUG").is_some();
    // an honest run on a card that takes the whole program: nothing goes back to the CPU between two operations. The values are the same ones
    // (tests/infer_gpu.rs compares every tensor); `prev` is not needed, a run of a few hundred rows costs the card about what one row does.
    if tamper.is_none() && !tokens.is_empty() && std::env::var("VEARL_RESIDENT").map_or(true, |v| v.trim() != "off") {
        let t0 = std::time::Instant::now();
        // the rows the run before already holds are not copied back from the card: they come from `prev`
        let usable = prev.filter(|p| p.shapes.len() == shapes.len() && p.tensors.len() == shapes.len());
        let first_row: Vec<usize> = (0..shapes.len())
            .map(|k| usable.map_or(0, |p| same_prefix(&model.program.ops[k], shapes[k], p.shapes[k]) / shapes[k].1.max(1)))
            .collect();
        if let Some(RunAll { tensors: all, roots }) = model.accel.as_ref().and_then(|a| a.run_all(model, &shapes, tokens, &first_row, usable.map(|p| p.tensors))) {
            if dbg {
                eprintln!("[resident] whole program on the card in {:.3}s", t0.elapsed().as_secs_f64());
            }
            return Ok((all, roots));
        }
    }
    let mut prof: std::collections::BTreeMap<String, (usize, f64)> = Default::default();
    for k in tensors.len()..model.program.ops.len() {
        let old = prev.and_then(|p| p.tensors.get(k).map(|t| (t.as_slice(), p.shapes[k])));
        let t_op = std::time::Instant::now();
        let accelerated = model.accel.as_ref().and_then(|a| {
            // the rows of the earlier tokens, taken from the run before (the operations that have one row per token)
            let (rows, cols) = shapes[k];
            let prefix = old.filter(|(_, sh)| sh.1 == cols && rows == sh.0 + 1 && matches!(model.program.ops[k], Op::Linear { .. } | Op::Context { .. }));
            let out = a.compute(model, &shapes, k, &tensors, prefix.map_or(0, |(_, sh)| sh.0))?;
            Some(out.map(|mut v| {
                if let Some((t, _)) = prefix {
                    v[..t.len()].copy_from_slice(t);
                }
                v
            }))
        });
        let mut out = match accelerated {
            Some(r) => r?,
            None => compute_op(model, &shapes, k, &tensors, tokens, old)?,
        };
        if dbg {
            let name = format!("{:?}", model.program.ops[k]);
            let name = name.split(|c: char| !c.is_alphanumeric()).next().unwrap_or("").to_string();
            let e = prof.entry(name).or_insert((0usize, 0.0f64));
            e.0 += 1;
            e.1 += t_op.elapsed().as_secs_f64();
        }
        if let Some(tamper) = tamper.as_mut() {
            for (cell, v) in out.iter_mut().enumerate() {
                *v = tamper(k, cell, *v);
            }
        }
        tensors.push(out);
    }
    if dbg {
        eprintln!("[ops] {:?}", prof.iter().map(|(n, (c, t))| format!("{n}: {c} ops {t:.2}s")).collect::<Vec<_>>());
    }
    Ok((tensors, None))
}

// ------------------------------------------------------------------ bulk execution (same results as `compute_cell`, much faster)

/// Fills a tensor of `total` values in parallel: `f(first_cell, block)` computes one unit of `unit` consecutive cells.
/// Like `par_units`; `prefix` = values that are already known for the first cells of the tensor (the rows of the earlier tokens): they are copied,
/// and only the units from the one that holds the first unknown cell on are computed (a unit that straddles the boundary is computed whole).
fn par_units_from(total: usize, unit: usize, prefix: Option<&[i16]>, f: &(dyn Fn(usize, &mut [i16]) -> Res<()> + Sync)) -> Res<Vec<i16>> {
    let mut out = vec![0i16; total];
    let first_unit = match prefix {
        Some(p) => {
            out[..p.len()].copy_from_slice(p);
            p.len() / unit
        }
        None => 0,
    };
    let n_units = total.div_ceil(unit) - first_unit;
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get()).min(32);
    // threads cost more than they save on a small job: the size that counts is the work still to do (a generation step computes one new row of
    // a long tensor), not the size of the tensor. Only the schedule changes, never a value.
    let todo = total - (first_unit * unit).min(total);
    let threads = if todo < 8192 { 1 } else { cpus.min(n_units).max(1) };
    // the units are dealt out one by one (unit i goes to thread i mod threads), not in contiguous blocks: when a step of a generation recomputes
    // only the last row of a tensor, a block split would leave all the work to one thread
    let mut work: Vec<Vec<(usize, &mut [i16])>> = (0..threads).map(|_| vec![]).collect();
    for (ui, ub) in out.chunks_mut(unit).enumerate().skip(first_unit) {
        work[(ui - first_unit) % threads].push((ui, ub));
    }
    let mut errs: Vec<String> = vec![];
    std::thread::scope(|sc| {
        let mut hs = vec![];
        for mine in work {
            hs.push(sc.spawn(move || -> Res<()> {
                for (ui, ub) in mine {
                    f(ui * unit, ub)?;
                }
                Ok(())
            }));
        }
        for h in hs {
            if let Err(e) = h.join().unwrap_or_else(|_| Err("a computing thread failed".to_string())) {
                errs.push(e);
            }
        }
    });
    match errs.into_iter().next() {
        Some(e) => Err(e),
        None => Ok(out),
    }
}

fn no_min(v: &[i16]) -> Res<()> {
    if int16::has_min(v) {
        return bad("activation outside [-32767, 32767]");
    }
    Ok(())
}

/// The whole output of operation `k`, computed with the same arithmetic as `compute_cell` (a test compares them cell by cell).
fn compute_op(model: &Model, shapes: &[(usize, usize)], k: usize, tensors: &[Vec<i16>], tokens: &[u32], old: Option<(&[i16], (usize, usize))>) -> Res<Vec<i16>> {
    let (rows, cols) = shapes[k];
    let total = rows * cols;
    let ten = |i: u32| &tensors[i as usize];
    // the value of the cell (r, c) taken from the run before, when there is one
    let rv = |r: usize, c: usize| -> Option<i16> { old.and_then(|(t, sh)| reuse_val(&model.program.ops[k], (rows, cols), sh, t, r, c)) };
    // an operation with one row per token that has the same columns as in the run before: its first rows are copied, only the new one is computed
    let prefix: Option<&[i16]> = old.filter(|(_, sh)| sh.1 == cols && rows == sh.0 + 1 && matches!(model.program.ops[k], Op::Embed { .. } | Op::EmbedT { .. } | Op::Linear { .. } | Op::Rms { .. } | Op::Rope { .. } | Op::Lut { .. } | Op::Mul { .. } | Op::Add { .. } | Op::Bias { .. } | Op::Context { .. })).map(|(t, _)| t);
    let pu = |unit: usize, f: &(dyn Fn(usize, &mut [i16]) -> Res<()> + Sync)| par_units_from(total, unit, prefix, f);
    match &model.program.ops[k] {
        Op::Input { .. } => bad("the input is not computed"),
        Op::Embed { mat } => {
            let d = &model.mats[*mat as usize];
            pu(1024, &|first, blk| {
                for (i, o) in blk.iter_mut().enumerate() {
                    let (t, c) = ((first + i) / cols, (first + i) % cols);
                    if let Some(v) = rv(t, c) {
                        *o = v;
                        continue;
                    }
                    let tok = tokens[t] as usize;
                    *o = int16::scale_sat(d.w[tok * d.cols + c] as i64, d.m[tok], d.s[tok]).map_err(ie)?;
                }
                Ok(())
            })
        }
        Op::EmbedT { table, cols: ec } => {
            let tb = &model.tables[*table as usize];
            pu(1024, &|first, blk| {
                for (i, o) in blk.iter_mut().enumerate() {
                    let (t, c) = ((first + i) / cols, (first + i) % cols);
                    if let Some(v) = rv(t, c) {
                        *o = v;
                        continue;
                    }
                    *o = tb[tokens[t] as usize * *ec as usize + c];
                }
                Ok(())
            })
        }
        Op::Linear { x, w } => {
            let (xt, kk) = (ten(*x), shapes[*x as usize].1);
            no_min(xt)?;
            let d = &model.mats[*w as usize];
            pu(256, &|first, blk| {
                for (i, o) in blk.iter_mut().enumerate() {
                    let (t, c) = ((first + i) / cols, (first + i) % cols);
                    if let Some(v) = rv(t, c) {
                        *o = v;
                        continue;
                    }
                    let z = int16::dot_i8_i16(&d.w[c * kk..(c + 1) * kk], &xt[t * kk..(t + 1) * kk]);
                    *o = int16::scale_sat(z, d.m[c], d.s[c]).map_err(ie)?;
                }
                Ok(())
            })
        }
        Op::MatMulT { a, b, m, s } => {
            let (at, bt, kk) = (ten(*a), ten(*b), shapes[*a as usize].1);
            no_min(at)?;
            no_min(bt)?;
            pu(256, &|first, blk| {
                for (i, o) in blk.iter_mut().enumerate() {
                    let (t, c) = ((first + i) / cols, (first + i) % cols);
                    *o = int16::scale_sat(int16::dot_i16(&at[t * kk..(t + 1) * kk], &bt[c * kk..(c + 1) * kk]), *m, *s).map_err(ie)?;
                }
                Ok(())
            })
        }
        Op::Rms { x, group, gain } => {
            let g = *group as usize;
            let xt = ten(*x);
            pu(g, &|first, blk| {
                if rv(first / cols, first % cols).is_some() {
                    for (i, o) in blk.iter_mut().enumerate() {
                        *o = rv(first / cols, first % cols + i).unwrap_or(0);
                    }
                    return Ok(());
                }
                blk.copy_from_slice(&int16::rmsnorm_group(&xt[first..first + g], gain).map_err(ie)?);
                Ok(())
            })
        }
        Op::Rope { x, head, cos, sin } => {
            let (hd, half) = (*head as usize, *head as usize / 2);
            let (xt, ct, st) = (ten(*x), &model.tables[*cos as usize], &model.tables[*sin as usize]);
            pu(hd, &|first, blk| {
                let t = first / cols;
                if rv(t, first % cols).is_some() {
                    for (i, o) in blk.iter_mut().enumerate() {
                        *o = rv(t, first % cols + i).unwrap_or(0);
                    }
                    return Ok(());
                }
                blk.copy_from_slice(&int16::rope_head(&xt[first..first + hd], &ct[t * half..(t + 1) * half], &st[t * half..(t + 1) * half]).map_err(ie)?);
                Ok(())
            })
        }
        Op::Softmax { x, m, s, causal } => {
            let xt = ten(*x);
            pu(cols, &|first, blk| {
                let t = first / cols;
                if rv(t, 0).is_some() {
                    for (i, o) in blk.iter_mut().enumerate() {
                        *o = rv(t, i).unwrap_or(0);
                    }
                    return Ok(());
                }
                let seen = if *causal { t % cols + 1 } else { cols };
                let r = int16::softmax_row(&xt[t * cols..t * cols + seen], *m, *s).map_err(ie)?;
                blk[..seen].copy_from_slice(&r);
                blk[seen..].fill(0);
                Ok(())
            })
        }
        Op::Lut { x, table } => {
            let (xt, tb) = (ten(*x), &model.tables[*table as usize]);
            no_min(xt)?;
            pu(4096, &|first, blk| {
                for (i, o) in blk.iter_mut().enumerate() {
                    if let Some(v) = rv((first + i) / cols, (first + i) % cols) {
                        *o = v;
                        continue;
                    }
                    *o = int16::lut(tb, xt[first + i]).map_err(ie)?;
                    if *o == i16::MIN {
                        return bad("table entry outside [-32767, 32767]");
                    }
                }
                Ok(())
            })
        }
        Op::Mul { a, b, m, s } => {
            let (at, bt) = (ten(*a), ten(*b));
            pu(4096, &|first, blk| {
                for (i, o) in blk.iter_mut().enumerate() {
                    if let Some(v) = rv((first + i) / cols, (first + i) % cols) {
                        *o = v;
                        continue;
                    }
                    *o = int16::mul_cell(at[first + i], bt[first + i], *m, *s).map_err(ie)?;
                }
                Ok(())
            })
        }
        Op::Add { a, b, ma, mb, s } => {
            let (at, bt) = (ten(*a), ten(*b));
            pu(4096, &|first, blk| {
                for (i, o) in blk.iter_mut().enumerate() {
                    if let Some(v) = rv((first + i) / cols, (first + i) % cols) {
                        *o = v;
                        continue;
                    }
                    *o = int16::add_cell(at[first + i], bt[first + i], *ma, *mb, *s).map_err(ie)?;
                }
                Ok(())
            })
        }
        Op::LastRow { x } => {
            let (xt, (xr, xc)) = (ten(*x), shapes[*x as usize]);
            Ok(xt[(xr - 1) * xc..xr * xc].to_vec())
        }
        Op::Bias { x, table } => {
            let (xt, tb) = (ten(*x), &model.tables[*table as usize]);
            pu(4096, &|first, blk| {
                for (i, o) in blk.iter_mut().enumerate() {
                    if let Some(v) = rv((first + i) / cols, (first + i) % cols) {
                        *o = v;
                        continue;
                    }
                    *o = int16::bias_cell(xt[first + i], tb[(first + i) % cols]).map_err(ie)?;
                }
                Ok(())
            })
        }
        Op::Transpose { x } => {
            let (xt, xc) = (ten(*x), shapes[*x as usize].1);
            pu(4096, &|first, blk| {
                for (i, o) in blk.iter_mut().enumerate() {
                    let (r, c) = ((first + i) / cols, (first + i) % cols);
                    if let Some(v) = rv(r, c) {
                        *o = v;
                        continue;
                    }
                    *o = xt[c * xc + r];
                }
                Ok(())
            })
        }
        Op::Scores { q, k: kx, heads, kv_heads, hd, m, s } => {
            let (qt, kt) = (ten(*q), ten(*kx));
            let (tt, d) = (cols, *hd as usize);
            let (qd, kd, grp) = (shapes[*q as usize].1, shapes[*kx as usize].1, (*heads / *kv_heads) as usize);
            no_min(qt)?;
            no_min(kt)?;
            pu(256, &|first, blk| {
                for (i, o) in blk.iter_mut().enumerate() {
                    let (r, j) = ((first + i) / cols, (first + i) % cols);
                    if let Some(v) = rv(r, j) {
                        *o = v;
                        continue;
                    }
                    let (h, ti) = (r / tt, r % tt);
                    let g = h / grp;
                    *o = int16::scale_sat(int16::dot_i16(&qt[ti * qd + h * d..ti * qd + (h + 1) * d], &kt[j * kd + g * d..j * kd + (g + 1) * d]), *m, *s).map_err(ie)?;
                }
                Ok(())
            })
        }
        Op::Context { p, vt, heads, kv_heads, hd, m, s } => {
            let (pt, vtt) = (ten(*p), ten(*vt));
            let (tk, d, grp) = (shapes[*p as usize].1, *hd as usize, (*heads / *kv_heads) as usize);
            no_min(pt)?;
            no_min(vtt)?;
            pu(256, &|first, blk| {
                for (i, o) in blk.iter_mut().enumerate() {
                    let (ti, c) = ((first + i) / cols, (first + i) % cols);
                    if let Some(v) = rv(ti, c) {
                        *o = v;
                        continue;
                    }
                    let (h, cc) = (c / d, c % d);
                    let g = h / grp;
                    let (pr, vr) = ((h * rows + ti) * tk, (g * d + cc) * tk);
                    *o = int16::scale_sat(int16::dot_i16(&pt[pr..pr + tk], &vtt[vr..vr + tk]), *m, *s).map_err(ie)?;
                }
                Ok(())
            })
        }
    }
}

// ------------------------------------------------------------------ the trace

pub struct Trace {
    pub tensors: Vec<Vec<i16>>,
    pub roots: Vec<Hash>,
    pub tree: MerkleTree,
    /// the leaf of every chunk of every tensor (1.5 % of the size of the tensors): the next step of a generation hashes only the chunks that changed
    leaves: Vec<Vec<Hash>>,
}

impl Trace {
    pub fn new(tensors: Vec<Vec<i16>>) -> Trace {
        Trace::build(tensors, &[])
    }

    /// The trace of tensors whose roots a card computed (`RunAll::roots`): the trace tree is built here, from the roots. The chunk leaves are not kept (the
    /// next step of a generation takes the roots from the card again, and an opening hashes the tensor it opens, as always). A list of roots of the wrong
    /// length is not used: the CPU hashes everything.
    pub fn from_roots(tensors: Vec<Vec<i16>>, roots: Vec<Hash>) -> Trace {
        if roots.len() != tensors.len() {
            return Trace::new(tensors);
        }
        let tree = MerkleTree::new(roots.iter().enumerate().map(|(k, r)| trace_leaf(k, r)).collect());
        let leaves = vec![Vec::new(); tensors.len()];
        Trace { tensors, roots, tree, leaves }
    }

    fn build(tensors: Vec<Vec<i16>>, keep: &[&[Hash]]) -> Trace {
        let (leaves, roots) = tensor_leaves(&tensors, keep);
        let tree = MerkleTree::new(roots.iter().enumerate().map(|(k, r)| trace_leaf(k, r)).collect());
        Trace { tensors, roots, tree, leaves }
    }

    /// The trace of a step of a generation, knowing the trace of the step before (the sequence one token shorter, honest run): the chunks that lie
    /// entirely inside the rows that the step before already held (`same_prefix`) have the leaf they had, the others are hashed. Same trace as
    /// `Trace::new(tensors)` (tests/infer_incremental.rs compares them), at the cost of the new rows.
    pub fn after(tensors: Vec<Vec<i16>>, prev: &Trace, model: &Model, new_len: usize, old_len: usize) -> Res<Trace> {
        let (ns, os) = (model.program.shapes_for(new_len)?, model.program.shapes_for(old_len)?);
        if ns.len() != tensors.len() || os.len() != prev.tensors.len() || prev.leaves.len() != os.len() {
            return bad("the trace before does not belong to this program");
        }
        let keep: Vec<&[Hash]> = (0..ns.len())
            .map(|k| {
                let n = same_prefix(&model.program.ops[k], ns[k], os[k]) / CHUNK;
                if n > 0 && prev.leaves[k].len() >= n && prev.tensors[k].len() == os[k].0 * os[k].1 { &prev.leaves[k][..n] } else { &[][..] }
            })
            .collect();
        Ok(Trace::build(tensors, &keep))
    }

    pub fn root(&self) -> Hash {
        self.tree.root()
    }
}

// ------------------------------------------------------------------ what a party opens

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ChunkOpen {
    pub index: u32,
    pub vals: Vec<i16>,
    pub path: Vec<Hash>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub enum Opening {
    /// Values of the output of an earlier operation: its tensor root, the path of that root in the trace tree (not needed for
    /// the input, which the chain knows) and the chunks covering the values read.
    Tensor { src: u32, tensor_root: Hash, trace_path: Vec<Hash>, chunks: Vec<ChunkOpen> },
    /// One weight row with its multiplier and shift, against the weights root.
    Weight { mat: u32, row: u32, m: u16, s: u8, data: Vec<i8>, path: Vec<Hash> },
    /// Entries of a side table, against the table root of the program.
    Table { id: u32, chunks: Vec<ChunkOpen> },
}

/// The openings a judge needs for one cell, in the order `compute_cell` reads them.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Default)]
pub struct Evidence(pub Vec<Opening>);

fn read_span(chunks: &[ChunkOpen], root: &Hash, total: usize, lo: usize, len: usize) -> Res<Vec<i16>> {
    if len == 0 || lo.checked_add(len).map_or(true, |e| e > total) {
        return bad("span out of the tensor");
    }
    let depth = depth_for(n_chunks(total));
    let mut out = Vec::with_capacity(len);
    for ci in lo / CHUNK..=(lo + len - 1) / CHUNK {
        let ch = chunks.iter().find(|c| c.index as usize == ci).ok_or_else(|| "a chunk is missing from the opening".to_string())?;
        if ch.vals.len() != chunk_len(total, ci) || !verify_proof(root, chunk_leaf(ci, &ch.vals), ci, &ch.path, depth) {
            return bad("a chunk does not match the committed root");
        }
        let from = lo.max(ci * CHUNK) - ci * CHUNK;
        let to = (lo + len).min(ci * CHUNK + ch.vals.len()) - ci * CHUNK;
        out.extend_from_slice(&ch.vals[from..to]);
    }
    Ok(out)
}

/// The judge's view: reads only what the openings prove.
struct Judged<'a> {
    ctx: &'a Ctx,
    a_root: Hash,
    b_root: Hash,
    k: usize,
    ev: std::slice::Iter<'a, Opening>,
}

impl Source for Judged<'_> {
    fn token(&mut self, t: usize) -> Res<u32> {
        self.ctx.tokens.get(t).copied().ok_or_else(|| "token out of range".to_string())
    }
    fn tensor(&mut self, src: usize, lo: usize, len: usize) -> Res<Vec<i16>> {
        let Some(Opening::Tensor { src: s, tensor_root: tr, trace_path, chunks }) = self.ev.next() else { return bad("a tensor opening was expected") };
        if *s as usize != src || src >= self.k {
            return bad("the opening is of another operation");
        }
        if let (0, Some(input_root)) = (src, self.ctx.input_root) {
            if *tr != input_root {
                return bad("the input does not match the job");
            }
        } else {
            // every leaf before the first differing one is identical in both trees: a path in either tree proves it
            let depth = depth_for(self.ctx.program.ops.len());
            let leaf = trace_leaf(src, tr);
            if !verify_proof(&self.a_root, leaf, src, trace_path, depth) && !verify_proof(&self.b_root, leaf, src, trace_path, depth) {
                return bad("the tensor root is not in the trace");
            }
        }
        let (r, c) = self.ctx.shapes[src];
        read_span(chunks, tr, r * c, lo, len)
    }
    fn weight(&mut self, mat: usize, row: usize) -> Res<(Vec<i8>, u16, u8)> {
        let Some(Opening::Weight { mat: mm, row: rr, m, s, data, path }) = self.ev.next() else { return bad("a weight opening was expected") };
        let spec = self.ctx.program.mats.get(mat).ok_or_else(|| "no such matrix".to_string())?;
        if *mm as usize != mat || *rr as usize != row || row >= spec.rows as usize || data.len() != spec.cols as usize {
            return bad("the opening is of another weight row");
        }
        let g = self.ctx.program.row_base(mat) + row;
        if !verify_proof(&self.ctx.weights_root, weight_leaf(g, mat, row, *m, *s, data), g, path, depth_for(self.ctx.program.total_rows())) {
            return bad("the weight row is not in the model");
        }
        Ok((data.clone(), *m, *s))
    }
    fn table(&mut self, id: usize, lo: usize, len: usize) -> Res<Vec<i16>> {
        let Some(Opening::Table { id: ti, chunks }) = self.ev.next() else { return bad("a table opening was expected") };
        let spec = self.ctx.program.tables.get(id).ok_or_else(|| "no such table".to_string())?;
        if *ti as usize != id {
            return bad("the opening is of another table");
        }
        read_span(chunks, &spec.root, spec.len as usize, lo, len)
    }
}

// ------------------------------------------------------------------ generation (one job, many tokens)

/// What an executor of a generation job commits to: the tokens it generated and the Merkle root of the trace roots of its steps
/// (step `i` = the program run on the prompt and the first `i` generated tokens; leaf `i` = that run's trace root, leaves after the last step are zero).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct GenClaim {
    pub tokens: Vec<u32>,
    pub steps_root: Hash,
}

pub fn tokens_commit(tokens: &[u32]) -> Hash {
    let mut b = Vec::with_capacity(tokens.len() * 4);
    for t in tokens {
        b.extend_from_slice(&t.to_le_bytes());
    }
    h("vearl/infer/gen/tokens/v1", &[&b])
}

/// The root an executor reveals for a generation job.
pub fn gen_root(claim: &GenClaim) -> Hash {
    h("vearl/infer/gen/v1", &[&tokens_commit(&claim.tokens), &claim.steps_root])
}

/// Merkle tree over the step roots, always as deep as the longest possible generation (so both parties' trees have the same shape).
pub fn steps_tree(steps: &[Hash], gen: u32) -> MerkleTree {
    let mut leaves = steps.to_vec();
    leaves.resize((gen as usize).max(steps.len()).max(1), [0u8; 32]);
    MerkleTree::new(leaves)
}

/// The token the job takes from a row of logits: the first of the highest values (a fixed rule, so that it can be judged).
pub fn argmax(row: &[i16]) -> u32 {
    let mut best = 0;
    for (i, v) in row.iter().enumerate() {
        if *v > row[best] {
            best = i;
        }
    }
    best as u32
}

/// How a generation picks its tokens when it is not greedy (docs/24 section 17): among the `top_k` highest logits, with a weight that halves
/// every 16 `unit`s below the highest one, using a pseudo-random number that comes from the job id and the step. Everything is integer
/// arithmetic, so a judge recomputes the choice from the opened row of logits exactly. `unit` in raw logit units: with a logit scale `s`
/// (`s_logit` of the export) a temperature `T` is `unit = T * ln 2 / (16 * s)`.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Sampling {
    pub top_k: u16,
    pub unit: u16,
}

pub const MAX_TOP_K: u16 = 256;

impl Sampling {
    pub fn is_valid(&self) -> bool {
        (2..=MAX_TOP_K).contains(&self.top_k) && self.unit >= 1
    }
}

/// 2^30 * 2^(-j/16), by an integer recurrence (no floating point, the same on every machine).
fn sample_weights() -> &'static [u64; 256] {
    static T: std::sync::OnceLock<[u64; 256]> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let mut t = [0u64; 256];
        let mut w: u64 = 1 << 30;
        for e in t.iter_mut() {
            *e = w;
            w = (w * 4_112_874_773) >> 32;
        }
        t
    })
}

/// The token the job takes at `step` from a row of logits: the first of the highest values when greedy, otherwise a draw among the `top_k`
/// highest (ties: lower index first) with the weights above. The draw is `blake3(seed, step) mod total weight`.
pub fn pick(row: &[i16], sampling: Option<&Sampling>, seed: &Hash, step: usize) -> u32 {
    let Some(s) = sampling.filter(|s| s.is_valid()) else { return argmax(row) };
    // the top_k highest, in order (value descending, index ascending)
    let mut best: Vec<(i16, u32)> = Vec::with_capacity(s.top_k as usize + 1);
    for (i, v) in row.iter().enumerate() {
        if best.len() == s.top_k as usize && *v <= best[best.len() - 1].0 {
            continue;
        }
        let pos = best.iter().position(|(bv, _)| *v > *bv).unwrap_or(best.len());
        best.insert(pos, (*v, i as u32));
        best.truncate(s.top_k as usize);
    }
    if best.is_empty() {
        return 0;
    }
    let top = best[0].0 as i64;
    let table = sample_weights();
    let weights: Vec<u64> = best.iter().map(|(v, _)| table[(((top - *v as i64) as u64 / s.unit as u64).min(255)) as usize]).collect();
    let total: u64 = weights.iter().sum();
    let hash = h("vearl/infer/sample/v1", &[seed, &(step as u64).to_le_bytes()]);
    let r = u64::from_le_bytes(hash[..8].try_into().expect("8 bytes")) % total.max(1);
    let mut acc = 0;
    for ((_, idx), w) in best.iter().zip(&weights) {
        acc += w;
        if r < acc {
            return *idx;
        }
    }
    best[0].1
}

impl Ctx {
    /// The tokens of a claim are the ones a generation can produce: between 1 and `gen` of them, in the vocabulary, none after the stop token,
    /// and a shorter one than `gen` ends with the stop token.
    pub fn claim_is_well_formed(&self, c: &GenClaim) -> bool {
        let n = c.tokens.len();
        n >= 1
            && n <= self.gen as usize
            && c.tokens.iter().all(|t| (*t as usize) < self.program.vocab())
            && c.tokens[..n - 1].iter().all(|t| Some(*t) != self.eos)
            && (n == self.gen as usize || Some(c.tokens[n - 1]) == self.eos)
    }

    /// The program of step `step` of a generation: the prompt and the `step` first generated tokens.
    pub fn at_step(&self, tokens_before: &[u32]) -> Res<(Vec<u32>, Vec<(usize, usize)>)> {
        let mut t = self.tokens.clone();
        t.extend_from_slice(tokens_before);
        let shapes = self.program.shapes_for(t.len())?;
        Ok((t, shapes))
    }
}

// ------------------------------------------------------------------ the dispute

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum Party {
    A,
    B,
}

/// Who loses the dispute.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum Loser {
    A,
    B,
    Both,
}

/// What the chain knows about the job.
#[derive(Clone, Debug)]
pub struct Ctx {
    pub program: Program,
    pub shapes: Vec<(usize, usize)>,
    pub weights_root: Hash,
    /// `tensor_root` of the input of the job when it is a fixed tensor.
    pub input_root: Option<Hash>,
    /// The public tokens of the job when the first operation is an `Embed`.
    pub tokens: Vec<u32>,
    /// Generation (docs/24 section 15): 0 = the job is ONE forward pass; otherwise the job generates up to `gen` tokens greedily after
    /// `tokens` (the prompt), stopping at `eos`, and its root is a generation root (`gen_root`).
    pub gen: u32,
    pub eos: Option<u32>,
    /// How the tokens are picked (None = greedy) and the seed of the draws (the job id).
    pub sampling: Option<Sampling>,
    pub seed: Hash,
}

impl Ctx {
    pub fn new(program: Program, weights_root: Hash, input: &[i16]) -> Res<Ctx> {
        let shapes = program.shapes()?;
        if input.len() != shapes[0].0 * shapes[0].1 {
            return bad("the input does not match the first operation");
        }
        if !matches!(program.ops[0], Op::Input { .. }) {
            return bad("this program reads tokens");
        }
        Ok(Ctx { program, shapes, weights_root, input_root: Some(tensor_root(input)), tokens: vec![], gen: 0, eos: None, sampling: None, seed: [0u8; 32] })
    }

    /// A job whose input is a list of token ids.
    pub fn for_tokens(program: Program, weights_root: Hash, tokens: Vec<u32>) -> Res<Ctx> {
        let shapes = program.shapes_for(tokens.len())?;
        if !matches!(program.ops[0], Op::Embed { .. } | Op::EmbedT { .. }) {
            return bad("this program reads a fixed tensor");
        }
        if tokens.iter().any(|t| *t as usize >= program.vocab()) {
            return bad("a token is not in the vocabulary");
        }
        Ok(Ctx { program, shapes, weights_root, input_root: None, tokens, gen: 0, eos: None, sampling: None, seed: [0u8; 32] })
    }

    /// The tokens are drawn (not the argmax) with this sampler and seed.
    pub fn with_sampling(mut self, s: Option<Sampling>, seed: Hash) -> Res<Ctx> {
        if s.is_some_and(|s| !s.is_valid()) {
            return bad("sampling: top_k between 2 and 256, unit at least 1");
        }
        self.sampling = s;
        self.seed = seed;
        Ok(self)
    }

    /// The same job as a generation of up to `gen` new tokens (at least 1) after the prompt.
    pub fn with_gen(mut self, gen: u32, eos: Option<u32>) -> Res<Ctx> {
        if gen == 0 || self.input_root.is_some() {
            return bad("a generation reads tokens and makes at least one");
        }
        if eos.is_some_and(|e| e as usize >= self.program.vocab()) {
            return bad("the stop token is not in the vocabulary");
        }
        // every step must be a valid program run on its input: the longest one bounds them all
        self.program.shapes_for(self.tokens.len() + gen as usize - 1)?;
        self.gen = gen;
        self.eos = eos;
        Ok(self)
    }
}

/// A walk down a Merkle tree on which two parties disagree: at each round both post the two children of the current node, and the
/// walk continues into the left child if the left children differ, into the right one otherwise.
#[derive(Clone, Debug)]
pub struct Descent {
    pub level: usize,
    pub index: usize,
    pub a: Hash,
    pub b: Hash,
    ma: Option<(Hash, Hash)>,
    mb: Option<(Hash, Hash)>,
}

impl Descent {
    pub fn new(depth: usize, a: Hash, b: Hash) -> Res<Descent> {
        if a == b {
            return bad("nothing to dispute: the roots are equal");
        }
        Ok(Descent { level: depth, index: 0, a, b, ma: None, mb: None })
    }

    pub fn is_leaf(&self) -> bool {
        self.level == 0
    }

    pub fn has_posted(&self, p: Party) -> bool {
        match p {
            Party::A => self.ma.is_some(),
            Party::B => self.mb.is_some(),
        }
    }

    pub fn post(&mut self, p: Party, l: Hash, r: Hash) -> Res<()> {
        if self.level == 0 {
            return bad("already at a leaf");
        }
        if self.has_posted(p) {
            return bad("this party already moved in this round");
        }
        if node(&l, &r) != if p == Party::A { self.a } else { self.b } {
            return bad("the children do not hash to the node");
        }
        match p {
            Party::A => self.ma = Some((l, r)),
            Party::B => self.mb = Some((l, r)),
        }
        if let (Some((la, ra)), Some((lb, rb))) = (self.ma, self.mb) {
            self.level -= 1;
            if la != lb {
                self.index *= 2;
                (self.a, self.b) = (la, lb);
            } else {
                self.index = self.index * 2 + 1;
                (self.a, self.b) = (ra, rb);
            }
            self.ma = None;
            self.mb = None;
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub enum Phase {
    /// Generation job: each party reveals what its root commits to (the tokens and the root of its steps).
    GenReveal { a: Option<GenClaim>, b: Option<GenClaim> },
    /// Generation job: walk down the trees of step roots to the first step the parties disagree on.
    Steps(Descent),
    /// Generation job: the steps are the same where the tokens differ, so one party's token is not the argmax of the logits of that step.
    Argmax { step: usize },
    Trace(Descent),
    TensorRoots { op: usize, a_leaf: Hash, b_leaf: Hash, a: Option<Hash>, b: Option<Hash> },
    Tensor { op: usize, descent: Descent },
    Chunk { op: usize, chunk: usize, a_leaf: Hash, b_leaf: Hash, a: Option<Vec<i16>>, b: Option<Vec<i16>> },
    Judge { op: usize, cell: usize, a_val: i16, b_val: i16 },
    Done(Loser),
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub enum Move {
    /// (generation) the tokens and the steps root a party's root commits to.
    Gen(GenClaim),
    /// (generation) the trace root of step `step` with its path to the steps root, and the whole row of logits of that step opened against it.
    Argmax { leaf: Hash, path: Vec<Hash>, row: Opening },
    Children(Hash, Hash),
    TensorRoot(Hash),
    Chunk(Vec<i16>),
    Evidence(Evidence),
}

#[derive(Clone, Debug)]
pub struct Dispute {
    pub ctx: Ctx,
    pub a_root: Hash,
    pub b_root: Hash,
    pub phase: Phase,
    /// (generation) the two revealed claims, once both parties made their move.
    pub claims: Option<(GenClaim, GenClaim)>,
}

fn who_is_nonzero(a: &Hash, b: &Hash) -> Loser {
    match (*a != [0u8; 32], *b != [0u8; 32]) {
        (true, true) => Loser::Both,
        (true, false) => Loser::A,
        _ => Loser::B,
    }
}

impl Dispute {
    /// Two executors published different trace roots.
    pub fn new(ctx: Ctx, a_root: Hash, b_root: Hash) -> Res<Dispute> {
        if ctx.gen > 0 {
            if a_root == b_root {
                return bad("nothing to dispute: the roots are equal");
            }
            return Ok(Dispute { ctx, a_root, b_root, phase: Phase::GenReveal { a: None, b: None }, claims: None });
        }
        let d = Descent::new(depth_for(ctx.program.ops.len()), a_root, b_root)?;
        let mut me = Dispute { ctx, a_root, b_root, phase: Phase::Trace(d.clone()), claims: None };
        if d.is_leaf() {
            me.phase = me.at_trace_leaf(&d);
        }
        Ok(me)
    }

    pub fn outcome(&self) -> Option<Loser> {
        match self.phase {
            Phase::Done(l) => Some(l),
            _ => None,
        }
    }

    /// The parties whose move is awaited (the chain makes the ones that stay silent lose).
    pub fn waiting_for(&self) -> Vec<Party> {
        let both = |x: bool, y: bool| [(Party::A, x), (Party::B, y)].into_iter().filter(|(_, d)| !d).map(|(p, _)| p).collect();
        match &self.phase {
            Phase::GenReveal { a, b } => both(a.is_some(), b.is_some()),
            Phase::Argmax { .. } => vec![Party::A, Party::B],
            Phase::Steps(d) | Phase::Trace(d) | Phase::Tensor { descent: d, .. } => both(d.has_posted(Party::A), d.has_posted(Party::B)),
            Phase::TensorRoots { a, b, .. } => both(a.is_some(), b.is_some()),
            Phase::Chunk { a, b, .. } => both(a.is_some(), b.is_some()),
            // anyone may provide the evidence; only the party that is right gains from it
            Phase::Judge { .. } => vec![Party::A, Party::B],
            Phase::Done(_) => vec![],
        }
    }

    fn at_trace_leaf(&self, d: &Descent) -> Phase {
        let (op, (a_leaf, b_leaf)) = (d.index, (d.a, d.b));
        let n = self.ctx.program.ops.len();
        if op >= n {
            return Phase::Done(who_is_nonzero(&a_leaf, &b_leaf));
        }
        if let (0, Some(input_root)) = (op, self.ctx.input_root) {
            let want = trace_leaf(0, &input_root);
            return Phase::Done(match (a_leaf != want, b_leaf != want) {
                (true, true) => Loser::Both,
                (true, false) => Loser::A,
                _ => Loser::B,
            });
        }
        Phase::TensorRoots { op, a_leaf, b_leaf, a: None, b: None }
    }

    fn chunk_phase(&self, op: usize, chunk: usize, a_leaf: Hash, b_leaf: Hash) -> Phase {
        let (r, c) = self.ctx.shapes[op];
        if chunk >= n_chunks(r * c) {
            return Phase::Done(who_is_nonzero(&a_leaf, &b_leaf));
        }
        Phase::Chunk { op, chunk, a_leaf, b_leaf, a: None, b: None }
    }

    /// First position where the two token lists differ (they cannot be a strict prefix of one another: both are well formed).
    fn first_token_difference(&self) -> Option<usize> {
        let (a, b) = self.claims.as_ref()?;
        a.tokens.iter().zip(&b.tokens).position(|(x, y)| x != y)
    }

    /// Both claims are revealed and valid.
    fn after_claims(&mut self, a: GenClaim, b: GenClaim) -> Res<Phase> {
        self.claims = Some((a.clone(), b.clone()));
        if a.steps_root == b.steps_root {
            // same steps, different tokens: one of them is not the argmax of the logits of the first step they differ at
            let i = self.first_token_difference().ok_or("the two claims are the same")?;
            return Ok(Phase::Argmax { step: i });
        }
        let d = Descent::new(depth_for(self.ctx.gen as usize), a.steps_root, b.steps_root)?;
        if d.is_leaf() {
            return self.at_steps_leaf(d.index, d.a, d.b);
        }
        Ok(Phase::Steps(d))
    }

    /// The walk down the steps ended: step `j` is the first whose trace root differs.
    fn at_steps_leaf(&mut self, j: usize, a_leaf: Hash, b_leaf: Hash) -> Res<Phase> {
        let (ca, cb) = self.claims.clone().ok_or("the claims are not known")?;
        let (a_ok, b_ok) = ((j < ca.tokens.len()) == (a_leaf != [0u8; 32]), (j < cb.tokens.len()) == (b_leaf != [0u8; 32]));
        if !a_ok || !b_ok {
            return Ok(Phase::Done(match (a_ok, b_ok) {
                (false, false) => Loser::Both,
                (false, true) => Loser::A,
                _ => Loser::B,
            }));
        }
        if let Some(i) = self.first_token_difference() {
            if i < j {
                // the steps before `j` are the same, so the tokens of the step `i` that differ come from one wrong argmax
                return Ok(Phase::Argmax { step: i });
            }
        }
        // the first difference is in the work of step `j`, whose input (the prompt and the tokens before it) both parties agree on:
        // the rest of the dispute is the one of an ordinary job on that input
        let (toks, shapes) = self.ctx.at_step(&ca.tokens[..j])?;
        self.ctx.tokens = toks;
        self.ctx.shapes = shapes;
        self.ctx.gen = 0;
        self.ctx.eos = None;
        self.a_root = a_leaf;
        self.b_root = b_leaf;
        let d = Descent::new(depth_for(self.ctx.program.ops.len()), a_leaf, b_leaf)?;
        Ok(if d.is_leaf() { self.at_trace_leaf(&d) } else { Phase::Trace(d) })
    }

    pub fn mv(&mut self, p: Party, m: Move) -> Res<()> {
        let next = match (self.phase.clone(), m) {
            (Phase::GenReveal { mut a, mut b }, Move::Gen(claim)) => {
                let root = if p == Party::A { self.a_root } else { self.b_root };
                let slot = if p == Party::A { &mut a } else { &mut b };
                if slot.is_some() {
                    return bad("this party already moved");
                }
                if gen_root(&claim) != root {
                    return bad("these tokens and steps root are not what the party's root commits to");
                }
                if !self.ctx.claim_is_well_formed(&claim) {
                    // the root really commits to something that is no possible generation: that party loses at once
                    self.phase = Phase::Done(if p == Party::A { Loser::A } else { Loser::B });
                    return Ok(());
                }
                *slot = Some(claim);
                match (a, b) {
                    (Some(ca), Some(cb)) => self.after_claims(ca, cb)?,
                    (a, b) => Phase::GenReveal { a, b },
                }
            }
            (Phase::Steps(mut d), Move::Children(l, r)) => {
                d.post(p, l, r)?;
                if d.is_leaf() {
                    self.at_steps_leaf(d.index, d.a, d.b)?
                } else {
                    Phase::Steps(d)
                }
            }
            (Phase::Argmax { step }, Move::Argmax { leaf, path, row }) => {
                let (ca, cb) = self.claims.clone().ok_or("the claims are not known")?;
                // the two trees of steps are the same up to this step but may differ after it: each side can only prove the step against its own tree
                if ![&ca, &cb].iter().any(|c| verify_proof(&c.steps_root, leaf, step, &path, depth_for(self.ctx.gen as usize))) {
                    return bad("that is not the trace root of this step");
                }
                let (toks, shapes) = self.ctx.at_step(&ca.tokens[..step])?;
                let _ = toks;
                let last = shapes.len() - 1;
                let vocab = self.ctx.program.vocab();
                if shapes[last] != (1, vocab) {
                    return bad("the program does not end with one row of logits");
                }
                let logits = read_result_span(&row, &leaf, shapes.len(), shapes[last], last, 0, vocab)?;
                let truth = pick(&logits, self.ctx.sampling.as_ref(), &self.ctx.seed, step);
                Phase::Done(match (ca.tokens[step] != truth, cb.tokens[step] != truth) {
                    (true, true) => Loser::Both,
                    (true, false) => Loser::A,
                    (false, true) => Loser::B,
                    (false, false) => return bad("both tokens are right: nothing to judge"),
                })
            }
            (Phase::Trace(mut d), Move::Children(l, r)) => {
                d.post(p, l, r)?;
                if d.is_leaf() {
                    self.at_trace_leaf(&d)
                } else {
                    Phase::Trace(d)
                }
            }
            (Phase::TensorRoots { op, a_leaf, b_leaf, mut a, mut b }, Move::TensorRoot(root)) => {
                let (mine, slot) = if p == Party::A { (a_leaf, &mut a) } else { (b_leaf, &mut b) };
                if slot.is_some() {
                    return bad("this party already moved");
                }
                if trace_leaf(op, &root) != mine {
                    return bad("this tensor root is not the leaf the party committed");
                }
                *slot = Some(root);
                match (a, b) {
                    (Some(ra), Some(rb)) => {
                        let (r, c) = self.ctx.shapes[op];
                        let depth = depth_for(n_chunks(r * c));
                        let descent = Descent::new(depth, ra, rb)?;
                        if descent.is_leaf() {
                            self.chunk_phase(op, 0, ra, rb)
                        } else {
                            Phase::Tensor { op, descent }
                        }
                    }
                    (a, b) => Phase::TensorRoots { op, a_leaf, b_leaf, a, b },
                }
            }
            (Phase::Tensor { op, mut descent }, Move::Children(l, r)) => {
                descent.post(p, l, r)?;
                if descent.is_leaf() {
                    self.chunk_phase(op, descent.index, descent.a, descent.b)
                } else {
                    Phase::Tensor { op, descent }
                }
            }
            (Phase::Chunk { op, chunk, a_leaf, b_leaf, mut a, mut b }, Move::Chunk(vals)) => {
                let (r, c) = self.ctx.shapes[op];
                let (mine, slot) = if p == Party::A { (a_leaf, &mut a) } else { (b_leaf, &mut b) };
                if slot.is_some() {
                    return bad("this party already moved");
                }
                if vals.len() != chunk_len(r * c, chunk) || chunk_leaf(chunk, &vals) != mine {
                    return bad("this chunk is not the leaf the party committed");
                }
                *slot = Some(vals);
                match (&a, &b) {
                    (Some(va), Some(vb)) => {
                        let pos = va.iter().zip(vb).position(|(x, y)| x != y).ok_or_else(|| "the two chunks are equal".to_string())?;
                        Phase::Judge { op, cell: chunk * CHUNK + pos, a_val: va[pos], b_val: vb[pos] }
                    }
                    _ => Phase::Chunk { op, chunk, a_leaf, b_leaf, a, b },
                }
            }
            (Phase::Judge { op, cell, a_val, b_val }, Move::Evidence(ev)) => {
                let mut src = Judged { ctx: &self.ctx, a_root: self.a_root, b_root: self.b_root, k: op, ev: ev.0.iter() };
                let truth = compute_cell(&self.ctx.program, &self.ctx.shapes, op, cell, &mut src)?;
                if src.ev.next().is_some() {
                    return bad("the evidence holds openings that were not needed");
                }
                Phase::Done(match (a_val != truth, b_val != truth) {
                    (true, true) => Loser::Both,
                    (true, false) => Loser::A,
                    (false, true) => Loser::B,
                    (false, false) => return bad("both values are right: nothing to judge"),
                })
            }
            (Phase::Done(_), _) => return bad("the dispute is over"),
            _ => return bad("that move is not expected now"),
        };
        self.phase = next;
        Ok(())
    }
}

// ------------------------------------------------------------------ the honest executor

/// What an honest executor does in a dispute: it answers from its own trace.
pub struct Prover {
    pub model: Arc<Model>,
    pub trace: Trace,
    weights: Arc<MerkleTree>,
    tokens: Vec<u32>,
    tensor_input: bool,
    /// Set for a generation job: the claim, the step roots, and the recomputation of any step on demand.
    gen: Option<Box<GenRun>>,
    /// Merkle trees of the tensors recently opened with `open_span` (anybody may ask: building one is a hash of the whole tensor, up to tens of MB).
    span_trees: Mutex<Vec<(usize, Arc<MerkleTree>)>>,
    /// Set for a lean run (`run_lean_traced`): which tensors of `trace` are held (the others are empty and are computed again when somebody needs them).
    held: Option<Vec<bool>>,
}

/// The trace of the job that was computed again most recently, for all the lean provers of the process: at most one at a time (a trace is gigabytes), keyed by its root.
static RECOMPUTED: Mutex<Option<(Hash, Arc<Vec<Vec<i16>>>, std::time::Instant)>> = Mutex::new(None);
/// How long a recomputed trace stays in memory after its last use (audit 2026-12-21, B3: after a dispute it held gigabytes for ever).
const RECOMPUTED_TTL: std::time::Duration = std::time::Duration::from_secs(120);

/// The tensors of a trace: the ones the prover holds, or the whole trace computed again.
enum Tensors<'a> {
    Own(&'a [Vec<i16>]),
    Again(Arc<Vec<Vec<i16>>>),
}

impl std::ops::Deref for Tensors<'_> {
    type Target = [Vec<i16>];
    fn deref(&self) -> &[Vec<i16>] {
        match self {
            Tensors::Own(t) => t,
            Tensors::Again(t) => t,
        }
    }
}

/// What an executor of a generation job keeps: not the traces of its steps (far too big), only their roots; a step is computed again
/// when a dispute reaches it.
pub struct GenRun {
    prompt: Vec<u32>,
    pub claim: GenClaim,
    steps: Vec<Hash>,
    tree: MerkleTree,
    cheat: Option<(usize, usize)>,
    cache: Mutex<Option<(usize, Arc<Prover>)>>,
}

/// One step of a generation: the program on `ids`; `cheat` = (step, operation) puts one wrong value in that operation of that step (tests).
fn run_step(model: &Model, ids: &[u32], step: usize, cheat: Option<(usize, usize)>, prev: Option<&[Vec<i16>]>) -> Res<(Vec<Vec<i16>>, Option<Vec<Hash>>, bool)> {
    let shapes = model.program.shapes_for(ids.len())?;
    // the run before is usable only when it is the honest run of the sequence one token shorter
    // VEARL_NO_INCREMENTAL=1: always the full run (to measure the gain, or as a safety valve)
    let prev = prev.filter(|_| std::env::var_os("VEARL_NO_INCREMENTAL").is_none());
    let prev_shapes = match prev {
        Some(_) if cheat.map_or(true, |(s, _)| s != step && s + 1 != step) && ids.len() > 1 => Some(model.program.shapes_for(ids.len() - 1)?),
        _ => None,
    };
    let pv = prev.zip(prev_shapes).map(|(tensors, shapes)| Prev { tensors, shapes });
    let used_prev = pv.is_some();
    let mut bump = |k: usize, cell: usize, v: i16| {
        if cheat == Some((step, k)) && cell == (k * 131 + 17) % (shapes[k].0 * shapes[k].1) {
            if v >= 32766 { v - 1 } else { v + 1 }
        } else {
            v
        }
    };
    let tamper: Tamper = if cheat.is_some_and(|(s, _)| s == step) { Some(&mut bump) } else { None };
    let (tensors, roots) = run_input_core_t(model, &Input::Tokens(ids.to_vec()), tamper, pv.as_ref())?;
    Ok((tensors, roots, used_prev))
}

struct Recording<'p> {
    pr: &'p Prover,
    direct: Direct<'p>,
    out: Vec<Opening>,
}

impl Prover {
    fn chunk_opens(&self, tree: &MerkleTree, vals: &[i16], lo: usize, len: usize) -> Vec<ChunkOpen> {
        (lo / CHUNK..=(lo + len - 1) / CHUNK)
            .map(|ci| ChunkOpen { index: ci as u32, vals: vals[ci * CHUNK..(ci * CHUNK + CHUNK).min(vals.len())].to_vec(), path: tree.proof(ci) })
            .collect()
    }
}

impl Source for Recording<'_> {
    fn token(&mut self, t: usize) -> Res<u32> {
        self.direct.token(t)
    }
    fn tensor(&mut self, src: usize, lo: usize, len: usize) -> Res<Vec<i16>> {
        let v = self.direct.tensor(src, lo, len)?;
        let full = &self.direct.tensors[src];
        let tree = tensor_tree(full);
        let trace_path = if src == 0 && self.pr.tensor_input { vec![] } else { self.pr.trace.tree.proof(src) };
        self.out.push(Opening::Tensor { src: src as u32, tensor_root: self.pr.trace.roots[src], trace_path, chunks: self.pr.chunk_opens(&tree, full, lo, len) });
        Ok(v)
    }
    fn weight(&mut self, mat: usize, row: usize) -> Res<(Vec<i8>, u16, u8)> {
        let (data, m, s) = self.direct.weight(mat, row)?;
        let g = self.pr.model.program.row_base(mat) + row;
        self.out.push(Opening::Weight { mat: mat as u32, row: row as u32, m, s, data: data.clone(), path: self.pr.weights.proof(g) });
        Ok((data, m, s))
    }
    fn table(&mut self, id: usize, lo: usize, len: usize) -> Res<Vec<i16>> {
        let v = self.direct.table(id, lo, len)?;
        let full = &self.pr.model.tables[id];
        self.out.push(Opening::Table { id: id as u32, chunks: self.pr.chunk_opens(&tensor_tree(full), full, lo, len) });
        Ok(v)
    }
}

impl Prover {
    /// An executor whose job has a fixed input tensor (copies the model and builds the weights tree: for tests and small models).
    pub fn new(model: &Model, tensors: Vec<Vec<i16>>) -> Prover {
        Prover { model: Arc::new(model.clone()), trace: Trace::new(tensors), weights: Arc::new(model.weights_tree()), tokens: vec![], tensor_input: true, gen: None, span_trees: Mutex::new(vec![]), held: None }
    }

    /// An executor whose job is a list of tokens (copies the model: for tests and small models).
    pub fn with_tokens(model: &Model, tensors: Vec<Vec<i16>>, tokens: Vec<u32>) -> Prover {
        Prover { model: Arc::new(model.clone()), trace: Trace::new(tensors), weights: Arc::new(model.weights_tree()), tokens, tensor_input: false, gen: None, span_trees: Mutex::new(vec![]), held: None }
    }

    /// A worker that keeps its model and the Merkle tree of its weights in memory and answers many jobs with them.
    pub fn shared(model: Arc<Model>, weights: Arc<MerkleTree>, tensors: Vec<Vec<i16>>, tokens: Vec<u32>) -> Prover {
        Prover::shared_traced(model, weights, tensors, None, tokens)
    }

    /// `shared` with the Merkle roots of the tensors when a card hashed them (`run_loaded_traced`).
    pub fn shared_traced(model: Arc<Model>, weights: Arc<MerkleTree>, tensors: Vec<Vec<i16>>, roots: Option<Vec<Hash>>, tokens: Vec<u32>) -> Prover {
        let tensor_input = matches!(model.program.ops[0], Op::Input { .. });
        let trace = match roots {
            Some(r) => Trace::from_roots(tensors, r),
            None => Trace::new(tensors),
        };
        Prover { model, trace, weights, tokens, tensor_input, gen: None, span_trees: Mutex::new(vec![]), held: None }
    }

    /// A prover of a lean run (`run_lean_traced`): holds the output and the roots; the rest of the trace is computed again, and checked against the roots, if a dispute or a
    /// request needs it. An executor that cannot reproduce its own roots cannot answer, which is a lost dispute and never a wrong answer.
    pub fn shared_lean(model: Arc<Model>, weights: Arc<MerkleTree>, tensors: Vec<Vec<i16>>, roots: Vec<Hash>, held: Vec<bool>, tokens: Vec<u32>) -> Prover {
        let mut p = Prover::shared_traced(model, weights, tensors, Some(roots), tokens);
        p.held = Some(held);
        p
    }

    /// Every tensor of the trace: what the prover holds, or (lean run) the whole program computed again and compared with the roots it committed to.
    fn tensors(&self) -> Res<Tensors<'_>> {
        if self.held.is_none() {
            return Ok(Tensors::Own(&self.trace.tensors));
        }
        let key = self.trace.root();
        let mut slot = RECOMPUTED.relock();
        if let Some((k, t, used)) = slot.as_mut() {
            if *k == key {
                *used = std::time::Instant::now();
                return Ok(Tensors::Again(t.clone()));
            }
        }
        *slot = None; // the memory of the one before goes first
        let (tensors, roots) = run_loaded_traced(&self.model, &Input::Tokens(self.tokens.clone()), None)?;
        let ok = match roots {
            Some(r) => r == self.trace.roots,
            None => tensors.len() == self.trace.roots.len() && tensors.iter().zip(&self.trace.roots).all(|(t, r)| tensor_root(t) == *r),
        };
        if !ok {
            return bad("the trace computed again is not the one committed to");
        }
        let t = Arc::new(tensors);
        *slot = Some((key, t.clone(), std::time::Instant::now()));
        // the memory goes back once nobody has needed this trace for a while
        std::thread::spawn(move || loop {
            std::thread::sleep(std::time::Duration::from_secs(15));
            let mut slot = RECOMPUTED.relock();
            match slot.as_ref() {
                Some((k, _, used)) if *k == key => {
                    if used.elapsed() >= RECOMPUTED_TTL {
                        *slot = None;
                        return;
                    }
                }
                _ => return, // another trace took the place (its own timer runs)
            }
        });
        Ok(Tensors::Again(t))
    }

    /// An executor of a generation job: runs the program once per generated token (greedy), keeping only the roots of the steps and the
    /// last trace. `cheat` = (step, operation): TEST ONLY, one wrong value in that operation of that step.
    pub fn generate(model: Arc<Model>, weights: Arc<MerkleTree>, prompt: Vec<u32>, gen: u32, eos: Option<u32>, cheat: Option<(usize, usize)>) -> Res<Prover> {
        Prover::generate_sampled(model, weights, prompt, gen, eos, cheat, None)
    }

    /// Like `generate`; `sampler` = (how, seed): the tokens are drawn instead of taken at the argmax.
    pub fn generate_sampled(model: Arc<Model>, weights: Arc<MerkleTree>, prompt: Vec<u32>, gen: u32, eos: Option<u32>, cheat: Option<(usize, usize)>, sampler: Option<(Sampling, Hash)>) -> Res<Prover> {
        model.check()?; // once: the steps of the generation run unchecked
        Prover::generate_checked(model, weights, prompt, gen, eos, cheat, sampler)
    }

    /// `generate_sampled` for a model that has been checked already (`Model::load` does it, and a worker keeps it unchanged behind an `Arc`): a check reads
    /// every weight and takes about two seconds on a 4B model, which a job must not pay again. The steps are the same ones.
    pub fn generate_checked(model: Arc<Model>, weights: Arc<MerkleTree>, prompt: Vec<u32>, gen: u32, eos: Option<u32>, cheat: Option<(usize, usize)>, sampler: Option<(Sampling, Hash)>) -> Res<Prover> {
        let vocab = model.program.vocab();
        let (mut tokens, mut steps) = (vec![], vec![]);
        let mut last = None;
        // the card keeps the run before between two steps (lean runs); it gives that memory back when the generation is over, however it ends
        struct ReleaseCard(Arc<Model>);
        impl Drop for ReleaseCard {
            fn drop(&mut self) {
                if let Some(a) = self.0.accel.as_ref() {
                    a.release();
                }
            }
        }
        let _release = ReleaseCard(model.clone());
        let mut last_held: Option<Vec<bool>> = None; // set when the trace of the last step is lean (only its output is on the host)
        let epoch = || std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64());
        let debug = std::env::var_os("VEARL_INC_DEBUG").is_some();
        if debug {
            eprintln!("BENCH_START {:.3}", epoch());
        }
        for step in 0..gen as usize {
            let mut ids = prompt.clone();
            ids.extend_from_slice(&tokens);
            let t_step = std::time::Instant::now();
            // an honest step on a card that keeps the trace: the tensors stay there, the host gets the logits and the roots; the rows of the earlier tokens are the ones of
            // the run before, which the card kept (no copy of the trace to the host and back, no Linear product for rows that exist)
            let lean = if cheat.is_none() { run_lean_traced(&model, &ids, true)? } else { None };
            let prev_tensors = if last_held.is_some() { None } else { last.as_ref().map(|(t, _): &(Trace, Vec<u32>)| t.tensors.as_slice()) };
            let (tensors, roots, used_prev) = match lean {
                Some((t, r, h)) => {
                    last_held = Some(h);
                    (t, Some(r), false)
                }
                None => {
                    last_held = None;
                    run_step(&model, &ids, step, cheat, prev_tensors)?
                }
            };
            let t_run = t_step.elapsed().as_secs_f64();
            let logits = tensors.last().ok_or("an empty program")?;
            if logits.len() != vocab {
                return bad("the program does not end with one row of logits");
            }
            let tok = match &sampler {
                Some((s, seed)) => pick(logits, Some(s), seed, step),
                None => argmax(logits),
            };
            let t_h = std::time::Instant::now();
            let trace = match (&last, roots) {
                (_, Some(r)) => Trace::from_roots(tensors, r), // the card hashed every tensor
                (Some((pt, _)), None) if used_prev && pt.leaves.iter().all(|l| !l.is_empty()) => Trace::after(tensors, pt, &model, ids.len(), ids.len() - 1)?,
                _ => Trace::new(tensors),
            };
            if std::env::var_os("VEARL_INC_DEBUG").is_some() {
                eprintln!("[step {step}] run {t_run:.2}s, trace hashing {:.2}s", t_h.elapsed().as_secs_f64());
            }
            steps.push(trace.root());
            tokens.push(tok);
            let t_drop = std::time::Instant::now();
            last = Some((trace, ids)); // gives back the trace of the step before
            if std::env::var_os("VEARL_INC_DEBUG").is_some() {
                eprintln!("[step {step}] total {:.3}s (the trace before given back in {:.3}s)", t_step.elapsed().as_secs_f64(), t_drop.elapsed().as_secs_f64());
            }
            if Some(tok) == eos {
                break;
            }
        }
        if debug {
            eprintln!("BENCH_END {:.3}", epoch());
        }
        let (trace, ids) = last.ok_or("nothing was generated")?;
        let tree = steps_tree(&steps, gen);
        let claim = GenClaim { tokens, steps_root: tree.root() };
        let run = GenRun { prompt, claim, steps, tree, cheat, cache: Mutex::new(None) };
        Ok(Prover { model, trace, weights, tokens: ids, tensor_input: false, gen: Some(Box::new(run)), span_trees: Mutex::new(vec![]), held: last_held })
    }

    /// TEST ONLY: claims another token at `step` while keeping the steps (a wrong argmax).
    pub fn lie_about_token(&mut self, step: usize, tok: u32) {
        if let Some(g) = self.gen.as_mut() {
            g.claim.tokens[step] = tok;
        }
    }

    /// The root this executor reveals: the trace root of a one-pass job, the generation root of a generation job.
    pub fn root(&self) -> Hash {
        match &self.gen {
            Some(g) => gen_root(&g.claim),
            None => self.trace.root(),
        }
    }

    /// What a client asks of an executor of a generation job: the tokens and the steps root (they hash to the agreed root).
    pub fn claim(&self) -> Option<&GenClaim> {
        self.gen.as_ref().map(|g| &g.claim)
    }

    /// The trace of step `step` of a generation job (computed again, and kept for the next move of the dispute).
    fn step_prover(&self, step: usize) -> Option<Arc<Prover>> {
        let g = self.gen.as_ref()?;
        let mut cache = g.cache.relock();
        if let Some((s, p)) = cache.as_ref() {
            if *s == step {
                return Some(p.clone());
            }
        }
        let mut ids = g.prompt.clone();
        ids.extend_from_slice(g.claim.tokens.get(..step)?);
        let tensors = run_step(&self.model, &ids, step, g.cheat, None).ok()?.0;
        let p = Arc::new(Prover::shared(self.model.clone(), self.weights.clone(), tensors, ids));
        *cache = Some((step, p.clone()));
        Some(p)
    }

    /// The Merkle tree of the output of `op`, kept for the next requests (at most 4 tensors: a hostile client asking for one value of each of many operations cannot make the worker hash them all again and again).
    fn span_tree(&self, op: usize, full: &[i16]) -> Arc<MerkleTree> {
        let mut c = self.span_trees.relock();
        if let Some(i) = c.iter().position(|(o, _)| *o == op) {
            return c[i].1.clone();
        }
        let t = Arc::new(tensor_tree(full));
        if c.len() >= 4 {
            c.remove(0);
        }
        c.push((op, t.clone()));
        t
    }

    /// Opens `len` values of the output of operation `op` from `lo` against the trace root (what a client asks for to read its result).
    pub fn open_span(&self, op: usize, lo: usize, len: usize) -> Res<Opening> {
        let held = self.trace.tensors.get(op).ok_or_else(|| "no such operation".to_string())?;
        // a lean prover serves the output it kept and nothing else: anybody may ask for a span, and a whole program computed again for each unauthenticated request
        // would be a way to occupy the card. (A dispute needs the other tensors and computes them again: it is bound to a stake.)
        if self.held.as_ref().is_some_and(|h| !h[op]) {
            return bad("this job keeps only its result");
        }
        let full: &[i16] = held;
        if len == 0 || lo.checked_add(len).map_or(true, |e| e > full.len()) {
            return bad("span out of the tensor");
        }
        let trace_path = if op == 0 && self.tensor_input { vec![] } else { self.trace.tree.proof(op) };
        Ok(Opening::Tensor { src: op as u32, tensor_root: self.trace.roots[op], trace_path, chunks: self.chunk_opens(&self.span_tree(op, full), full, lo, len) })
    }

    pub fn evidence(&self, op: usize, cell: usize) -> Res<Evidence> {
        let shapes = self.model.program.shapes_for(self.tokens.len())?;
        let all = self.tensors()?;
        let mut rec = Recording { pr: self, direct: Direct { model: &self.model, tensors: &all, tokens: &self.tokens }, out: vec![] };
        compute_cell(&self.model.program, &shapes, op, cell, &mut rec)?;
        Ok(Evidence(rec.out))
    }

    /// The move this executor makes now, if it has one to make.
    pub fn next_move(&self, d: &Dispute, p: Party) -> Option<Move> {
        if let Some(g) = &self.gen {
            let mine = if p == Party::A { Party::A } else { Party::B };
            let _ = mine;
            match &d.phase {
                Phase::GenReveal { a, b } if (if p == Party::A { a } else { b }).is_none() => return Some(Move::Gen(g.claim.clone())),
                Phase::Steps(ds) if !ds.has_posted(p) => {
                    return Some(Move::Children(g.tree.at(ds.level - 1, 2 * ds.index), g.tree.at(ds.level - 1, 2 * ds.index + 1)));
                }
                Phase::Argmax { step } => {
                    let inner = self.step_prover(*step)?;
                    let last = inner.model.program.ops.len() - 1;
                    let row = inner.open_span(last, 0, inner.model.program.vocab()).ok()?;
                    return Some(Move::Argmax { leaf: *g.steps.get(*step)?, path: g.tree.proof(*step), row });
                }
                Phase::Done(_) => return None,
                _ => {}
            }
            if d.ctx.gen == 0 {
                // the dispute was re-rooted at one step: the rest is the ordinary game on that step's trace
                let j = d.ctx.tokens.len().checked_sub(g.prompt.len())?;
                return self.step_prover(j)?.next_move(d, p);
            }
            return None;
        }
        match &d.phase {
            Phase::Trace(ds) if !ds.has_posted(p) => {
                let (l, r) = (self.trace.tree.at(ds.level - 1, 2 * ds.index), self.trace.tree.at(ds.level - 1, 2 * ds.index + 1));
                Some(Move::Children(l, r))
            }
            Phase::TensorRoots { op, a, b, .. } if (if p == Party::A { a } else { b }).is_none() => Some(Move::TensorRoot(self.trace.roots[*op])),
            Phase::Tensor { op, descent } if !descent.has_posted(p) => {
                let t = tensor_tree(&self.tensors().ok()?[*op]);
                Some(Move::Children(t.at(descent.level - 1, 2 * descent.index), t.at(descent.level - 1, 2 * descent.index + 1)))
            }
            Phase::Chunk { op, chunk, a, b, .. } if (if p == Party::A { a } else { b }).is_none() => {
                let all = self.tensors().ok()?;
                let t = &all[*op];
                Some(Move::Chunk(t[chunk * CHUNK..(chunk * CHUNK + CHUNK).min(t.len())].to_vec()))
            }
            Phase::Judge { op, cell, .. } => self.evidence(*op, *cell).ok().map(Move::Evidence),
            _ => None,
        }
    }
}

/// What a client does with the opening it asked an executor for: reads `len` values of the output of operation `op` of a job whose
/// trace root is `trace_root` (the agreed root on the chain), after checking every hash. `shape` is that operation's shape.
pub fn read_result_span(opening: &Opening, trace_root: &Hash, n_ops: usize, shape: (usize, usize), op: usize, lo: usize, len: usize) -> Res<Vec<i16>> {
    let Opening::Tensor { src, tensor_root: tr, trace_path, chunks } = opening else { return bad("a tensor opening was expected") };
    if *src as usize != op {
        return bad("the opening is of another operation");
    }
    if !verify_proof(trace_root, trace_leaf(op, tr), op, trace_path, depth_for(n_ops)) {
        return bad("the tensor is not in the agreed trace");
    }
    read_span(chunks, tr, shape.0 * shape.1, lo, len)
}

/// One cell of operation `k` computed by the judge's function from the full tensors of a reference execution (tests, tools).
pub fn reference_cell(model: &Model, tokens: &[u32], tensors: &[Vec<i16>], k: usize, cell: usize) -> Res<i16> {
    let shapes = model.program.shapes_for(tokens.len())?;
    compute_cell(&model.program, &shapes, k, cell, &mut Direct { model, tensors, tokens })
}

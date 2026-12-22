//! The incremental engine of the programs of version 2 (docs/28): a sequence is fed block by block (a chunk of the prompt, or one new token), the keys and the
//! values of the earlier tokens stay in a cache, and every output is hashed into its Merkle tree as it is computed and then dropped. The roots are exactly the
//! ones of a run that computes every tensor at once: the size of the blocks changes the speed and the memory, never a value.
//!
//! This file is the reference on the CPU; the card has its own engine behind the same trait (`StreamEngine`).
use crate::crypto::*;
use crate::infer::*;
use crate::int16;

fn bad<T>(m: &str) -> Res<T> {
    Err(m.to_string())
}

/// Merkle root of a tensor whose values arrive in order: the hashes of the finished subtrees (one per level) and the values of the unfinished chunk.
#[derive(Clone, Default)]
pub struct Commit {
    partial: Vec<i16>,
    leaves: usize,
    levels: Vec<Option<Hash>>,
}

impl Commit {
    pub fn push(&mut self, mut vals: &[i16]) {
        if !self.partial.is_empty() {
            let n = (CHUNK - self.partial.len()).min(vals.len());
            self.partial.extend_from_slice(&vals[..n]);
            vals = &vals[n..];
            if self.partial.len() < CHUNK {
                return;
            }
            let full = std::mem::take(&mut self.partial);
            self.push_leaf(chunk_leaf(self.leaves, &full));
        }
        let whole = vals.len() / CHUNK;
        let base = self.leaves;
        let hashes: Vec<Hash> = if whole < 16 { (0..whole).map(|c| chunk_leaf(base + c, &vals[c * CHUNK..(c + 1) * CHUNK])).collect() } else { par_map(whole, |c| chunk_leaf(base + c, &vals[c * CHUNK..(c + 1) * CHUNK])) };
        for x in hashes {
            self.push_leaf(x);
        }
        self.partial.extend_from_slice(&vals[whole * CHUNK..]);
    }

    pub fn push_leaf(&mut self, mut cur: Hash) {
        self.leaves += 1;
        for l in 0.. {
            if l == self.levels.len() {
                self.levels.push(None);
            }
            match self.levels[l].take() {
                Some(left) => cur = node(&left, &cur),
                None => {
                    self.levels[l] = Some(cur);
                    return;
                }
            }
        }
    }

    /// The state of a tree that another engine built: the values of its unfinished chunk, its number of finished chunks and the finished subtrees, one per level (those
    /// of the bits set in that number; the others are ignored).
    pub fn from_state(partial: Vec<i16>, leaves: usize, subtree: impl Fn(usize) -> Hash) -> Commit {
        let levels = (0..usize::BITS - leaves.leading_zeros()).map(|l| (leaves >> l & 1 == 1).then(|| subtree(l as usize))).collect();
        Commit { partial, leaves, levels }
    }

    /// The root over what was pushed so far (`tensor_root` of the same values); more values may still be pushed.
    pub fn root(&self) -> Hash {
        if !self.partial.is_empty() {
            let mut c = Commit { partial: vec![], leaves: self.leaves, levels: self.levels.clone() };
            c.push_leaf(chunk_leaf(self.leaves, &self.partial));
            return c.root();
        }
        let depth = depth_for(self.leaves.max(1));
        let at = |l: usize| self.levels.get(l).copied().flatten();
        if self.leaves == 1usize << depth {
            return at(depth).expect("a full tree has its root");
        }
        // the missing leaves are zero leaves: fold the finished subtrees from the right
        let (mut zero, mut cur): (Hash, Option<Hash>) = ([0u8; 32], None);
        for l in 0..depth {
            cur = match (at(l), cur) {
                (Some(s), Some(c)) => Some(node(&s, &c)),
                (Some(s), None) => Some(node(&s, &zero)),
                (None, Some(c)) => Some(node(&c, &zero)),
                (None, None) => None,
            };
            zero = node(&zero, &zero);
        }
        cur.unwrap_or(zero)
    }
}

/// TEST ONLY: changes a value of an output, given (operation, position of the token of its row, column, value).
pub type PosTamper<'a> = Option<&'a mut dyn FnMut(usize, usize, usize, i16) -> i16>;

/// What a finished run leaves: the Merkle root of every tensor, and the tensors that were asked for (the others are empty).
pub struct StreamOut {
    pub roots: Vec<Hash>,
    pub kept: Vec<Vec<i16>>,
}

/// One sequence being computed. Whoever drives it feeds the tokens in order.
pub trait StreamEngine: Send {
    /// Computes the rows of these tokens; returns the new rows of the last operation (none while the block is before the tail).
    fn feed(&mut self, tokens: &[u32]) -> Res<Vec<i16>>;
    /// The commitment of everything fed so far.
    fn finish(self: Box<Self>) -> Res<StreamOut>;
}

/// Several sequences at once on the same model, each with its own keys, values and trees: a step takes new tokens of some of them, computes their rows together and
/// returns, for each, the new rows of the last operation. Nothing of a sequence ever depends on the others in the step (tests/infer_v2_gpu.rs).
pub trait BatchEngine: Send {
    fn open(&mut self, tail_from: usize, max_len: usize, keep: &[bool]) -> Res<usize>;
    /// Lets the sequence start from the beginning of a finished one of the same `scope`, and later ones from it; before its first token. Same values, same roots, less
    /// time. The time tells whoever can choose a scope what was asked in it: requests that must not learn about each other never share one.
    fn share(&mut self, _id: usize, _scope: Hash) {}
    fn step(&mut self, feeds: &[(usize, &[u32])]) -> Res<Vec<Vec<i16>>>;
    /// The commitment of a sequence, which is closed.
    fn finish(&mut self, id: usize) -> Res<StreamOut>;
    fn close(&mut self, id: usize);
}

/// `BatchEngine` on the reference engine: the sequences one after the other.
pub struct CpuBatch<'m> {
    model: &'m Model,
    seqs: std::collections::HashMap<usize, Session<'m>>,
    next: usize,
}

impl<'m> CpuBatch<'m> {
    pub fn new(model: &'m Model) -> CpuBatch<'m> {
        CpuBatch { model, seqs: Default::default(), next: 0 }
    }
}

impl BatchEngine for CpuBatch<'_> {
    fn open(&mut self, tail_from: usize, max_len: usize, keep: &[bool]) -> Res<usize> {
        let s = Session::new(self.model, tail_from, max_len, keep.to_vec())?;
        self.next += 1;
        self.seqs.insert(self.next, s);
        Ok(self.next)
    }
    fn step(&mut self, feeds: &[(usize, &[u32])]) -> Res<Vec<Vec<i16>>> {
        feeds.iter().map(|(id, t)| self.seqs.get_mut(id).ok_or("no such sequence")?.feed_blocks(t)).collect()
    }
    fn finish(&mut self, id: usize) -> Res<StreamOut> {
        self.seqs.remove(&id).ok_or("no such sequence")?.out()
    }
    fn close(&mut self, id: usize) {
        self.seqs.remove(&id);
    }
}

/// One sequence on the card, that the reference engine takes over if the card fails (a warning says so): slower, the same values.
struct Guarded<'m> {
    model: &'m Model,
    tail_from: usize,
    max_len: usize,
    keep: Vec<bool>,
    fed: Vec<u32>,
    card: Option<(Box<dyn BatchEngine + 'm>, usize)>,
    cpu: Option<Session<'m>>,
}

impl Guarded<'_> {
    fn to_cpu(&mut self, why: &str) -> Res<()> {
        eprintln!("[infer] the card gave up on a sequence ({why}): it goes on with the CPU, more slowly");
        if let Some((mut b, id)) = self.card.take() {
            b.close(id);
        }
        let mut s = Session::new(self.model, self.tail_from, self.max_len, self.keep.clone())?;
        if !self.fed.is_empty() {
            s.feed_blocks(&self.fed)?;
        }
        self.cpu = Some(s);
        Ok(())
    }
}

impl StreamEngine for Guarded<'_> {
    fn feed(&mut self, tokens: &[u32]) -> Res<Vec<i16>> {
        if let Some((b, id)) = self.card.as_mut() {
            match b.step(&[(*id, tokens)]) {
                Ok(mut r) => {
                    self.fed.extend_from_slice(tokens);
                    return r.pop().ok_or_else(|| "the card returned nothing".into());
                }
                Err(e) => self.to_cpu(&e)?,
            }
        }
        let r = self.cpu.as_mut().ok_or("no engine")?.feed_blocks(tokens)?;
        self.fed.extend_from_slice(tokens);
        Ok(r)
    }
    fn finish(mut self: Box<Self>) -> Res<StreamOut> {
        if let Some((b, id)) = self.card.as_mut() {
            match b.finish(*id) {
                Ok(o) => return Ok(o),
                Err(e) => self.to_cpu(&e)?,
            }
        }
        self.cpu.take().ok_or("no engine")?.out()
    }
}

/// The reference engine.
pub struct Session<'m> {
    model: &'m Model,
    /// position of the first token whose row is in the tail
    tail_from: usize,
    max_len: usize,
    n: usize,
    cols: Vec<usize>,
    in_tail: Vec<bool>,
    last_use: Vec<usize>,
    commits: Vec<Commit>,
    /// keys and values of every `Attention` (all the rows fed so far)
    cache: Vec<(Vec<i16>, Vec<i16>)>,
    keep: Vec<bool>,
    kept: Vec<Vec<i16>>,
    whole: bool,
}

impl<'m> Session<'m> {
    /// A sequence of at most `max_len` tokens whose tail starts at the token `tail_from`. `keep[k]`: give back tensor `k` at the end.
    pub fn new(model: &'m Model, tail_from: usize, max_len: usize, keep: Vec<bool>) -> Res<Session<'m>> {
        let p = &model.program;
        if p.version() != 2 || tail_from >= max_len || keep.len() != p.ops.len() {
            return bad("this engine runs programs of version 2, with at least one row in the tail");
        }
        let shapes = p.shapes_tail(max_len, max_len - tail_from)?;
        let mut last_use = vec![0; p.ops.len()];
        for (k, op) in p.ops.iter().enumerate() {
            for i in op_inputs(op) {
                last_use[i] = k;
            }
        }
        Ok(Session {
            model,
            tail_from,
            max_len,
            n: 0,
            cols: shapes.iter().map(|s| s.1).collect(),
            in_tail: p.in_tail(),
            last_use,
            commits: vec![Commit::default(); p.ops.len()],
            cache: vec![(vec![], vec![]); p.ops.len()],
            kept: vec![vec![]; p.ops.len()],
            keep,
            whole: !p.is_append_only(),
        })
    }

    /// `feed` of any number of tokens: in blocks when the program allows it. Returns all the new rows of the last operation.
    pub fn feed_blocks(&mut self, tokens: &[u32]) -> Res<Vec<i16>> {
        if self.whole || tokens.len() <= BLOCK {
            return self.feed_with(tokens, None);
        }
        let mut out = vec![];
        for b in tokens.chunks(BLOCK) {
            out.extend(self.feed_with(b, None)?);
        }
        Ok(out)
    }

    /// `feed`, with the hook of the test cheaters.
    pub fn feed_with(&mut self, tokens: &[u32], mut tamper: PosTamper) -> Res<Vec<i16>> {
        let p = &self.model.program;
        let (from, b) = (self.n, tokens.len());
        if b == 0 || from + b > self.max_len {
            return bad("more tokens than the sequence was opened for");
        }
        if self.whole && b != self.max_len {
            return bad("a program that looks at the later tokens is computed in one block");
        }
        if tokens.iter().any(|t| *t as usize >= p.vocab()) {
            return bad("a token is not in the vocabulary");
        }
        let tail_first = self.tail_from.max(from); // position of the first tail row of this block
        let tail_rows = (from + b).saturating_sub(tail_first);
        let shapes: Vec<(usize, usize)> = (0..p.ops.len()).map(|k| (if self.in_tail[k] { tail_rows } else { b }, self.cols[k])).collect();
        let mut tensors: Vec<Vec<i16>> = Vec::with_capacity(p.ops.len());
        for (k, op) in p.ops.iter().enumerate() {
            if shapes[k].0 == 0 {
                tensors.push(vec![]);
                continue;
            }
            let mut out = match op {
                Op::Tail { x } => tensors[*x as usize][(b - tail_rows) * shapes[k].1..].to_vec(),
                Op::Attention { k: ki, v: vi, .. } => {
                    let (kc, vc) = &mut self.cache[k];
                    if kc.is_empty() {
                        kc.reserve(self.max_len * self.cols[*ki as usize]);
                        vc.reserve(self.max_len * self.cols[*vi as usize]);
                    }
                    kc.extend_from_slice(&tensors[*ki as usize]);
                    vc.extend_from_slice(&tensors[*vi as usize]);
                    self.attention(k, op, &tensors, from, b)?
                }
                _ => match self.model.accel.as_ref().and_then(|a| a.compute(self.model, &shapes, k, &tensors, 0)) {
                    Some(r) => r?,
                    None => compute_op(self.model, &shapes, k, &tensors, tokens, None, from)?,
                },
            };
            if let Some(t) = tamper.as_mut() {
                let (first, cols) = (if self.in_tail[k] { tail_first } else { from }, shapes[k].1);
                for (i, v) in out.iter_mut().enumerate() {
                    *v = t(k, first + i / cols, i % cols, *v);
                }
            }
            self.commits[k].push(&out);
            if self.keep[k] {
                self.kept[k].extend_from_slice(&out);
            }
            tensors.push(out);
            for i in op_inputs(op) {
                if self.last_use[i] == k {
                    tensors[i] = vec![]; // nobody reads it any more
                }
            }
        }
        self.n += b;
        Ok(tensors.pop().unwrap_or_default())
    }

    /// The rows `from..from + b` of an attention: the scores, the softmax and the context of `infer::compute_cell`, one row of queries at a time.
    fn attention(&self, at: usize, op: &Op, tensors: &[Vec<i16>], from: usize, b: usize) -> Res<Vec<i16>> {
        let Op::Attention { q, heads, kv_heads, hd, score, soft, ctx, causal, .. } = op else { return bad("not an attention") };
        let (qt, (kc, vc)) = (&tensors[*q as usize], &self.cache[at]);
        let (h, kv, d) = (*heads as usize, *kv_heads as usize, *hd as usize);
        let (dq, dk) = (h * d, kv * d);
        if int16::has_min(qt) || int16::has_min(&kc[from * dk..]) || int16::has_min(&vc[from * dk..]) {
            return bad("activation outside [-32767, 32767]");
        }
        let total = from + b;
        par_units_from(b * dq, d, None, &|first, out| {
            let (i, head) = (first / dq, first % dq / d);
            let (qr, col) = (&qt[first..first + d], head / (h / kv) * d);
            let seen = if *causal { from + i + 1 } else { total };
            let scores = (0..seen).map(|j| int16::scale_sat(int16::dot_i16(qr, &kc[j * dk + col..j * dk + col + d]), score.0, score.1)).collect::<Result<Vec<i16>, _>>().map_err(|e| e.to_string())?;
            let weights = int16::softmax_row(&scores, soft.0, soft.1).map_err(|e| e.to_string())?;
            let mut acc = vec![0i64; d];
            for (j, w) in weights.iter().enumerate().filter(|(_, w)| **w != 0) {
                for (a, v) in acc.iter_mut().zip(&vc[j * dk + col..j * dk + col + d]) {
                    *a += *w as i64 * *v as i64;
                }
            }
            for (o, a) in out.iter_mut().zip(&acc) {
                *o = int16::scale_sat(*a, ctx.0, ctx.1).map_err(|e| e.to_string())?;
            }
            Ok(())
        })
    }

    pub fn out(self) -> Res<StreamOut> {
        if self.n <= self.tail_from {
            return bad("the sequence stopped before its tail");
        }
        Ok(StreamOut { roots: self.commits.iter().map(|c| c.root()).collect(), kept: self.kept })
    }
}

impl StreamEngine for Session<'_> {
    fn feed(&mut self, tokens: &[u32]) -> Res<Vec<i16>> {
        self.feed_blocks(tokens)
    }
    fn finish(self: Box<Self>) -> Res<StreamOut> {
        self.out()
    }
}

/// Tokens of a prompt computed at once by the reference engine.
pub const BLOCK: usize = 256;

/// A test cheater: one wrong value, at (operation, position of the token, column).
pub type Cheat = Option<(usize, usize, usize)>;

pub fn bump(v: i16) -> i16 {
    if v >= 32766 { v - 1 } else { v + 1 }
}

/// The scope of the jobs of the chain: their inputs are public, there is nothing to hide between two of them.
pub fn public_scope() -> Hash {
    *blake3::hash(b"vearl/stream/public").as_bytes()
}

/// Opens a sequence: on the card when it takes it, otherwise here. `scope`: see `BatchEngine::share`.
pub fn open<'m>(model: &'m Model, tail_from: usize, max_len: usize, keep: &[bool], scope: Option<Hash>) -> Res<Box<dyn StreamEngine + 'm>> {
    let cpu = Session::new(model, tail_from, max_len, keep.to_vec())?; // (it also checks the shapes)
    if let Some(mut b) = model.accel.as_ref().and_then(|a| a.open_batch(model)) {
        match b.open(tail_from, max_len, keep) {
            Ok(id) => {
                if let Some(s) = scope {
                    b.share(id, s);
                }
                return Ok(Box::new(Guarded { model, tail_from, max_len, keep: keep.to_vec(), fed: vec![], card: Some((b, id)), cpu: None }));
            }
            Err(e) => eprintln!("[infer] a sequence of {max_len} tokens does not go on the card ({e}): computed on the CPU, more slowly"),
        }
    }
    Ok(Box::new(cpu))
}

/// The whole program on `tokens` with `tail` rows in the tail: the roots of all the tensors and the ones asked for.
pub fn run_keep(model: &Model, tokens: &[u32], tail: usize, keep: &[bool], cheat: Cheat) -> Res<StreamOut> {
    let n = tokens.len();
    if tail == 0 || tail > n {
        return bad("the rows of the tail are not in the sequence");
    }
    let block = if model.program.is_append_only() { BLOCK } else { n };
    if let Some((op, pos, col)) = cheat {
        let mut s = Session::new(model, n - tail, n, keep.to_vec())?;
        for b in tokens.chunks(block) {
            s.feed_with(b, Some(&mut |k, p, c, v| if (k, p, c) == (op, pos, col) { bump(v) } else { v }))?;
        }
        return s.out();
    }
    let mut s = open(model, n - tail, n, keep, None)?;
    s.feed(tokens)?; // (the engine chooses its blocks)
    s.finish()
}

/// Every tensor, computed in one block; `tamper` receives (operation, cell, value) like the engine of version 1 (tests).
pub(crate) fn run_all_tensors(model: &Model, tokens: &[u32], tail: usize, tamper: Tamper) -> Res<Vec<Vec<i16>>> {
    let n = tokens.len();
    if tail == 0 || tail > n {
        return bad("the rows of the tail are not in the sequence");
    }
    let mut s = Session::new(model, n - tail, n, vec![true; model.program.ops.len()])?;
    match tamper {
        None => s.feed_with(tokens, None)?,
        Some(t) => {
            let (cols, in_tail) = (s.cols.clone(), s.in_tail.clone());
            s.feed_with(tokens, Some(&mut |k, p, c, v| t(k, (p - if in_tail[k] { n - tail } else { 0 }) * cols[k] + c, v)))?
        }
    };
    Ok(s.out()?.kept)
}

//! The matrix products of large-model inference on an NVIDIA GPU (feature `gpu`, kernel `gpu/vearl_int16.cu`).
//!
//! An `Accel` of `infer`: it must return exactly what the CPU code returns. It handles the operations that cost the time (Linear,
//! MatMulT, Scores, Context, Softmax); everything else stays on the CPU. Any failure (no memory, a CUDA error) makes the CPU do the
//! operation: slower, never different. A card that fails the self-test at load time is not used at all.

use crate::crypto::Hash;
use crate::infer::{Accel, Model, Op, Res, RunAll, WMat};
use crate::int16;
use crate::relock::Relock;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;

extern "C" {
    fn vearl_i16_new(dev: i32) -> *mut c_void;
    fn vearl_i16_exp2(p: *mut c_void, table: *const i64) -> i32;
    fn vearl_i16_softmax(p: *mut c_void, rows: i32, cols: i32, m: i32, s: i32, causal: i32) -> i32;
    fn vearl_i16_free(p: *mut c_void);
    fn vearl_i16_mat(p: *mut c_void, w: *const i8, rows: i32, cols: i32, m: *const u16, s: *const u8) -> i32;
    fn vearl_i16_load(p: *mut c_void, slot: i32, data: *const i16, len: usize) -> i32;
    fn vearl_i16_out_begin(p: *mut c_void, len: usize) -> i32;
    fn vearl_i16_out_end(p: *mut c_void, data: *mut i16, len: usize) -> i32;
    fn vearl_i16_linear(p: *mut c_void, handle: i32, off: usize, stride: usize, rows: i32, out_off: usize, out_stride: usize) -> i32;
    fn vearl_i16_r_table(p: *mut c_void, d: *const i16, n: usize) -> i32;
    fn vearl_i16_r_gain(p: *mut c_void, d: *const i64, n: usize) -> i32;
    fn vearl_i16_r_begin(p: *mut c_void, total: usize, tokens: *const i32, t: i32) -> i32;
    fn vearl_i16_r_embedt(p: *mut c_void, out: usize, table: i32, t: i32, cols: i32, ec: i32) -> i32;
    fn vearl_i16_r_linear(p: *mut c_void, handle: i32, x: usize, kk: i32, rows: i32, out: usize, cols: i32) -> i32;
    fn vearl_i16_r_rms(p: *mut c_void, x: usize, out: usize, rows: i32, cols: i32, g: i32, gain: i32, gainlen: i32) -> i32;
    fn vearl_i16_r_rope(p: *mut c_void, x: usize, out: usize, rows: i32, cols: i32, hd: i32, cs: i32, sn: i32) -> i32;
    fn vearl_i16_r_softmax(p: *mut c_void, x: usize, out: usize, rows: i32, cols: i32, m: i32, s: i32, causal: i32) -> i32;
    fn vearl_i16_r_lut(p: *mut c_void, x: usize, out: usize, n: usize, table: i32) -> i32;
    fn vearl_i16_r_mul(p: *mut c_void, a: usize, b: usize, out: usize, n: usize, m: i32, s: i32) -> i32;
    fn vearl_i16_r_add(p: *mut c_void, a: usize, b: usize, out: usize, n: usize, ma: i32, mb: i32, s: i32) -> i32;
    fn vearl_i16_r_bias(p: *mut c_void, x: usize, out: usize, n: usize, cols: i32, table: i32) -> i32;
    fn vearl_i16_r_transpose(p: *mut c_void, x: usize, out: usize, xr: i32, xc: i32) -> i32;
    fn vearl_i16_r_copy(p: *mut c_void, x: usize, out: usize, n: usize) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn vearl_i16_r_scores(p: *mut c_void, q: usize, k: usize, out: usize, t: i32, heads: i32, kv: i32, hd: i32, m: i32, s: i32) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn vearl_i16_r_context(p: *mut c_void, pr: usize, vt: usize, out: usize, t: i32, heads: i32, kv: i32, hd: i32, tk: i32, m: i32, s: i32) -> i32;
    fn vearl_i16_warm(p: *mut c_void, handle: i32, max_rows: i32) -> i32;
    fn vearl_i16_r_has_min(p: *mut c_void, off: usize, len: usize) -> i32;
    fn vearl_i16_r_min_reset(p: *mut c_void) -> i32;
    fn vearl_i16_r_min_scan(p: *mut c_void, off: usize, len: usize) -> i32;
    fn vearl_i16_r_min_result(p: *mut c_void) -> i32;
    fn vearl_i16_r_roots(p: *mut c_void, n: i32, offs: *const usize, lens: *const usize, out: *mut u8) -> i32;
    fn vearl_i16_r_poke(p: *mut c_void, off: usize, vals: *const i16, n: usize) -> i32;
    fn vearl_i16_r_avail_bytes(p: *mut c_void) -> usize;
    fn vearl_i16_r_end(p: *mut c_void);
    fn vearl_i16_r_retire(p: *mut c_void);
    fn vearl_i16_r_drop_prev(p: *mut c_void);
    fn vearl_i16_r_prefix_dd(p: *mut c_void, n: i32, dst: *const usize, src: *const usize, len: *const usize) -> i32;
    fn vearl_i16_r_fetch_begin(p: *mut c_void, n: i32, src: *const usize, lens: *const usize, dst: *const *mut i16) -> i32;
    fn vearl_i16_r_fetch_mark(p: *mut c_void, k: i32) -> i32;
    fn vearl_i16_r_fetch_end(p: *mut c_void, abort: i32) -> i32;
    fn vearl_i16_r_fetch_range(p: *mut c_void, src_off: usize, len: usize, dst: *mut i16) -> i32;
    fn vearl_i16_r_fetch_segs(p: *mut c_void, n: i32, offs: *const usize, lens: *const usize, dst: *const *mut i16) -> i32;
    fn vearl_i16_r_fetch_all(p: *mut c_void, n: i32, offs: *const usize, lens: *const usize, dst: *const *mut i16) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn vearl_i16_dot(p: *mut c_void, a_off: usize, a_stride: usize, ra: i32, b_off: usize, b_stride: usize, rb: i32, k: i32, m: i32, s: i32, out_off: usize, out_stride: usize) -> i32;
}

static OPS_DONE: AtomicU64 = AtomicU64::new(0);
thread_local! {
    static DEV_PREFIX_RUNS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}
/// TEST ONLY: a pool size in bytes (0: the real free memory of the card) that makes the whole-program run use the streaming mode on small models.
static POOL_LIMIT: AtomicU64 = AtomicU64::new(0);

pub fn set_pool_limit_for_tests(bytes: u64) {
    POOL_LIMIT.store(bytes, Ordering::Relaxed);
}

/// Operations computed on a GPU by this process (a failure falls back to the CPU silently after the first message: the tests look here).
pub fn ops_done() -> u64 {
    OPS_DONE.load(Ordering::Relaxed)
}

/// TEST ONLY: runs of THIS thread that took the rows of the earlier tokens from the run the card kept (and did not compute them again).
pub fn dev_prefix_runs() -> u64 {
    DEV_PREFIX_RUNS.with(|c| c.get())
}

/// One CUDA context object; used by one thread at a time (the mutex of `GpuModel`).
struct Ctx(*mut c_void);
unsafe impl Send for Ctx {}

impl Drop for Ctx {
    fn drop(&mut self) {
        unsafe { vearl_i16_free(self.0) }
    }
}

struct Resident {
    tables: HashMap<usize, i32>,
    gains: HashMap<usize, i32>,
}

pub struct GpuModel {
    ctx: Mutex<Ctx>,
    /// matrix of the model -> handle of its copy on the card
    handles: HashMap<usize, i32>,
    /// tables of the model (Rope, Lut, Bias, word vectors) and the gains of the normalisations (by operation) on the card; `None`: the program has an
    /// operation that `run_all` does not take
    resident: Option<Resident>,
    device: usize,
    complained: AtomicBool,
    /// The run that stays on the card between two steps of a generation (`vearl_i16_r_retire`): which tokens it was for and where its tensors lie in its arena.
    /// Always taken with `ctx` held (in that order).
    saved: Mutex<Option<Saved>>,
}

struct Saved {
    tokens: Vec<u32>,
    shapes: Vec<(usize, usize)>,
    off: Vec<usize>,
}

/// A program whose rows of the earlier tokens do not depend on the later ones (every softmax is causal): the only programs for which the rows of the run of a sequence
/// one token shorter are the rows of this run.
fn is_causal(model: &Model) -> bool {
    let mut any = false;
    for op in &model.program.ops {
        if let Op::Softmax { causal, .. } = op {
            if !*causal {
                return false;
            }
            any = true;
        }
    }
    any
}

impl std::fmt::Debug for GpuModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GpuModel(device {}, {} matrices)", self.device, self.handles.len())
    }
}

impl GpuModel {
    /// Copies the weight matrices of the `Linear` operations to GPU `device` and runs the self-test.
    pub fn load(model: &Model, device: usize) -> Result<GpuModel, String> {
        let raw = unsafe { vearl_i16_new(device as i32) };
        if raw.is_null() {
            return Err(format!("no CUDA device {device}"));
        }
        let ctx = Ctx(raw);
        if unsafe { vearl_i16_exp2(ctx.0, int16::EXP2_Q30.as_ptr()) } != 0 {
            return Err(format!("CUDA device {device} cannot be used"));
        }
        self_test(&ctx)?;
        let mut handles = HashMap::new();
        for op in &model.program.ops {
            let Op::Linear { w, .. } = op else { continue };
            let w = *w as usize;
            if handles.contains_key(&w) {
                continue;
            }
            let d = model.mats.get(w).ok_or("a matrix is missing")?;
            handles.insert(w, upload(&ctx, d)?);
        }
        let resident = Self::upload_resident(&ctx, model, &handles);
        if resident.is_some() {
            // the tile shapes for runs of up to 256 rows are chosen now, not in the middle of a generation (VEARL_I16_WARM=0: not at all)
            if std::env::var("VEARL_I16_WARM").map_or(true, |v| v.trim() != "0") {
                let mut seen = std::collections::HashSet::new();
                for w in handles.keys() {
                    let d = &model.mats[*w];
                    if seen.insert((d.rows.div_ceil(256), d.cols.div_ceil(64))) {
                        unsafe { vearl_i16_warm(ctx.0, handles[w], 256) };
                    }
                }
            }
        }
        Ok(GpuModel { ctx: Mutex::new(ctx), handles, resident, device, complained: AtomicBool::new(false), saved: Mutex::new(None) })
    }


    /// Puts the side tables and gains on the card when every operation of the program is one that `run_all` knows and its parameters are in range.
    fn upload_resident(ctx: &Ctx, model: &Model, handles: &HashMap<usize, i32>) -> Option<Resident> {
        let mut r = Resident { tables: HashMap::new(), gains: HashMap::new() };
        let p = ctx.0;
        let mut table = |r: &mut Resident, i: u32| -> Option<()> {
            let i = i as usize;
            if r.tables.contains_key(&i) {
                return Some(());
            }
            let t = model.tables.get(i)?;
            let h = unsafe { vearl_i16_r_table(p, t.as_ptr(), t.len()) };
            if h < 0 {
                return None;
            }
            r.tables.insert(i, h);
            Some(())
        };
        let mp = |m: u16, s: u8| m <= 32767 && (1..=62).contains(&s);
        for (k, op) in model.program.ops.iter().enumerate() {
            match op {
                Op::EmbedT { table: t, .. } => table(&mut r, *t)?,
                Op::Linear { w, .. } => {
                    handles.get(&(*w as usize))?;
                }
                Op::Rms { gain, group, .. } => {
                    if *group as usize > int16::MAX_LEN || *group == 0 || gain.iter().any(|g| g.unsigned_abs() > int16::MAX_GAIN as u64) {
                        return None;
                    }
                    let h = unsafe { vearl_i16_r_gain(p, gain.as_ptr(), gain.len()) };
                    if h < 0 {
                        return None;
                    }
                    r.gains.insert(k, h);
                }
                Op::Rope { cos, sin, .. } => {
                    for t in [*cos, *sin] {
                        if model.tables.get(t as usize)?.iter().any(|c| c.unsigned_abs() > 16384) {
                            return None;
                        }
                        table(&mut r, t)?;
                    }
                }
                Op::Lut { table: t, .. } => {
                    let tb = model.tables.get(*t as usize)?;
                    if tb.len() != 1 << 16 || tb.iter().any(|v| *v == i16::MIN) {
                        return None;
                    }
                    table(&mut r, *t)?;
                }
                Op::Bias { table: t, .. } => table(&mut r, *t)?,
                Op::Mul { m, s, .. } if mp(*m, *s) => {}
                Op::Add { ma, mb, s, .. } if mp(*ma, *s) && mp(*mb, 1) => {}
                Op::Softmax { m, s, .. } | Op::Scores { m, s, .. } | Op::Context { m, s, .. } if mp(*m, *s) => {}
                Op::Transpose { .. } | Op::LastRow { .. } => {}
                _ => return None,
            }
        }
        Some(r)
    }

    /// Launches operation `k` (its inputs and its output are at `off`); the return code of the card (0: fine).
    fn launch(&self, p: *mut c_void, model: &Model, shapes: &[(usize, usize)], off: &[usize], k: usize) -> i32 {
        self.launch_skip(p, model, shapes, off, k, 0)
    }

    /// `skip_rows`: the first rows of the output of a `Linear` are already in the arena (copied from the run before): only the others are computed.
    fn launch_skip(&self, p: *mut c_void, model: &Model, shapes: &[(usize, usize)], off: &[usize], k: usize, skip_rows: usize) -> i32 {
        let res = self.resident.as_ref().expect("resident program");
        let tb = |i: &u32| *res.tables.get(&(*i as usize)).unwrap();
        let (rows, cols) = shapes[k];
        let n = rows * cols;
        let (o, i) = (off[k], |t: &u32| off[*t as usize]);
        unsafe {
            match &model.program.ops[k] {
                Op::EmbedT { table, cols: ec } => vearl_i16_r_embedt(p, o, tb(table), rows as i32, cols as i32, *ec as i32),
                Op::Linear { x, w } => {
                    let kk = shapes[*x as usize].1;
                    if skip_rows >= rows {
                        0
                    } else {
                        vearl_i16_r_linear(p, self.handles[&(*w as usize)], i(x) + skip_rows * kk, kk as i32, (rows - skip_rows) as i32, o + skip_rows * cols, cols as i32)
                    }
                }
                Op::Rms { x, group, gain } => vearl_i16_r_rms(p, i(x), o, rows as i32, cols as i32, *group as i32, res.gains[&k], gain.len() as i32),
                Op::Rope { x, head, cos, sin } => vearl_i16_r_rope(p, i(x), o, rows as i32, cols as i32, *head as i32, tb(cos), tb(sin)),
                Op::Softmax { x, m, s, causal } => vearl_i16_r_softmax(p, i(x), o, rows as i32, cols as i32, *m as i32, *s as i32, *causal as i32),
                Op::Lut { x, table } => vearl_i16_r_lut(p, i(x), o, n, tb(table)),
                Op::Mul { a, b, m, s } => vearl_i16_r_mul(p, i(a), i(b), o, n, *m as i32, *s as i32),
                Op::Add { a, b, ma, mb, s } => vearl_i16_r_add(p, i(a), i(b), o, n, *ma as i32, *mb as i32, *s as i32),
                Op::Bias { x, table } => vearl_i16_r_bias(p, i(x), o, n, cols as i32, tb(table)),
                Op::Transpose { x } => vearl_i16_r_transpose(p, i(x), o, shapes[*x as usize].0 as i32, shapes[*x as usize].1 as i32),
                Op::LastRow { x } => {
                    let (xr, xc) = shapes[*x as usize];
                    vearl_i16_r_copy(p, i(x) + (xr - 1) * xc, o, xc)
                }
                Op::Scores { q, k: kx, heads, kv_heads, hd, m, s } => vearl_i16_r_scores(p, i(q), i(kx), o, cols as i32, *heads as i32, *kv_heads as i32, *hd as i32, *m as i32, *s as i32),
                Op::Context { p: pr, vt, heads, kv_heads, hd, m, s } => {
                    vearl_i16_r_context(p, i(pr), i(vt), o, rows as i32, *heads as i32, *kv_heads as i32, *hd as i32, shapes[*pr as usize].1 as i32, *m as i32, *s as i32)
                }
                _ => -1,
            }
        }
    }

    /// The whole program on the card (see `Accel::run_all`).
    /// `keep`: a lean run (see `Accel::run_lean`): only the tensors marked here come back to the host, the others stay on the card, which hashes them.
    fn run_program(&self, model: &Model, shapes: &[(usize, usize)], tokens: &[u32], first_row: &[usize], prev: Option<&[Vec<i16>]>, keep: Option<&[bool]>, retain: bool) -> Option<RunAll> {
        self.resident.as_ref()?;
        let ops = &model.program.ops;
        let mut off = Vec::with_capacity(ops.len());
        let mut total = 0usize;
        for (r, c) in shapes {
            off.push(total);
            total += r * c;
        }
        let t_start = std::time::Instant::now();
        let ctx = self.ctx.relock();
        let p = ctx.0;
        // the run before, still on the card: usable only for a lean run of a causal program on the sequence one token longer (then its Linear rows are copied on the
        // card instead of computed again: the rows of the earlier tokens are the same). Any other run gives the memory back first.
        let saved = self.saved.relock().take();
        let mut dev_prefix: Vec<usize> = vec![]; // per operation: the rows of a Linear that come from the run before
        let mut dev_src: Vec<usize> = vec![];
        if let Some(sv) = saved {
            let usable = keep.is_some()
                && is_causal(model)
                && tokens.len() == sv.tokens.len() + 1
                && tokens[..sv.tokens.len()] == sv.tokens[..]
                && sv.shapes.len() == shapes.len()
                && std::env::var("VEARL_DEV_PREFIX").map_or(true, |v| v.trim() != "off");
            if usable {
                dev_prefix = (0..ops.len()).map(|k| if matches!(ops[k], Op::Linear { .. }) && shapes[k].1 == sv.shapes[k].1 && shapes[k].0 == sv.shapes[k].0 + 1 { sv.shapes[k].0 } else { 0 }).collect();
                dev_src = sv.off.clone();
                DEV_PREFIX_RUNS.with(|c| c.set(c.get() + 1));
                // the memory for this run's arena while the run before is still there; otherwise the run before goes
                let need = total * 2 + (512usize << 20);
                if need > unsafe { vearl_i16_r_avail_bytes(p) } {
                    unsafe { vearl_i16_r_drop_prev(p) };
                    dev_prefix.clear();
                }
            } else {
                unsafe { vearl_i16_r_drop_prev(p) };
            }
        }
        // not zeroed (that costs 35 ms a step on a 4B model): every value is written before the vectors leave `run_input_core`, the rows from the card by
        // the copy below, the rows before `first_row` by `copy_prefixes` (the caller passes a `first_row` other than 0 only when it will do it)
        let mut all: Vec<Vec<i16>> = shapes
            .iter()
            .enumerate()
            .map(|(k, (r, c))| {
                if keep.is_some_and(|m| !m[k]) {
                    return Vec::new(); // stays on the card
                }
                let mut v: Vec<i16> = Vec::with_capacity(r * c);
                // SAFETY: i16 has no invalid bit pattern and nothing reads these values before they are written (see above)
                unsafe { v.set_len(r * c) };
                v
            })
            .collect();
        let lens: Vec<usize> = shapes.iter().map(|(r, c)| r * c).collect();
        // what is copied back of tensor k: nothing for a tensor that stays on the card
        let skip = |k: usize| if keep.is_some_and(|m| !m[k]) { lens[k] } else { first_row.get(k).copied().unwrap_or(0).min(shapes[k].0) * shapes[k].1 };
        let toks: Vec<i32> = tokens.iter().map(|t| *t as i32).collect();
        let dbg = std::env::var_os("VEARL_INC_DEBUG").is_some();
        // all the tensors at once when they fit in the memory of the card (with a margin for the weights' tuning buffers and the miner), otherwise the
        // tensors live in a pool: a tensor has its place from its operation to its last reader, and goes to the host as soon as it is computed
        let margin = 512usize << 20;
        let avail = unsafe { vearl_i16_r_avail_bytes(p) };
        let limit = POOL_LIMIT.load(Ordering::Relaxed) as usize;
        let (streaming, pool) = if limit > 0 { (total * 2 > limit, if total * 2 > limit { limit / 2 } else { total }) } else if total * 2 + margin > avail { (true, avail.saturating_sub(margin) / 2) } else { (false, total) };
        let mut roots = None;
        let ok = if keep.is_some() && streaming {
            false // a lean run needs every tensor to stay on the card until it is hashed
        } else if unsafe { vearl_i16_r_begin(p, pool, toks.as_ptr(), toks.len() as i32) } != 0 {
            false
        } else if streaming {
            self.run_streaming(p, model, shapes, &mut off, &mut all, &lens, &skip, pool) && fill_prefixes(&all.iter_mut().map(|v| SendPtr(v.as_mut_ptr())).collect::<Vec<_>>(), prev, first_row, shapes)
        } else {
            match self.run_whole(p, model, shapes, &off, &mut all, &lens, &skip, (prev, first_row), total, t_start, dbg, keep.is_some(), (&dev_prefix, &dev_src)) {
                Some(r) => {
                    roots = r;
                    true
                }
                None => false,
            }
        };
        if !ok || (keep.is_some() && roots.is_none()) {
            unsafe {
                vearl_i16_r_drop_prev(p);
                vearl_i16_r_end(p);
            }
            return None; // a lean run without the roots from the card has nothing to commit to
        }
        // a lean run of a causal program: its arena stays on the card for the next step of a generation, if there is room for the next one next to it
        // (VEARL_DEV_PREFIX=off: never)
        let mut kept = false;
        if keep.is_some() && retain && !streaming && is_causal(model) && std::env::var("VEARL_DEV_PREFIX").map_or(true, |v| v.trim() != "off") {
            unsafe { vearl_i16_r_retire(p) };
            if unsafe { vearl_i16_r_avail_bytes(p) } >= total * 2 + total / 8 + (512usize << 20) {
                *self.saved.relock() = Some(Saved { tokens: tokens.to_vec(), shapes: shapes.to_vec(), off: off.clone() });
                kept = true;
            } else {
                unsafe { vearl_i16_r_drop_prev(p) };
            }
        }
        if !kept {
            unsafe { vearl_i16_r_end(p) };
        }
        if dbg {
            eprintln!("[resident] {:.1} M values{}; {:.3}s", total as f64 / 1e6, if streaming { " (streaming)" } else { "" }, t_start.elapsed().as_secs_f64());
        }
        OPS_DONE.fetch_add(ops.len() as u64, Ordering::Relaxed);
        Some(RunAll { tensors: all, roots })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_whole(&self, p: *mut c_void, model: &Model, shapes: &[(usize, usize)], off: &[usize], all: &mut [Vec<i16>], lens: &[usize], skip: &dyn Fn(usize) -> usize, prefix: (Option<&[Vec<i16>]>, &[usize]), total: usize, t_start: std::time::Instant, dbg: bool, lean: bool, dev: (&[usize], &[usize])) -> Option<Option<Vec<Hash>>> {
        // a thread brings every tensor back as soon as the card has computed it, while the card goes on with the next operations
        let (mut so, mut sl, mut sd) = (Vec::with_capacity(all.len()), Vec::with_capacity(all.len()), Vec::with_capacity(all.len()));
        for k in 0..all.len() {
            let s = skip(k);
            so.push(off[k] + s.min(lens[k]));
            sl.push(lens[k] - s.min(lens[k]));
            sd.push(all[k].as_mut_ptr().wrapping_add(s.min(lens[k])));
        }
        if unsafe { vearl_i16_r_fetch_begin(p, all.len() as i32, so.as_ptr(), sl.as_ptr(), sd.as_ptr()) } != 0 {
            return None;
        }
        // the rows of the Linear outputs that the run before holds: copied on the card, before the kernels
        if !dev.0.is_empty() {
            let (mut dd, mut ds, mut dl) = (vec![], vec![], vec![]);
            for (k, rows) in dev.0.iter().enumerate() {
                if *rows > 0 {
                    dd.push(off[k]);
                    ds.push(dev.1[k]);
                    dl.push(rows * shapes[k].1);
                }
            }
            if unsafe { vearl_i16_r_prefix_dd(p, dd.len() as i32, dd.as_ptr(), ds.as_ptr(), dl.as_ptr()) } != 0 {
                unsafe { vearl_i16_r_fetch_end(p, 1) };
                return None;
            }
        }
        for k in 0..model.program.ops.len() {
            if self.launch_skip(p, model, shapes, off, k, dev.0.get(k).copied().unwrap_or(0)) != 0 || unsafe { vearl_i16_r_fetch_mark(p, k as i32) } != 0 {
                unsafe { vearl_i16_r_fetch_end(p, 1) };
                return None;
            }
        }
        let t_launched = t_start.elapsed().as_secs_f64();
        // the rows of the earlier tokens come from the run before: copied on the host while the card is still computing
        let ptrs: Vec<SendPtr> = all.iter_mut().map(|v| SendPtr(v.as_mut_ptr())).collect();
        let filled = lean || fill_prefixes(&ptrs, prefix.0, prefix.1, shapes);
        let t_filled = t_start.elapsed().as_secs_f64();
        // a forbidden value anywhere: the CPU run decides what happens (an error, or nothing if the value is never read)
        let min = unsafe { vearl_i16_r_has_min(p, 0, total) };
        let t_first = t_start.elapsed().as_secs_f64(); // the check waits for the whole computation
        // the Merkle root of every tensor, hashed on the card while the copy back goes on (VEARL_GPU_HASH=off: the CPU hashes)
        let roots = if min == 0 && std::env::var("VEARL_GPU_HASH").map_or(true, |v| v.trim() != "off") { card_roots(p, off, lens) } else { None };
        let t_leaves = t_start.elapsed().as_secs_f64();
        let rc = unsafe { vearl_i16_r_fetch_end(p, 0) };
        let t_copied = t_start.elapsed().as_secs_f64();
        if dbg {
            eprintln!("[resident] launches {t_launched:.3}s, prefix rows copied at {t_filled:.3}s, computed at {t_first:.3}s, copied back at {t_copied:.3}s, roots at {t_leaves:.3}s");
        }
        if min == 0 && rc == 0 && filled { Some(roots) } else { None }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_streaming(&self, p: *mut c_void, model: &Model, shapes: &[(usize, usize)], off: &mut [usize], all: &mut [Vec<i16>], lens: &[usize], skip: &dyn Fn(usize) -> usize, pool: usize) -> bool {
        let ops = &model.program.ops;
        // the last operation that reads each tensor (itself if nobody does)
        let mut last: Vec<usize> = (0..ops.len()).collect();
        for (k, op) in ops.iter().enumerate() {
            for t in op_inputs(op) {
                last[t] = last[t].max(k);
            }
        }
        let mut dying: Vec<Vec<usize>> = vec![vec![]; ops.len()];
        for (t, l) in last.iter().enumerate() {
            dying[*l].push(t);
        }
        let mut pool_free = FreeList::new(pool);
        if unsafe { vearl_i16_r_min_reset(p) } != 0 {
            return false;
        }
        for k in 0..ops.len() {
            let Some(o) = pool_free.alloc(lens[k]) else { return false };
            off[k] = o;
            if self.launch(p, model, shapes, off, k) != 0 {
                return false;
            }
            // a forbidden value: the CPU run decides (the result is read once, after the last operation)
            if unsafe { vearl_i16_r_min_scan(p, o, lens[k]) } != 0 {
                return false;
            }
            let s = skip(k);
            if lens[k] > s && unsafe { vearl_i16_r_fetch_range(p, o + s, lens[k] - s, all[k].as_mut_ptr().add(s)) } != 0 {
                return false;
            }
            // the card has finished with the tensors that nobody reads after this operation (the fetch above waited for the stream)
            for t in &dying[k] {
                pool_free.free(off[*t], lens[*t]);
            }
        }
        unsafe { vearl_i16_r_min_result(p) == 0 }
    }

    pub fn device(&self) -> usize {
        self.device
    }

    /// `None`: not an operation of the GPU, or the card failed (the CPU computes it).
    fn run(&self, model: &Model, shapes: &[(usize, usize)], k: usize, tensors: &[Vec<i16>], first_row: usize) -> Option<Res<Vec<i16>>> {
        let (rows, cols) = shapes[k];
        if first_row >= rows || cols == 0 {
            return None;
        }
        let ctx = self.ctx.relock();
        let p = ctx.0;
        let total = rows * cols;
        // None from the inner closure: the card failed
        let ok = |rc: i32| if rc == 0 { Some(()) } else { None };
        let done: Option<()> = match &model.program.ops[k] {
            Op::Linear { x, w } => {
                let handle = *self.handles.get(&(*w as usize))?;
                let (xt, kk) = (&tensors[*x as usize], shapes[*x as usize].1);
                let part = &xt[first_row * kk..rows * kk];
                if int16::has_min(part) {
                    return None; // the CPU code reports it
                }
                (|| unsafe {
                    ok(vearl_i16_load(p, 0, part.as_ptr(), part.len()))?;
                    ok(vearl_i16_out_begin(p, total))?;
                    ok(vearl_i16_linear(p, handle, 0, kk, (rows - first_row) as i32, first_row * cols, cols))
                })()
            }
            Op::MatMulT { a, b, m, s } => {
                let (at, bt, kk) = (&tensors[*a as usize], &tensors[*b as usize], shapes[*a as usize].1);
                if int16::has_min(at) || int16::has_min(bt) {
                    return None;
                }
                (|| unsafe {
                    ok(vearl_i16_load(p, 0, at.as_ptr(), at.len()))?;
                    ok(vearl_i16_load(p, 1, bt.as_ptr(), bt.len()))?;
                    ok(vearl_i16_out_begin(p, total))?;
                    ok(vearl_i16_dot(p, first_row * kk, kk, (rows - first_row) as i32, 0, kk, cols as i32, kk as i32, *m as i32, *s as i32, first_row * cols, cols))
                })()
            }
            Op::Scores { q, k: kx, heads, kv_heads, hd, m, s } => {
                let (qt, kt) = (&tensors[*q as usize], &tensors[*kx as usize]);
                let (tt, d) = (cols, *hd as usize);
                let (qd, kd, grp) = (shapes[*q as usize].1, shapes[*kx as usize].1, (*heads / *kv_heads) as usize);
                if int16::has_min(qt) || int16::has_min(kt) || first_row != 0 {
                    return None;
                }
                (|| unsafe {
                    ok(vearl_i16_load(p, 0, qt.as_ptr(), qt.len()))?;
                    ok(vearl_i16_load(p, 1, kt.as_ptr(), kt.len()))?;
                    ok(vearl_i16_out_begin(p, total))?;
                    for h in 0..*heads as usize {
                        let g = h / grp;
                        ok(vearl_i16_dot(p, h * d, qd, tt as i32, g * d, kd, tt as i32, d as i32, *m as i32, *s as i32, h * tt * cols, cols))?;
                    }
                    Some(())
                })()
            }
            Op::Context { p: pi, vt, heads, kv_heads, hd, m, s } => {
                let (pt, vtt) = (&tensors[*pi as usize], &tensors[*vt as usize]);
                let (tk, d, grp) = (shapes[*pi as usize].1, *hd as usize, (*heads / *kv_heads) as usize);
                if int16::has_min(pt) || int16::has_min(vtt) {
                    return None;
                }
                (|| unsafe {
                    ok(vearl_i16_load(p, 0, pt.as_ptr(), pt.len()))?;
                    ok(vearl_i16_load(p, 1, vtt.as_ptr(), vtt.len()))?;
                    ok(vearl_i16_out_begin(p, total))?;
                    for h in 0..*heads as usize {
                        let g = h / grp;
                        ok(vearl_i16_dot(p, (h * rows + first_row) * tk, tk, (rows - first_row) as i32, g * d * tk, tk, d as i32, tk as i32, *m as i32, *s as i32, first_row * cols + h * d, cols))?;
                    }
                    Some(())
                })()
            }
            Op::Softmax { x, m, s, causal } => {
                let xt = &tensors[*x as usize];
                if int16::has_min(xt) || first_row != 0 {
                    return None;
                }
                (|| unsafe {
                    ok(vearl_i16_load(p, 0, xt.as_ptr(), total))?;
                    ok(vearl_i16_out_begin(p, total))?;
                    ok(vearl_i16_softmax(p, rows as i32, cols as i32, *m as i32, *s as i32, *causal as i32))
                })()
            }
            _ => return None,
        };
        let mut out = vec![0i16; total];
        let done = done.and_then(|()| ok(unsafe { vearl_i16_out_end(p, out.as_mut_ptr(), total) }));
        if done.is_none() {
            if !self.complained.swap(true, Ordering::Relaxed) {
                eprintln!("[infer] the GPU failed on an operation (not enough memory?): the CPU computes it, slower");
            }
            return None;
        }
        out[..first_row * cols].fill(0); // the caller copies the rows it already has
        OPS_DONE.fetch_add(1, Ordering::Relaxed);
        Some(Ok(out))
    }
}

impl Accel for GpuModel {
    fn run_all(&self, model: &Model, shapes: &[(usize, usize)], tokens: &[u32], first_row: &[usize], prev: Option<&[Vec<i16>]>) -> Option<RunAll> {
        self.run_program(model, shapes, tokens, first_row, prev, None, false)
    }

    fn release(&self) {
        let ctx = self.ctx.relock();
        if self.saved.relock().take().is_some() {
            unsafe {
                vearl_i16_r_drop_prev(ctx.0);
                vearl_i16_r_end(ctx.0); // the spare arena too (a big one goes back to the card)
            }
        }
    }

    fn run_lean(&self, model: &Model, shapes: &[(usize, usize)], tokens: &[u32], keep: &[bool], retain: bool) -> Option<RunAll> {
        if keep.len() != shapes.len() {
            return None;
        }
        self.run_program(model, shapes, tokens, &[], None, Some(keep), retain)
    }

    fn compute(&self, model: &Model, shapes: &[(usize, usize)], k: usize, tensors: &[Vec<i16>], first_row: usize) -> Option<Res<Vec<i16>>> {
        self.run(model, shapes, k, tensors, first_row)
    }
}

fn upload(ctx: &Ctx, d: &WMat) -> Result<i32, String> {
    if d.w.len() != d.rows * d.cols || d.m.len() != d.rows || d.s.len() != d.rows {
        return Err("a matrix does not match its size".into());
    }
    let h = unsafe { vearl_i16_mat(ctx.0, d.w.as_ptr(), d.rows as i32, d.cols as i32, d.m.as_ptr(), d.s.as_ptr()) };
    if h < 0 {
        return Err(format!("not enough GPU memory for the model (a matrix of {} x {})", d.rows, d.cols));
    }
    Ok(h)
}

/// Small products with the largest magnitudes and random values, compared with the reference arithmetic of the chain.
fn self_test(ctx: &Ctx) -> Result<(), String> {
    let fail = || Err("the GPU does not compute the reference values: it is not used".to_string());
    let mut seed = 0x9e3779b97f4a7c15u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    // weights: 70 x 40, the first rows all +127 / -127
    let (rows, cols, t) = (70usize, 40usize, 19usize);
    let w: Vec<i8> = (0..rows * cols).map(|i| match i / cols { 0 => 127, 1 => -127, _ => (rnd() % 255) as i32 as i8 }).collect();
    let w: Vec<i8> = w.into_iter().map(|v| if v == i8::MIN { 127 } else { v }).collect();
    let m: Vec<u16> = (0..rows).map(|i| if i < 2 { 32767 } else { (rnd() % 32768) as u16 }).collect();
    let s: Vec<u8> = (0..rows).map(|i| if i < 2 { 20 } else { 12 + (rnd() % 16) as u8 }).collect();
    let x: Vec<i16> = (0..t * cols).map(|i| match i / cols { 0 => 32767, 1 => -32767, _ => ((rnd() % 65535) as i32 - 32767) as i16 }).collect();
    let h = upload(ctx, &WMat { rows, cols, w: w.clone(), m: m.clone(), s: s.clone() })?;
    let mut out = vec![0i16; t * rows];
    let ran = unsafe {
        vearl_i16_load(ctx.0, 0, x.as_ptr(), x.len()) == 0
            && vearl_i16_out_begin(ctx.0, out.len()) == 0
            && vearl_i16_linear(ctx.0, h, 0, cols, t as i32, 0, rows) == 0
            && vearl_i16_out_end(ctx.0, out.as_mut_ptr(), out.len()) == 0
    };
    if !ran {
        return Err("the self-test of the GPU did not run".into());
    }
    for i in 0..t {
        for j in 0..rows {
            if int16::linear_cell(&w[j * cols..(j + 1) * cols], &x[i * cols..(i + 1) * cols], m[j], s[j]).map_err(|e| e.to_string())? != out[i * rows + j] {
                return fail();
            }
        }
    }
    // activation by activation, with the longest sums: all +-32767 over 65,536 terms, then random rows
    for k in [1usize, 17, 1024, 65536] {
        let (ra, rb) = (18usize, 33usize);
        let mut a: Vec<i16> = (0..ra * k).map(|_| ((rnd() % 65535) as i32 - 32767) as i16).collect();
        let mut b: Vec<i16> = (0..rb * k).map(|_| ((rnd() % 65535) as i32 - 32767) as i16).collect();
        a[..k].fill(32767);
        a[k..2 * k].fill(-32767);
        a[2 * k..3 * k].fill(-32513); // the low byte is 255: the largest unsigned partial sum
        b[..k].fill(32767);
        b[k..2 * k].fill(-32513);
        for (mul, shift) in [(1u16, 1u8), (32767, 40)] {
            let mut out = vec![0i16; ra * rb];
            let ran = unsafe {
                vearl_i16_load(ctx.0, 0, a.as_ptr(), a.len()) == 0
                    && vearl_i16_load(ctx.0, 1, b.as_ptr(), b.len()) == 0
                    && vearl_i16_out_begin(ctx.0, out.len()) == 0
                    && vearl_i16_dot(ctx.0, 0, k, ra as i32, 0, k, rb as i32, k as i32, mul as i32, shift as i32, 0, rb) == 0
                    && vearl_i16_out_end(ctx.0, out.as_mut_ptr(), out.len()) == 0
            };
            if !ran {
                return Err("the self-test of the GPU did not run".into());
            }
            for i in 0..ra {
                for j in 0..rb {
                    if int16::matmul_cell(&a[i * k..(i + 1) * k], &b[j * k..(j + 1) * k], mul, shift).map_err(|e| e.to_string())? != out[i * rb + j] {
                        return fail();
                    }
                }
            }
        }
    }
    // softmax: rows with near ties, with the whole range and all equal, causal or not
    for (cols, mul, shift) in [(1usize, 40u16, 8u8), (33, 40, 8), (700, 1, 1), (700, 32767, 20), (64, 0, 62)] {
        let rows = 90usize;
        let mut x: Vec<i16> = (0..rows * cols).map(|_| ((rnd() % 65535) as i32 - 32767) as i16).collect();
        x[..cols].fill(32767);
        x[cols..2 * cols].iter_mut().enumerate().for_each(|(j, v)| *v = if j % 2 == 0 { 32767 } else { -32767 });
        x[2 * cols..3 * cols].iter_mut().for_each(|v| *v %= 50);
        for causal in [false, true] {
            let mut out = vec![0i16; rows * cols];
            let ran = unsafe {
                vearl_i16_load(ctx.0, 0, x.as_ptr(), x.len()) == 0
                    && vearl_i16_out_begin(ctx.0, out.len()) == 0
                    && vearl_i16_softmax(ctx.0, rows as i32, cols as i32, mul as i32, shift as i32, causal as i32) == 0
                    && vearl_i16_out_end(ctx.0, out.as_mut_ptr(), out.len()) == 0
            };
            if !ran {
                return Err("the self-test of the GPU did not run".into());
            }
            for r in 0..rows {
                let seen = if causal { r % cols + 1 } else { cols };
                let mut want = int16::softmax_row(&x[r * cols..r * cols + seen], mul, shift).map_err(|e| e.to_string())?;
                want.resize(cols, 0);
                if want != out[r * cols..(r + 1) * cols] {
                    return fail();
                }
            }
        }
    }
    Ok(())
}

/// The Merkle root of each tensor (`tensor_root`: BLAKE3 leaves of 1,024 values, a perfect tree padded with zero hashes) at `off[k]`, `lens[k]` in the
/// arena, computed on the card; `None` when the card cannot. 32 bytes per tensor are all that comes back.
fn card_roots(p: *mut c_void, off: &[usize], lens: &[usize]) -> Option<Vec<Hash>> {
    let mut raw = vec![0u8; off.len() * 32];
    if unsafe { vearl_i16_r_roots(p, off.len() as i32, off.as_ptr(), lens.as_ptr(), raw.as_mut_ptr()) } != 0 {
        return None;
    }
    Some(raw.chunks_exact(32).map(|h| <Hash>::try_from(h).expect("32 bytes")).collect())
}

/// TEST ONLY: the Merkle roots of some tensors as the card computes them (tensors are put one after the other in the arena, the first at an odd place).
pub fn roots_on_card_for_tests(tensors: &[Vec<i16>], device: usize) -> Option<Vec<Hash>> {
    let raw = unsafe { vearl_i16_new(device as i32) };
    if raw.is_null() {
        return None;
    }
    let ctx = Ctx(raw);
    let mut off = Vec::new();
    let mut at = 1usize; // the first tensor starts at an odd place: 2-byte aligned only
    for t in tensors {
        off.push(at);
        at += t.len() + 1;
    }
    if unsafe { vearl_i16_r_begin(ctx.0, at + 1, [0i32].as_ptr(), 1) } != 0 {
        return None;
    }
    for (t, o) in tensors.iter().zip(&off) {
        if !t.is_empty() && unsafe { vearl_i16_r_poke(ctx.0, *o, t.as_ptr(), t.len()) } != 0 {
            return None;
        }
    }
    let lens: Vec<usize> = tensors.iter().map(|t| t.len()).collect();
    card_roots(ctx.0, &off, &lens)
}

/// A destination pointer that threads may share: each one writes a part that no other thread touches.
#[derive(Clone, Copy)]
struct SendPtr(*mut i16);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

/// Copies the first `first_row[k]` rows of tensor `k` of the run before to the new tensors (`dst[k]` points at `shapes[k].0 * shapes[k].1` values, of which
/// only these first values are written here), on all the cores. false when the run before does not hold them (the caller falls back to the CPU run).
fn fill_prefixes(dst: &[SendPtr], prev: Option<&[Vec<i16>]>, first_row: &[usize], shapes: &[(usize, usize)]) -> bool {
    let work: Vec<(usize, usize)> = (0..dst.len()).filter(|k| first_row[*k] > 0).map(|k| (k, first_row[k] * shapes[k].1)).collect();
    if work.is_empty() {
        return true;
    }
    let Some(prev) = prev else { return false };
    if work.iter().any(|(k, n)| prev.get(*k).map_or(true, |p| p.len() < *n) || *n > shapes[*k].0 * shapes[*k].1) {
        return false;
    }
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get()).min(16);
    if cpus == 1 || work.iter().map(|w| w.1).sum::<usize>() < 1 << 20 {
        for (k, n) in &work {
            // SAFETY: dst[k] holds shapes[k] values, n of them are in range (checked above), and nothing else writes these first n values
            unsafe { std::ptr::copy_nonoverlapping(prev[*k].as_ptr(), dst[*k].0, *n) };
        }
        return true;
    }
    // big tensors are cut in pieces of 1 M values so that the cores share them evenly
    const PIECE: usize = 1 << 20;
    let pieces: Vec<(usize, usize, usize)> = work.iter().flat_map(|(k, n)| (0..n.div_ceil(PIECE)).map(move |i| (*k, i * PIECE, (*n - i * PIECE).min(PIECE)))).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|sc| {
        for _ in 0..cpus {
            sc.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some((k, at, n)) = pieces.get(i) else { break };
                // SAFETY: as above; the pieces of a tensor do not overlap
                unsafe { std::ptr::copy_nonoverlapping(prev[*k].as_ptr().add(*at), dst[*k].0.add(*at), *n) };
            });
        }
    });
    true
}

/// The tensors an operation reads.
fn op_inputs(op: &Op) -> Vec<usize> {
    match op {
        Op::EmbedT { .. } | Op::Embed { .. } | Op::Input { .. } => vec![],
        Op::Linear { x, .. } | Op::Rms { x, .. } | Op::Rope { x, .. } | Op::Softmax { x, .. } | Op::Lut { x, .. } | Op::Bias { x, .. } | Op::Transpose { x } | Op::LastRow { x } => vec![*x as usize],
        Op::Mul { a, b, .. } | Op::Add { a, b, .. } | Op::MatMulT { a, b, .. } => vec![*a as usize, *b as usize],
        Op::Scores { q, k, .. } => vec![*q as usize, *k as usize],
        Op::Context { p, vt, .. } => vec![*p as usize, *vt as usize],
    }
}

/// Places in the pool of the card (first fit, neighbours merged when a place is given back).
struct FreeList {
    free: Vec<(usize, usize)>, // (start, length), sorted by start
}

impl FreeList {
    fn new(size: usize) -> FreeList {
        FreeList { free: vec![(0, size)] }
    }

    fn alloc(&mut self, n: usize) -> Option<usize> {
        let n = n.max(1);
        let i = self.free.iter().position(|(_, l)| *l >= n)?;
        let (start, len) = self.free[i];
        if len == n {
            self.free.remove(i);
        } else {
            self.free[i] = (start + n, len - n);
        }
        Some(start)
    }

    fn free(&mut self, start: usize, n: usize) {
        let n = n.max(1);
        let i = self.free.partition_point(|(s, _)| *s < start);
        self.free.insert(i, (start, n));
        if i + 1 < self.free.len() && self.free[i].0 + self.free[i].1 == self.free[i + 1].0 {
            self.free[i].1 += self.free[i + 1].1;
            self.free.remove(i + 1);
        }
        if i > 0 && self.free[i - 1].0 + self.free[i - 1].1 == self.free[i].0 {
            self.free[i - 1].1 += self.free[i].1;
            self.free.remove(i);
        }
    }
}

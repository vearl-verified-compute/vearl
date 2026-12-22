//! Builds a large-model program (`infer::Program`) and its weights from the integer description exported by `tools/export_qwen3_model.py`
//! (docs/23 section 4, docs/24). The export is a directory of raw little-endian arrays and a `meta.json`; nothing here uses floating point.
//!
//! Layout of the export:
//!   meta.json            { d, nh, nkv, hd, nl, vocab, max_seq, out_scale, layers: [ {score,softmax,ctx,mul: [m,s]; add1,add2: [ma,mb,s];
//!                          norm_a, norm_m, norm_q, norm_k: [gains]} ] }
//!   embed.i16 (vocab*d), cos.i16 and sin.i16 (max_seq*hd/2)
//!   l{L}.silu.i16 (65,536), l{L}.{q,k,v,o,gate,up,down}.{w (i8, rows*cols), m (u16 LE), s (u8)}

use crate::crypto::*;
use crate::infer::*;
use std::path::Path;

fn read(dir: &Path, name: &str) -> Res<Vec<u8>> {
    std::fs::read(dir.join(name)).map_err(|e| format!("{name}: {e}"))
}

fn i16s(b: &[u8]) -> Vec<i16> {
    b.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect()
}

fn u16s(b: &[u8]) -> Vec<u16> {
    b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

fn ints(v: &serde_json::Value, n: usize) -> Res<Vec<i64>> {
    let a = v.as_array().ok_or_else(|| "meta.json: a list was expected".to_string())?;
    if a.len() != n {
        return Err(format!("meta.json: {n} values were expected"));
    }
    a.iter().map(|x| x.as_i64().ok_or_else(|| "meta.json: an integer was expected".to_string())).collect()
}

fn gains(v: &serde_json::Value) -> Res<Vec<i64>> {
    v.as_array().ok_or_else(|| "meta.json: gains".to_string())?.iter().map(|x| x.as_i64().ok_or_else(|| "meta.json: a gain".to_string())).collect()
}

fn mat(dir: &Path, name: &str) -> Res<WMat> {
    let m = u16s(&read(dir, &format!("{name}.m"))?);
    let s = read(dir, &format!("{name}.s"))?;
    let w: Vec<i8> = read(dir, &format!("{name}.w"))?.into_iter().map(|b| b as i8).collect();
    let rows = m.len();
    if rows == 0 || s.len() != rows || w.len() % rows != 0 {
        return Err(format!("{name}: the sizes do not fit"));
    }
    Ok(WMat { rows, cols: w.len() / rows, w, m, s })
}

/// The program and weights of a Qwen3-style decoder (grouped key/value heads, per-head norms, SwiGLU) from an export directory.
pub fn from_export(dir: &Path) -> Res<Model> {
    let meta: serde_json::Value = serde_json::from_slice(&read(dir, "meta.json")?).map_err(|e| format!("meta.json: {e}"))?;
    let geti = |k: &str| meta[k].as_u64().ok_or_else(|| format!("meta.json: {k}"));
    let (d, nh, nkv, hd, nl, max_seq) = (geti("d")? as usize, geti("nh")? as usize, geti("nkv")? as usize, geti("hd")? as usize, geti("nl")? as usize, geti("max_seq")? as usize);
    let layers = meta["layers"].as_array().ok_or_else(|| "meta.json: layers".to_string())?;
    if layers.len() != nl {
        return Err("meta.json: the number of layers".into());
    }
    let embed = i16s(&read(dir, "embed.i16")?);
    if embed.len() % d != 0 {
        return Err("embed.i16: whole rows of d values".into());
    }
    let (cos, sin) = (i16s(&read(dir, "cos.i16")?), i16s(&read(dir, "sin.i16")?));
    if cos.len() != max_seq * hd / 2 || sin.len() != cos.len() {
        return Err("cos.i16 / sin.i16: max_seq * hd / 2 values".into());
    }
    let mut mats: Vec<WMat> = vec![];
    let mut tables: Vec<Vec<i16>> = vec![cos, sin, embed];
    let mut ops: Vec<Op> = vec![Op::EmbedT { table: 2, cols: d as u32 }];
    let (nh32, nkv32, hd32) = (nh as u32, nkv as u32, hd as u32);
    let qk_group = meta["qk_group"].as_u64().unwrap_or(hd as u64) as u32; // features per group of the query/key norms (a head for Qwen3, the whole row for ESMC)
    let causal = meta["causal"].as_bool().unwrap_or(true);
    let biased = meta["bias"].as_bool().unwrap_or(false);
    let mut x = 0u32; // the residual stream
    let push = |ops: &mut Vec<Op>, op: Op| -> u32 {
        ops.push(op);
        ops.len() as u32 - 1
    };
    for (l, c) in layers.iter().enumerate() {
        let mut ids = [0u32; 7];
        for (i, name) in ["q", "k", "v", "o", "gate", "up", "down"].iter().enumerate() {
            mats.push(mat(dir, &format!("l{l}.{name}"))?);
            ids[i] = mats.len() as u32 - 1;
        }
        let [wq, wk, wv, wo, wg, wu, wd] = ids;
        let pair = |k: &str| -> Res<(u16, u8)> {
            let v = ints(&c[k], 2)?;
            Ok((u16::try_from(v[0]).map_err(|_| "multiplier")?, u8::try_from(v[1]).map_err(|_| "shift")?))
        };
        let triple = |k: &str| -> Res<(u16, u16, u8)> {
            let v = ints(&c[k], 3)?;
            Ok((u16::try_from(v[0]).map_err(|_| "multiplier")?, u16::try_from(v[1]).map_err(|_| "multiplier")?, u8::try_from(v[2]).map_err(|_| "shift")?))
        };
        let (score, softmax, ctx, mul) = (pair("score")?, pair("softmax")?, pair("ctx")?, pair("mul")?);
        let (add1, add2) = (triple("add1")?, triple("add2")?);
        tables.push(i16s(&read(dir, &format!("l{l}.silu.i16"))?));
        let silu_table = tables.len() as u32 - 1;

        let a_in = push(&mut ops, Op::Rms { x, group: d as u32, gain: gains(&c["norm_a"])? });
        let lin = |ops: &mut Vec<Op>, tables: &mut Vec<Vec<i16>>, x: u32, w: u32, bias: &str| -> Res<u32> {
            let y = push(ops, Op::Linear { x, w });
            if !biased {
                return Ok(y);
            }
            tables.push(i16s(&read(dir, &format!("l{l}.bias_{bias}.i16"))?));
            Ok(push(ops, Op::Bias { x: y, table: tables.len() as u32 - 1 }))
        };
        let q = lin(&mut ops, &mut tables, a_in, wq, "q")?;
        let k = lin(&mut ops, &mut tables, a_in, wk, "k")?;
        let v = lin(&mut ops, &mut tables, a_in, wv, "v")?;
        let qn = push(&mut ops, Op::Rms { x: q, group: qk_group, gain: gains(&c["norm_q"])? });
        let kn = push(&mut ops, Op::Rms { x: k, group: qk_group, gain: gains(&c["norm_k"])? });
        let qr = push(&mut ops, Op::Rope { x: qn, head: hd32, cos: 0, sin: 1 });
        let kr = push(&mut ops, Op::Rope { x: kn, head: hd32, cos: 0, sin: 1 });
        let sc = push(&mut ops, Op::Scores { q: qr, k: kr, heads: nh32, kv_heads: nkv32, hd: hd32, m: score.0, s: score.1 });
        let p = push(&mut ops, Op::Softmax { x: sc, m: softmax.0, s: softmax.1, causal });
        let vt = push(&mut ops, Op::Transpose { x: v });
        let cx = push(&mut ops, Op::Context { p, vt, heads: nh32, kv_heads: nkv32, hd: hd32, m: ctx.0, s: ctx.1 });
        let o = push(&mut ops, Op::Linear { x: cx, w: wo });
        let r1 = push(&mut ops, Op::Add { a: x, b: o, ma: add1.0, mb: add1.1, s: add1.2 });
        let m_in = push(&mut ops, Op::Rms { x: r1, group: d as u32, gain: gains(&c["norm_m"])? });
        let g = lin(&mut ops, &mut tables, m_in, wg, "gate")?;
        let u = lin(&mut ops, &mut tables, m_in, wu, "up")?;
        let si = push(&mut ops, Op::Lut { x: g, table: silu_table });
        let sw = push(&mut ops, Op::Mul { a: si, b: u, m: mul.0, s: mul.1 });
        let dn = push(&mut ops, Op::Linear { x: sw, w: wd });
        x = push(&mut ops, Op::Add { a: r1, b: dn, ma: add2.0, mb: add2.1, s: add2.2 });
    }
    // optional language-model head on the last token: final norm (gain folded into the head), logits over the vocabulary
    if let Some(h) = meta.get("head").filter(|h| !h.is_null()) {
        mats.push(mat(dir, "head")?);
        let wh = mats.len() as u32 - 1;
        let last = push(&mut ops, Op::LastRow { x });
        let nf = push(&mut ops, Op::Rms { x: last, group: d as u32, gain: gains(&h["norm_f"])? });
        push(&mut ops, Op::Linear { x: nf, w: wh });
    }
    let program = Program {
        ops,
        mats: mats.iter().map(|m| MatSpec { rows: m.rows as u32, cols: m.cols as u32 }).collect(),
        tables: tables.iter().map(|t| TableSpec { len: t.len() as u32, root: tensor_root(t) }).collect(),
    };
    let model = Model::new(program, mats, tables);
    model.check()?;
    Ok(model)
}

pub fn hex8(h: &Hash) -> String {
    h[..8].iter().map(|b| format!("{b:02x}")).collect()
}

/// The same model as a program of version 2 (docs/28): same weights, same outputs, another model id. `positions` > 0 makes the Rope tables again for that many
/// positions, with the base `theta`; refused if the positions the model already has would change by a single unit.
pub fn fuse(m: &Model, positions: usize, theta: f64) -> Result<Model, String> {
    let (mut program, mut tables) = (m.program.fused()?, m.tables.clone());
    if positions > 0 {
        let mut made = std::collections::BTreeMap::new();
        for op in &program.ops {
            if let Op::Rope { head, cos, sin, .. } = op {
                made.insert(*cos as usize, (*head as usize / 2, true));
                made.insert(*sin as usize, (*head as usize / 2, false));
            }
        }
        for (t, (half, cos)) in made {
            let long: Vec<i16> = (0..positions * half)
                .map(|x| {
                    let a = (x / half) as f64 * theta.powf(-((x % half) as f64) / half as f64);
                    (16384.0 * if cos { a.cos() } else { a.sin() }).round_ties_even() as i16
                })
                .collect();
            let old = &tables[t];
            let n = old.len().min(long.len());
            let diff = old[..n].iter().zip(&long[..n]).filter(|(a, b)| a != b).count();
            if diff > 0 {
                return Err(format!("table {t}: {diff} of the {n} values the model has would change (another base than {theta}?)"));
            }
            if long.len() > old.len() {
                program.tables[t] = TableSpec { len: long.len() as u32, root: tensor_root(&long) };
                tables[t] = long;
            }
        }
    }
    let out = Model::new(program, m.mats.clone(), tables);
    out.check()?;
    Ok(out)
}

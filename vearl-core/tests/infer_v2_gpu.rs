//! The engine of version 2 on the card gives, bit for bit, the roots, the outputs and the generations of the reference engine: any size of block, several sequences
//! together, a causal model or not. (Run with `--features gpu` on a machine that has an NVIDIA card.)
#![cfg(feature = "gpu")]
use std::sync::Arc;
use vearl_core::crypto::*;
use vearl_core::infer::*;
use vearl_core::stream::{self, Session};

#[path = "support/infer_lm.rs"]
mod lm;
use lm::*;

/// The small model in version 2, with Rope tables for `len` positions; `causal` = false: without its tail, a model that reads both ways.
fn v2(len: usize, causal: bool) -> Model {
    let a = model();
    let mut tables = a.tables.clone();
    for (i, t) in tables.iter_mut().take(2).enumerate() {
        *t = (0..len * 8).map(|x| { let g = (x / 8) as f64 * 0.31 / (1.0 + (x % 8) as f64); (16384.0 * if i == 0 { g.cos() } else { g.sin() }).round() as i16 }).collect();
    }
    let mut p = a.program.fused().unwrap();
    if !causal {
        for op in &mut p.ops {
            if let Op::Attention { causal, .. } = op {
                *causal = false;
            }
        }
        p.ops.truncate(12);
    }
    p.tables = tables.iter().map(|t| TableSpec { len: t.len() as u32, root: tensor_root(t) }).collect();
    Model::new(p, a.mats, tables)
}

fn on_card(m: &Model) -> Model {
    let mut g = m.clone();
    g.accelerate().expect("a GPU");
    g
}

fn reference(m: &Model, t: &[u32], tail: usize) -> (Vec<Hash>, Vec<Vec<i16>>) {
    let mut s = Session::new(m, t.len() - tail, t.len(), vec![true; m.program.ops.len()]).unwrap();
    s.feed_blocks(t).unwrap();
    let o = s.out().unwrap();
    (o.roots, o.kept)
}

#[test]
fn every_tensor_and_every_root_is_the_one_of_the_reference() {
    let m = v2(1500, true);
    let g = on_card(&m);
    let all = vec![true; m.program.ops.len()];
    for (n, tail) in [(1usize, 1usize), (2, 2), (31, 1), (33, 5), (200, 1), (513, 300), (1300, 7)] {
        let t = toks(n);
        let (roots, kept) = reference(&m, &t, tail);
        for feeds in [vec![n], vec![1; n.min(40)], vec![3, 17, 64, 5]] {
            let mut b = g.accel_batch().expect("the card takes the program");
            let id = b.open(n - tail, n, &all).unwrap();
            let (mut at, mut last) = (0, vec![]);
            for f in feeds.iter().chain(std::iter::repeat(&97)) {
                let e = (at + f).min(n);
                if at == e {
                    break;
                }
                last.extend(b.step(&[(id, &t[at..e])]).unwrap().pop().unwrap());
                at = e;
            }
            let o = b.finish(id).unwrap();
            assert_eq!(&last, kept.last().unwrap(), "{n} tokens, tail {tail}, {feeds:?}");
            for k in 0..roots.len() {
                assert_eq!(o.kept[k], kept[k], "{n} tokens, tail {tail}, operation {k}");
                assert_eq!(o.roots[k], roots[k], "{n} tokens, tail {tail}, root {k}");
            }
        }
    }
}

#[test]
fn sequences_computed_together_do_not_touch_each_other() {
    let m = v2(700, true);
    let g = on_card(&m);
    let none = vec![false; m.program.ops.len()];
    let lens = [5usize, 600, 33, 1, 250, 64, 7];
    let seqs: Vec<Vec<u32>> = lens.iter().enumerate().map(|(i, n)| toks(n + i)[i..].to_vec()).collect();
    let mut b = g.accel_batch().unwrap();
    let ids: Vec<usize> = seqs.iter().map(|s| b.open(s.len() - 1, s.len(), &none).unwrap()).collect();
    // different speeds: at every step each sequence gives another number of tokens, some none
    let mut at = vec![0usize; seqs.len()];
    let mut outs: Vec<Vec<i16>> = vec![vec![]; seqs.len()];
    for round in 0.. {
        let mut who = vec![];
        let mut feeds = vec![];
        for (i, s) in seqs.iter().enumerate() {
            let n = [1usize, 7, 90, 0, 3][(i + round) % 5].min(s.len() - at[i]);
            if n > 0 {
                feeds.push((ids[i], &s[at[i]..at[i] + n]));
                who.push(i);
                at[i] += n;
            }
        }
        if at.iter().zip(&seqs).all(|(a, s)| *a == s.len()) && feeds.is_empty() {
            break;
        }
        if feeds.is_empty() {
            continue;
        }
        for (i, r) in who.into_iter().zip(b.step(&feeds).unwrap()) {
            outs[i].extend(r);
        }
    }
    for (i, s) in seqs.iter().enumerate() {
        let (roots, kept) = reference(&m, s, 1);
        assert_eq!(b.finish(ids[i]).unwrap().roots, roots, "sequence {i}");
        assert_eq!(&outs[i], kept.last().unwrap(), "sequence {i}");
    }
}

#[test]
fn a_generation_and_a_dispute_on_the_card_are_the_ones_of_the_reference() {
    let m = v2(400, true);
    let (g, w) = (Arc::new(on_card(&m)), Arc::new(m.weights_tree()));
    let m = Arc::new(m);
    let prompt = toks(150);
    let gen = |m: &Arc<Model>, cheat| Prover::generate(m.clone(), w.clone(), prompt.clone(), 40, None, cheat).unwrap();
    let (a, b) = (gen(&m, None), gen(&g, None));
    assert_eq!(a.claim(), b.claim());
    let cheat = gen(&m, Some((20, 9)));
    let ctx = Ctx::for_tokens(m.program.clone(), m.weights_root(), prompt.clone()).unwrap().with_gen(40, None).unwrap();
    let mut d = Dispute::new(ctx, b.root(), cheat.root()).unwrap();
    while d.outcome().is_none() {
        let p = d.waiting_for()[0];
        let mv = if p == Party::A { b.next_move(&d, p) } else { cheat.next_move(&d, p) }.expect("a move");
        d.mv(p, mv).unwrap();
    }
    assert_eq!(d.outcome(), Some(Loser::B));
}

#[test]
fn a_model_that_reads_both_ways_runs_in_one_block() {
    let m = v2(400, false);
    let g = on_card(&m);
    let keep = vec![true; m.program.ops.len()];
    for n in [1usize, 30, 333] {
        let (x, y) = (stream::run_keep(&m, &toks(n), 1, &keep, None).unwrap(), stream::run_keep(&g, &toks(n), 1, &keep, None).unwrap());
        assert_eq!(x.kept, y.kept, "{n} tokens");
        assert_eq!(x.roots, y.roots, "{n} tokens");
    }
}

/// Workers in their own threads on one card: whatever the blocks that the engine forms, each gets the generation it would get alone.
#[test]
fn workers_that_share_the_card_get_their_own_results() {
    let m = v2(700, true);
    let (g, w) = (Arc::new(on_card(&m)), Arc::new(m.weights_tree()));
    let m = Arc::new(m);
    let prompts: Vec<Vec<u32>> = (0..12).map(|i| toks(3 + (i * 97) % 500).into_iter().map(|t| (t + i as u32) % VOCAB as u32).collect()).collect();
    let hs: Vec<_> = prompts
        .iter()
        .cloned()
        .map(|p| {
            let (g, w) = (g.clone(), w.clone());
            std::thread::spawn(move || Prover::generate(g, w, p, 25, None, None).unwrap().claim().cloned())
        })
        .collect();
    for (h, p) in hs.into_iter().zip(prompts) {
        assert_eq!(h.join().unwrap().as_ref(), Prover::generate(m.clone(), w.clone(), p, 25, None, None).unwrap().claim());
    }
}

/// A sequence that starts from the rows of a finished one has the roots of one computed from nothing; and only a request of the same scope can do so.
#[test]
fn a_common_beginning_is_reused_inside_its_scope_only() {
    let m = v2(1500, true);
    let g = on_card(&m);
    let none = vec![false; m.program.ops.len()];
    let (base, mut b) = (toks(1200), g.accel_batch().unwrap());
    let mut run = |t: &[u32], scope: Option<Hash>| {
        let before = vearl_core::int16gpu::stream_stats().0;
        let id = b.open(t.len() - 1, t.len() + 2, &none).unwrap();
        if let Some(s) = scope {
            b.share(id, s);
        }
        let mut out = b.step(&[(id, t)]).unwrap().pop().unwrap();
        out.extend(b.step(&[(id, &[3, 4])]).unwrap().pop().unwrap());
        let o = b.finish(id).unwrap();
        let mut all = t.to_vec();
        all.extend([3, 4]);
        let (roots, kept) = reference(&m, &all, 3);
        assert_eq!(o.roots, roots, "{} tokens", t.len());
        assert_eq!(&out, kept.last().unwrap(), "{} tokens", t.len());
        vearl_core::int16gpu::stream_stats().0 - before
    };
    let (alice, bob) = (Some([1u8; 32]), Some([2u8; 32]));
    let mut other = base.clone();
    other[700] = (other[700] + 1) % VOCAB as u32;
    // (other tests of this file run at the same time and reuse rows too: they add to the count, so a zero is checked with prompts nobody shares)
    run(&base, alice);
    assert!(run(&base, alice) >= 1024, "the whole beginning is there");
    assert!(run(&other, alice) >= 512, "the part before the first difference");
    assert!(run(&base[..300], alice) >= 256);
    run(&base, bob);
    run(&base, None);
    let mut long = other.clone();
    long.extend(toks(100));
    assert!(run(&long, alice) >= 1024);
}

/// The same check alone in its process: another scope, or none, takes nothing. (`cargo test -- --ignored` in the suite: the counter is global.)
#[test]
#[ignore]
fn nothing_goes_from_one_scope_to_another() {
    let m = v2(1500, true);
    let g = on_card(&m);
    let none = vec![false; m.program.ops.len()];
    let (t, mut b) = (toks(1000), g.accel_batch().unwrap());
    for (scope, reused) in [(Some([1u8; 32]), false), (Some([2u8; 32]), false), (None, false), (Some([1u8; 32]), true)] {
        let before = vearl_core::int16gpu::stream_stats().0;
        let id = b.open(t.len() - 1, t.len(), &none).unwrap();
        if let Some(s) = scope {
            b.share(id, s);
        }
        b.step(&[(id, &t)]).unwrap();
        b.finish(id).unwrap();
        assert_eq!(vearl_core::int16gpu::stream_stats().0 > before, reused, "{scope:?}");
    }
}

/// A program that is only an attention whose operands are pieces of a table: every size and every value can be chosen, the largest included.
#[allow(clippy::too_many_arguments)]
fn attention(heads: usize, kv: usize, hd: usize, score: (u16, u8), soft: (u16, u8), ctx: (u16, u8), causal: bool, size: i64) -> Model {
    let (dq, dk) = (heads * hd, kv * hd);
    let cols = dq + 2 * dk;
    let mut x = 0x9E37_79B9_7F4A_7C15u64 ^ (heads * 1000 + kv * 100 + hd) as u64;
    let table: Vec<i16> = (0..VOCAB * cols)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            if size == 0 { -32767 } else { ((x % (2 * size as u64 + 1)) as i64 - size) as i16 } // size 0: every value is the most negative one
        })
        .collect();
    // the values are copied unchanged by a matrix that picks columns: 2 * v * 16384 / 2^15
    let pick = |from: usize, n: usize| WMat { rows: n, cols, w: (0..n * cols).map(|i| if i % cols == from + i / cols { 2 } else { 0 }).collect(), m: vec![16384; n], s: vec![15; n] };
    let mats = vec![pick(0, dq), pick(dq, dk), pick(dq + dk, dk)];
    let mut ops = vec![
        Op::EmbedT { table: 0, cols: cols as u32 },
        Op::Linear { x: 0, w: 0 },
        Op::Linear { x: 0, w: 1 },
        Op::Linear { x: 0, w: 2 },
        Op::Attention { q: 1, k: 2, v: 3, heads: heads as u32, kv_heads: kv as u32, hd: hd as u32, score, soft, ctx, causal },
    ];
    if causal {
        ops.push(Op::Tail { x: 4 });
    }
    let program = Program {
        ops,
        mats: mats.iter().map(|m| MatSpec { rows: m.rows as u32, cols: m.cols as u32 }).collect(),
        tables: vec![TableSpec { len: table.len() as u32, root: tensor_root(&table) }],
    };
    Model::new(program, mats, vec![table])
}

fn same_attention(m: &Model, n: usize, cuts: &[usize], what: &str) {
    let g = on_card(m);
    let t = toks(n);
    let keep = vec![true; m.program.ops.len()];
    let (roots, kept) = reference(m, &t, 1);
    let mut b = g.accel_batch().expect("the card takes the program");
    let id = b.open(n - 1, n, &keep).unwrap();
    let (mut at, mut i) = (0, 0);
    while at < n {
        let e = (at + cuts[i % cuts.len()]).min(n);
        b.step(&[(id, &t[at..e])]).unwrap();
        (at, i) = (e, i + 1);
    }
    let o = b.finish(id).unwrap();
    for k in 0..roots.len() {
        assert_eq!(o.kept[k], kept[k], "{what}, {n} tokens, cuts {cuts:?}, operation {k}");
        assert_eq!(o.roots[k], roots[k], "{what}, {n} tokens, cuts {cuts:?}, root {k}");
    }
}

/// The three ways the card computes an attention (tiles, small blocks, one token), the two of its softmax by length, and the limits of every scale.
#[test]
fn an_attention_of_any_shape_and_any_values_is_the_one_of_the_reference() {
    let mut cases = 0;
    for (heads, kv, hd) in [(4, 2, 32), (8, 2, 64), (2, 2, 128), (1, 1, 32), (6, 3, 20), (4, 1, 8), (16, 1, 32)] {
        for (score, soft, size) in [
            ((900, 20), (40, 8), 9000),        // ordinary
            ((32767, 30), (32767, 14), 32767), // the largest multipliers and values
            ((32767, 15), (3, 1), 32767),      // the scores saturate
            ((900, 24), (32767, 31), 20000),   // nearly equal weights, the last shift that is computed
            ((900, 24), (32767, 32), 20000),   // the first shift that gives equal weights
            ((900, 24), (0, 5), 20000),
            ((1, 62), (32767, 62), 32767),
            ((32767, 40), (32767, 1), 0), // the largest sums: every operand at -32767
        ] {
            let m = attention(heads, kv, hd, score, soft, (32767, 15), true, size);
            for (n, cuts) in [(1usize, vec![1usize]), (330, vec![256]), (330, vec![1, 60, 5, 12, 13, 100]), (2300, vec![256, 1, 17, 250])] {
                same_attention(&m, n, &cuts, &format!("{heads}/{kv}/{hd} score {score:?} soft {soft:?} size {size}"));
                cases += 1;
            }
        }
    }
    println!("{cases} cases");
}

#[test]
fn an_attention_that_reads_both_ways_is_the_one_of_the_reference() {
    for (heads, kv, hd) in [(4, 2, 32), (4, 1, 8), (2, 1, 128)] {
        let m = attention(heads, kv, hd, (900, 20), (400, 8), (32767, 15), false, 12000);
        let g = on_card(&m);
        let keep = vec![true; m.program.ops.len()];
        for n in [1usize, 40, 700, 2500] {
            let (x, y) = (stream::run_keep(&m, &toks(n), 1, &keep, None).unwrap(), stream::run_keep(&g, &toks(n), 1, &keep, None).unwrap());
            assert_eq!(x.kept, y.kept, "{heads}/{kv}/{hd}, {n} tokens");
            assert_eq!(x.roots, y.roots, "{heads}/{kv}/{hd}, {n} tokens");
        }
    }
}

/// Past 20,480 keys a row of scores no longer fits in the shared memory of the card.
#[test]
fn an_attention_longer_than_the_shared_memory_is_the_one_of_the_reference() {
    let m = attention(2, 1, 32, (900, 21), (500, 8), (32767, 15), true, 12000);
    same_attention(&m, 21_100, &[256, 256, 256, 1], "long");
    let m = attention(2, 1, 8, (900, 19), (500, 8), (32767, 15), true, 12000);
    same_attention(&m, 20_700, &[256], "long, small blocks");
}

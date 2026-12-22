//! Programs of version 2 (docs/28): the fused attention gives the values of the operations it replaces, the engine that works block by block gives the roots of the
//! run at once, a generation is one trace, and a cheater on any operation, at any entry behind an attention cell, loses its dispute.
use std::sync::Arc;
use vearl_core::crypto::*;
use vearl_core::infer::*;
use vearl_core::stream::{self, Commit, Session};

#[path = "support/infer_lm.rs"]
mod lm;
use lm::*;

fn v2() -> (Model, Model) {
    let a = model();
    let b = Model::new(a.program.fused().unwrap(), a.mats.clone(), a.tables.clone());
    b.check().unwrap();
    assert_eq!((a.program.version(), b.program.version()), (1, 2));
    assert!(b.program.is_append_only());
    (a, b)
}

/// operation of the fused program -> operation of the program it comes from (embedding ... rope k, attention, o, add, tail, rms, logits, bias)
const FROM: [usize; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 13, 14, 15, 16, 17, 18];

#[test]
fn the_root_that_grows_is_the_root_of_the_whole() {
    let vals: Vec<i16> = (0..9 * CHUNK + 77).map(|i| (i * 7919 % 60000) as u16 as i16).collect();
    for step in [1usize, 63, 1000, 1024, 1500, 5000] {
        let (mut c, mut n) = (Commit::default(), 0);
        for b in vals.chunks(step) {
            c.push(b);
            n += b.len();
            if n % 5 == 0 || n == vals.len() || step > 500 {
                assert_eq!(c.root(), tensor_root(&vals[..n]), "{n} values by {step}");
            }
        }
    }
}

#[test]
fn the_fused_program_gives_the_values_of_the_one_it_replaces() {
    let (a, b) = v2();
    for n in [1usize, 2, 7, 33] {
        let t = Input::Tokens(toks(n));
        let (x, y) = (run_honest(&a, &t).unwrap(), run_honest(&b, &t).unwrap());
        assert_eq!(y.len(), FROM.len());
        for (k, f) in FROM.iter().enumerate() {
            assert_eq!(y[k], x[*f], "{n} tokens, operation {k}");
        }
        // the judge's function gives the same cells as the engine
        for (k, t2) in y.iter().enumerate() {
            for cell in (0..t2.len()).step_by(1 + t2.len() / 150) {
                assert_eq!(reference_cell(&b, &toks(n), &y, k, cell).unwrap(), t2[cell], "operation {k} cell {cell}");
            }
        }
    }
}

#[test]
fn the_blocks_do_not_change_a_root() {
    let (_, b) = v2();
    let (t, n_ops) = (toks(37), b.program.ops.len());
    for tail in [1usize, 5, 37] {
        let mut want: Option<Vec<Hash>> = None;
        for block in [37usize, 1, 4, 10] {
            let mut s = Session::new(&b, 37 - tail, 37, vec![true; n_ops]).unwrap();
            for c in t.chunks(block) {
                s.feed_with(c, None).unwrap();
            }
            let out = s.out().unwrap();
            for (r, v) in out.roots.iter().zip(&out.kept) {
                assert_eq!(*r, tensor_root(v));
            }
            assert_eq!(want.get_or_insert(out.roots.clone()), &out.roots, "tail {tail}, blocks of {block}");
        }
    }
}

#[test]
fn a_generation_is_one_trace_with_the_tokens_of_version_1() {
    let (a, b) = v2();
    let prompt = toks(5);
    let gen = |m: &Model, eos| Prover::generate(Arc::new(m.clone()), Arc::new(m.weights_tree()), prompt.clone(), 9, eos, None).unwrap();
    let (x, y) = (gen(&a, None), gen(&b, None));
    assert_eq!(x.claim().unwrap().tokens, y.claim().unwrap().tokens);
    // the claimed root is the root of the run at once on the prompt and all the tokens but the last
    let mut ids = prompt.clone();
    ids.extend_from_slice(&y.claim().unwrap().tokens[..8]);
    let once = stream::run_keep(&b, &ids, 9, &vec![false; b.program.ops.len()], None).unwrap();
    assert_eq!(Trace::from_roots(once.kept, once.roots).root(), y.claim().unwrap().steps_root);
    let eos = x.claim().unwrap().tokens[3];
    assert_eq!(gen(&a, Some(eos)).claim().unwrap().tokens, gen(&b, Some(eos)).claim().unwrap().tokens);
}

fn play(c: Ctx, pa: &Prover, pb: &Prover) -> (Loser, usize) {
    let mut d = Dispute::new(c, pa.root(), pb.root()).unwrap();
    for round in 0..10_000 {
        if let Some(l) = d.outcome() {
            return (l, round);
        }
        for party in d.waiting_for() {
            let pr = if party == Party::A { pa } else { pb };
            if let Some(mv) = pr.next_move(&d, party) {
                // what crosses the network is what is played
                let mv: Move = bincode::deserialize(&bincode::serialize(&mv).unwrap()).unwrap();
                d.mv(party, mv).unwrap();
                break;
            }
        }
    }
    panic!("the dispute does not end");
}

fn cheat_on(ops: std::ops::Range<usize>) {
    let (_, b) = v2();
    let (m, w, t) = (Arc::new(b.clone()), Arc::new(b.weights_tree()), toks(33));
    let honest = Prover::stream_pass(m.clone(), w.clone(), t.clone(), 1, None).unwrap();
    let sh = b.program.shapes_for(33).unwrap();
    assert_eq!(sh.len(), 16);
    let in_tail = b.program.in_tail();
    for op in ops {
        for pos in [0usize, 20, 32] {
            let pos = if in_tail[op] { 32 } else { pos };
            let cheat = Prover::stream_pass(m.clone(), w.clone(), t.clone(), 1, Some((op, pos, (op * 131 + 17) % sh[op].1))).unwrap();
            let ctx = || Ctx::for_tokens(b.program.clone(), b.weights_root(), t.clone()).unwrap();
            assert_eq!(play(ctx(), &honest, &cheat).0, Loser::B, "operation {op} token {pos}");
            assert_eq!(play(ctx(), &cheat, &honest).0, Loser::A, "operation {op} token {pos}");
        }
    }
}

#[test]
fn a_cheater_on_the_embedding_or_a_projection_loses() {
    cheat_on(0..5);
}
#[test]
fn a_cheater_on_a_norm_a_rope_or_the_attention_loses() {
    cheat_on(5..10);
}
#[test]
fn a_cheater_on_the_output_the_tail_or_the_logits_loses() {
    cheat_on(10..16);
}

#[test]
fn a_cheater_in_a_generation_loses() {
    let (_, b) = v2();
    let (m, w, prompt) = (Arc::new(b.clone()), Arc::new(b.weights_tree()), toks(5));
    let gen = |cheat| Prover::generate(m.clone(), w.clone(), prompt.clone(), 6, None, cheat).unwrap();
    let ctx = || Ctx::for_tokens(b.program.clone(), b.weights_root(), prompt.clone()).unwrap().with_gen(6, None).unwrap();
    let honest = gen(None);
    let mut other_tokens = 0;
    for (step, op) in [(0usize, 2usize), (1, 9), (2, 9), (3, 14), (4, 15), (5, 15), (2, 0), (0, 12)] {
        let cheat = gen(Some((step, op)));
        other_tokens += (cheat.claim().unwrap().tokens != honest.claim().unwrap().tokens) as usize;
        assert_eq!(play(ctx(), &honest, &cheat).0, Loser::B, "step {step} operation {op}");
        assert_eq!(play(ctx(), &cheat, &honest).0, Loser::A, "step {step} operation {op}");
    }
    let _ = other_tokens;
    for step in 0..6 {
        let mut liar = gen(None);
        let t = liar.claim().unwrap().tokens[step];
        liar.lie_about_token(step, (t + 1) % VOCAB as u32);
        assert_eq!(play(ctx(), &honest, &liar).0, Loser::B, "a wrong token at step {step}");
        assert_eq!(play(ctx(), &liar, &honest).0, Loser::A, "a wrong token at step {step}");
    }
}

/// The three rows behind an attention cell, forged by hand: whatever row the cheater bends (score, weight, running sum, or nothing but the final value), at the first
/// entry, at the last one and on both sides of a chunk border, the honest party wins with the openings it has.
#[test]
fn a_forged_row_behind_an_attention_cell_loses() {
    // a sequence longer than a chunk, so that the rows have two of them: the Rope tables of the test model are made longer
    let (a, _) = v2();
    let (half, len) = (8usize, CHUNK + 40);
    let mut tables = a.tables.clone();
    for (i, t) in tables.iter_mut().take(2).enumerate() {
        *t = (0..len * half).map(|x| { let g = (x / half) as f64 * 0.31 / (1.0 + (x % half) as f64); (16384.0 * if i == 0 { g.cos() } else { g.sin() }).round() as i16 }).collect();
    }
    let mut p = a.program.fused().unwrap();
    p.tables = tables.iter().map(|t| TableSpec { len: t.len() as u32, root: tensor_root(t) }).collect();
    let b = Model::new(p, a.mats.clone(), tables);
    b.check().unwrap();
    let t = toks(len);
    let (m, w) = (Arc::new(b.clone()), Arc::new(b.weights_tree()));
    let honest = Prover::stream_pass(m.clone(), w.clone(), t.clone(), 1, None).unwrap();
    let (op, pos, col) = (9usize, len - 1, 21usize);
    let cheat = Prover::stream_pass(m, w, t.clone(), 1, Some((op, pos, col))).unwrap();
    for which in 0..3u8 {
        for j in [0usize, 5, CHUNK - 1, CHUNK, CHUNK + 1, len - 1] {
            for honest_is_a in [true, false] {
                let ctx = Ctx::for_tokens(b.program.clone(), b.weights_root(), t.clone()).unwrap();
                let (ra, rb) = if honest_is_a { (honest.root(), cheat.root()) } else { (cheat.root(), honest.root()) };
                let mut d = Dispute::new(ctx, ra, rb).unwrap();
                let (hp, cp) = if honest_is_a { (Party::A, Party::B) } else { (Party::B, Party::A) };
                let mut forged: Option<[Vec<i64>; 3]> = None;
                while d.outcome().is_none() {
                    if d.waiting_for().contains(&hp) {
                        if let Some(mv) = honest.next_move(&d, hp) {
                            d.mv(hp, mv).unwrap();
                            continue;
                        }
                    }
                    // the cheater bends entry `j` of row `which` (and everything after it in the running sums)
                    let mv = match &d.phase {
                        Phase::AttnRoots { op, cell, .. } => {
                            let mut r = cheat_rows(&cheat, *op, *cell);
                            r[which as usize][j] += 1;
                            if which == 2 {
                                r[2].iter_mut().skip(j + 1).for_each(|v| *v += 1);
                            }
                            let roots = [0, 1, 2].map(|i| tree(i as u8, &r[i]).root());
                            forged = Some(r);
                            Move::AttnRoots(roots)
                        }
                        Phase::AttnRow { which: w, descent: ds, .. } => {
                            assert_eq!(*w, which);
                            let tr = tree(*w, &forged.as_ref().unwrap()[*w as usize]);
                            Move::Children(tr.at(ds.level - 1, 2 * ds.index), tr.at(ds.level - 1, 2 * ds.index + 1))
                        }
                        Phase::AttnChunk { which: w, chunk, .. } => {
                            let r = &forged.as_ref().unwrap()[*w as usize];
                            Move::RowChunk(r[chunk * CHUNK..(chunk * CHUNK + CHUNK).min(r.len())].to_vec())
                        }
                        _ => cheat.next_move(&d, cp).expect("the cheater plays"),
                    };
                    d.mv(cp, mv).unwrap();
                }
                assert_eq!(d.outcome(), Some(if honest_is_a { Loser::B } else { Loser::A }), "row {which} entry {j}");
            }
        }
    }
}

fn tree(which: u8, v: &[i64]) -> MerkleTree {
    attention_row_tree(which, v)
}
fn cheat_rows(p: &Prover, op: usize, cell: usize) -> [Vec<i64>; 3] {
    p.attn_rows(op, cell).unwrap()
}

#[test]
fn what_version_2_refuses() {
    let (a, b) = v2();
    // nothing of version 1 in a program of version 2, no position-dependent operation after the tail, no mix of the tail with the rest
    let with = |f: &dyn Fn(&mut Vec<Op>)| {
        let mut p = b.program.clone();
        f(&mut p.ops);
        p.shapes_for(4)
    };
    assert!(with(&|_| {}).is_ok());
    assert!(with(&|o| o.push(Op::Transpose { x: 0 })).is_err());
    assert!(with(&|o| o.push(Op::LastRow { x: 0 })).is_err());
    assert!(with(&|o| o.push(Op::Tail { x: 12 })).is_err());
    assert!(with(&|o| o.push(Op::Add { a: 0, b: 12, ma: 1, mb: 1, s: 1 })).is_err());
    assert!(with(&|o| o.push(Op::Rope { x: 12, head: 16, cos: 0, sin: 1 })).is_err());
    assert!(b.program.shapes_tail(4, 5).is_err() && b.program.shapes_tail(4, 0).is_err());
    assert!(a.program.shapes_tail(4, 2).is_err(), "version 1 has no tail");
    assert!(b.program.shapes_for(41).is_err(), "longer than the Rope tables");
    // a generation needs the logits at the end and a causal attention
    let mut p = b.program.clone();
    p.ops.truncate(12);
    assert!(Ctx::for_tokens(p, [0; 32], toks(3)).unwrap().with_gen(2, None).is_err());
    let mut p = b.program.clone();
    if let Op::Attention { causal, .. } = &mut p.ops[9] {
        *causal = false;
    }
    assert!(!p.is_append_only());
    assert!(Ctx::for_tokens(p.clone(), [0; 32], toks(3)).unwrap().with_gen(2, None).is_err());
    // which still runs as one pass, in one block
    let m = Model::new(p, b.mats.clone(), b.tables.clone());
    let once = run_honest(&m, &Input::Tokens(toks(9))).unwrap();
    let keep = vec![true; m.program.ops.len()];
    assert_eq!(stream::run_keep(&m, &toks(9), 1, &keep, None).unwrap().kept, once);
    assert!(Session::new(&m, 8, 9, keep).unwrap().feed_with(&toks(4), None).is_err());
}

//! Dispute of two executions of a model down to one operation (docs/24): the cheater always loses, whoever it is, wherever it cheats.
use vearl_core::crypto::*;
use vearl_core::infer::*;

const T: usize = 40; // tokens
const D: usize = 64; // features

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

fn rope_tables() -> (Vec<i16>, Vec<i16>) {
    let half = 16;
    let (mut c, mut s) = (vec![], vec![]);
    for t in 0..T {
        for i in 0..half {
            let a = t as f64 * 0.37 / (1.0 + i as f64);
            c.push((16384.0 * a.cos()).round() as i16);
            s.push((16384.0 * a.sin()).round() as i16);
        }
    }
    (c, s)
}

/// Ten operations covering every kind: Input, Rms, Linear, Rope, MatMulT, Softmax, Lut, Mul, Add, Linear (other shape).
fn model() -> Model {
    let mut rng = Rng(0x9E3779B97F4A7C15);
    let mut mat = |rows: usize, cols: usize| WMat {
        rows,
        cols,
        w: (0..rows * cols).map(|_| rng.range(-127, 127) as i8).collect(),
        m: (0..rows).map(|_| rng.range(2000, 9000) as u16).collect(),
        s: (0..rows).map(|_| rng.range(24, 28) as u8).collect(),
    };
    let mats = vec![mat(D, D), mat(32, D)];
    let (cos, sin) = rope_tables();
    let lut: Vec<i16> = (0..65536i32).map(|i| ((i - 32768) / 2) as i16).collect();
    let tables = vec![cos, sin, lut];
    let program = Program {
        ops: vec![
            Op::Input { rows: T as u32, cols: D as u32 },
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

fn input(seed: u64) -> Vec<i16> {
    let mut r = Rng(seed);
    (0..T * D).map(|_| r.range(-3000, 3000) as i16).collect()
}

fn bump(v: i16) -> i16 {
    if v >= 32766 {
        v - 1
    } else {
        v + 1
    }
}

fn other(v: i16, not: i16) -> i16 {
    [v + 2, v - 2, v + 3, v - 3].into_iter().find(|c| *c != v && *c != not && (-32767..=32767).contains(c)).unwrap()
}

fn ctx(m: &Model, inp: &[i16]) -> Ctx {
    Ctx::new(m.program.clone(), m.weights_root(), inp).unwrap()
}

fn cell_of(m: &Model, k: usize) -> usize {
    let sh = m.program.shapes().unwrap()[k];
    (k * 131 + 17) % (sh.0 * sh.1)
}

/// Plays the dispute with two honest-behaving provers over (possibly different) traces.
fn play(c: Ctx, pa: &Prover, pb: &Prover) -> (Loser, usize) {
    let mut d = Dispute::new(c, pa.trace.root(), pb.trace.root()).unwrap();
    let mut moves = 0;
    for _ in 0..500 {
        if let Some(l) = d.outcome() {
            return (l, moves);
        }
        for (p, pr) in [(Party::A, pa), (Party::B, pb)] {
            if let Some(m) = pr.next_move(&d, p) {
                d.mv(p, m).unwrap_or_else(|e| panic!("{p:?}: {e}"));
                moves += 1;
            }
        }
    }
    panic!("the dispute does not end");
}

#[test]
fn the_model_runs_and_its_commitments_are_stable() {
    let m = model();
    m.check().unwrap();
    let inp = input(1);
    let t1 = Trace::new(run(&m, &inp).unwrap());
    let t2 = Trace::new(run(&m, &inp).unwrap());
    assert_eq!(t1.root(), t2.root());
    assert_ne!(t1.root(), Trace::new(run(&m, &input(2)).unwrap()).root());
    assert_eq!(t1.tensors.len(), 10);
    assert_eq!(t1.tensors[9].len(), T * 32);
    // the softmax rows are probability distributions (causal: zero above the diagonal)
    let sm = &t1.tensors[5];
    for t in 0..T {
        assert!(sm[t * T + t + 1..(t + 1) * T].iter().all(|v| *v == 0));
        let s: i64 = sm[t * T..(t + 1) * T].iter().map(|v| *v as i64).sum();
        assert!((s - 32767).abs() <= T as i64, "row {t} sums to {s}");
    }
    // nothing to dispute between equal roots
    assert!(Dispute::new(ctx(&m, &inp), t1.root(), t2.root()).is_err());
    // the model id depends on the weights
    let mut m2 = m.clone();
    m2.mats[0].w[5] = m2.mats[0].w[5].saturating_add(1).max(-127);
    assert_ne!(m.id(), m2.id());
}

#[test]
fn a_cheater_at_any_operation_loses_whoever_it_is() {
    let m = model();
    let inp = input(3);
    let honest = run(&m, &inp).unwrap();
    let c = ctx(&m, &inp);
    for k in 1..m.program.ops.len() {
        let cell = cell_of(&m, k);
        let cheat = run_with(&m, &inp, &mut |kk, cc, v| if kk == k && cc == cell { bump(v) } else { v }).unwrap();
        assert_ne!(cheat[k][cell], honest[k][cell]);
        let (h, ch) = (Prover::new(&m, honest.clone()), Prover::new(&m, cheat));
        let (l, moves) = play(c.clone(), &h, &ch);
        assert_eq!(l, Loser::B, "op {k}: cheater as B");
        let (l, _) = play(c.clone(), &ch, &h);
        assert_eq!(l, Loser::A, "op {k}: cheater as A");
        // 10 operations: 4 levels of trace tree, at most 2 of tensor tree, one chunk, one judgement
        assert!(moves <= 2 * (4 + 1 + 2) + 4, "op {k}: {moves} moves");
    }
}

#[test]
fn a_cheater_that_only_changes_what_it_publishes_also_loses() {
    // the tensor of one operation is altered after the fact: the next operations still come from the honest values
    let m = model();
    let inp = input(4);
    let honest = run(&m, &inp).unwrap();
    let c = ctx(&m, &inp);
    for k in [2usize, 5, 9] {
        let mut t = honest.clone();
        let cell = cell_of(&m, k);
        t[k][cell] = bump(t[k][cell]);
        let (l, _) = play(c.clone(), &Prover::new(&m, honest.clone()), &Prover::new(&m, t));
        assert_eq!(l, Loser::B, "op {k}");
    }
}

#[test]
fn two_wrong_values_at_the_same_cell_make_both_lose() {
    let m = model();
    let inp = input(5);
    let c = ctx(&m, &inp);
    let k = 2;
    let cell = cell_of(&m, k);
    let a = run_with(&m, &inp, &mut |kk, cc, v| if kk == k && cc == cell { bump(v) } else { v }).unwrap();
    let b = run_with(&m, &inp, &mut |kk, cc, v| if kk == k && cc == cell { other(v, bump(v)) } else { v }).unwrap();
    let (l, _) = play(c, &Prover::new(&m, a), &Prover::new(&m, b));
    assert_eq!(l, Loser::Both);
}

#[test]
fn the_first_differing_cell_decides() {
    // A is wrong at cell c1, B at a later cell c2 of the same operation: the dispute lands on c1 and only A loses
    let m = model();
    let inp = input(6);
    let c = ctx(&m, &inp);
    let k = 2;
    let (c1, c2) = (100, 1500); // second chunk
    let a = run_with(&m, &inp, &mut |kk, cc, v| if kk == k && cc == c1 { bump(v) } else { v }).unwrap();
    let b = run_with(&m, &inp, &mut |kk, cc, v| if kk == k && cc == c2 { bump(v) } else { v }).unwrap();
    let (l, _) = play(c, &Prover::new(&m, a), &Prover::new(&m, b));
    assert_eq!(l, Loser::A);
}

#[test]
fn a_different_input_loses_without_any_evidence() {
    let m = model();
    let (i1, i2) = (input(7), input(8));
    let (a, b) = (Prover::new(&m, run(&m, &i1).unwrap()), Prover::new(&m, run(&m, &i2).unwrap()));
    let (l, _) = play(ctx(&m, &i1), &a, &b);
    assert_eq!(l, Loser::B);
    let (l, _) = play(ctx(&m, &i1), &b, &a);
    assert_eq!(l, Loser::A);
}

#[test]
fn a_trace_with_something_in_the_padding_loses() {
    let m = model();
    let inp = input(9);
    let honest = Prover::new(&m, run(&m, &inp).unwrap());
    let mut junk = Prover::new(&m, run(&m, &inp).unwrap());
    let mut leaves: Vec<Hash> = junk.trace.roots.iter().enumerate().map(|(k, r)| trace_leaf(k, r)).collect();
    leaves.push([7u8; 32]); // a leaf beyond the last operation
    junk.trace.tree = MerkleTree::new(leaves);
    let (l, _) = play(ctx(&m, &inp), &honest, &junk);
    assert_eq!(l, Loser::B);
}

#[test]
fn forged_moves_are_refused_and_change_nothing() {
    let m = model();
    let inp = input(10);
    let honest = run(&m, &inp).unwrap();
    let k = 2;
    let cell = cell_of(&m, k);
    let cheat = run_with(&m, &inp, &mut |kk, cc, v| if kk == k && cc == cell { bump(v) } else { v }).unwrap();
    let (pa, pb) = (Prover::new(&m, honest), Prover::new(&m, cheat));
    let mut d = Dispute::new(ctx(&m, &inp), pa.trace.root(), pb.trace.root()).unwrap();
    // children that do not hash to the node
    assert!(d.mv(Party::A, Move::Children([1; 32], [2; 32])).is_err());
    // a move of another kind
    assert!(d.mv(Party::A, Move::TensorRoot([0; 32])).is_err());
    // drive to the judgement, but with a forged evidence at the end
    let mut guard = 0;
    while !matches!(d.phase, Phase::Judge { .. }) {
        guard += 1;
        assert!(guard < 100);
        for (p, pr) in [(Party::A, &pa), (Party::B, &pb)] {
            if let Some(mv) = pr.next_move(&d, p) {
                // a party cannot move twice in a round
                d.mv(p, mv.clone()).unwrap();
                assert!(d.mv(p, mv).is_err());
            }
        }
    }
    let Phase::Judge { op, cell: c, .. } = d.phase.clone() else { unreachable!() };
    assert_eq!((op, c), (k, cell));
    let good = pa.evidence(op, c).unwrap();
    // a value of an opened chunk altered
    let mut forged = good.clone();
    if let Opening::Tensor { chunks, .. } = &mut forged.0[0] {
        chunks[0].vals[0] = bump(chunks[0].vals[0]);
    }
    assert!(d.mv(Party::A, Move::Evidence(forged)).is_err());
    // a weight row altered
    let mut forged = good.clone();
    if let Opening::Weight { data, .. } = &mut forged.0[1] {
        data[0] = if data[0] == 100 { 99 } else { 100 };
    }
    assert!(d.mv(Party::A, Move::Evidence(forged)).is_err());
    // a multiplier altered
    let mut forged = good.clone();
    if let Opening::Weight { m, .. } = &mut forged.0[1] {
        *m += 1;
    }
    assert!(d.mv(Party::A, Move::Evidence(forged)).is_err());
    // an opening missing, then one too many
    assert!(d.mv(Party::A, Move::Evidence(Evidence(good.0[..1].to_vec()))).is_err());
    let mut extra = good.clone();
    extra.0.push(good.0[0].clone());
    assert!(d.mv(Party::A, Move::Evidence(extra)).is_err());
    // nothing changed: the true evidence is still accepted and the cheater (B) loses
    assert!(matches!(d.phase, Phase::Judge { .. }));
    d.mv(Party::B, Move::Evidence(good)).unwrap();
    assert_eq!(d.outcome(), Some(Loser::B));
    assert!(d.mv(Party::A, Move::Chunk(vec![])).is_err());
}

#[test]
fn a_lying_chunk_or_tensor_root_is_refused() {
    let m = model();
    let inp = input(11);
    let honest = run(&m, &inp).unwrap();
    let k = 2;
    let cell = cell_of(&m, k);
    let cheat = run_with(&m, &inp, &mut |kk, cc, v| if kk == k && cc == cell { bump(v) } else { v }).unwrap();
    let (pa, pb) = (Prover::new(&m, honest), Prover::new(&m, cheat));
    let mut d = Dispute::new(ctx(&m, &inp), pa.trace.root(), pb.trace.root()).unwrap();
    // go down the trace tree
    while matches!(d.phase, Phase::Trace(_)) {
        for (p, pr) in [(Party::A, &pa), (Party::B, &pb)] {
            d.mv(p, pr.next_move(&d, p).unwrap()).unwrap();
        }
    }
    // a tensor root that is not the committed leaf
    assert!(matches!(d.phase, Phase::TensorRoots { .. }));
    assert!(d.mv(Party::B, Move::TensorRoot(pa.trace.roots[k])).is_err());
    assert!(d.mv(Party::B, Move::TensorRoot([9; 32])).is_err());
    for (p, pr) in [(Party::A, &pa), (Party::B, &pb)] {
        d.mv(p, pr.next_move(&d, p).unwrap()).unwrap();
    }
    while matches!(d.phase, Phase::Tensor { .. }) {
        for (p, pr) in [(Party::A, &pa), (Party::B, &pb)] {
            d.mv(p, pr.next_move(&d, p).unwrap()).unwrap();
        }
    }
    // B tries to pass off A's chunk, or a chunk of the wrong size
    let Phase::Chunk { chunk, .. } = d.phase.clone() else { panic!("not at a chunk") };
    let honest_chunk = match pa.next_move(&d, Party::A).unwrap() {
        Move::Chunk(v) => v,
        _ => unreachable!(),
    };
    assert!(d.mv(Party::B, Move::Chunk(honest_chunk.clone())).is_err());
    assert!(d.mv(Party::B, Move::Chunk(honest_chunk[1..].to_vec())).is_err());
    let _ = chunk;
}

#[test]
fn a_program_that_is_not_well_formed_is_refused() {
    let m = model();
    let mut p = m.program.clone();
    p.ops[2] = Op::Linear { x: 5, w: 0 }; // reads an operation not computed yet
    assert!(p.shapes().is_err());
    let mut p = m.program.clone();
    p.ops[2] = Op::Linear { x: 1, w: 1 }; // output has 32 columns: the Add of operation 8 then mixes 32 and 64 columns
    assert!(p.shapes().is_err());
    let mut p = m.program.clone();
    p.ops[4] = Op::MatMulT { a: 3, b: 3, m: 40000, s: 22 }; // multiplier too large
    assert!(p.shapes().is_err());
    let mut p = m.program.clone();
    p.ops[3] = Op::Rope { x: 2, head: 30, cos: 0, sin: 1 }; // table size does not fit
    assert!(p.shapes().is_err());
    let mut p = m.program.clone();
    p.ops.push(Op::Input { rows: 1, cols: 1 });
    assert!(p.shapes().is_err());
    // data that does not match the program
    let mut bad = m.clone();
    bad.tables[0][0] += 1;
    assert!(bad.check().is_err());
    let mut bad = m.clone();
    bad.mats[0].m[0] = 40000;
    assert!(bad.check().is_err());
}

/// The same model whose first operation embeds public tokens through a 50-word vocabulary.
fn token_model() -> Model {
    let mut m = model();
    let mut rng = Rng(0xABCDEF123456789);
    let emb = WMat {
        rows: 50,
        cols: D,
        w: (0..50 * D).map(|_| rng.range(-127, 127) as i8).collect(),
        m: (0..50).map(|_| rng.range(20000, 32000) as u16).collect(),
        s: vec![10; 50],
    };
    m.program.mats.push(MatSpec { rows: 50, cols: D as u32 });
    m.mats.push(emb);
    m.program.ops[0] = Op::Embed { mat: 2 };
    m
}

fn tokens() -> Vec<u32> {
    let mut r = Rng(77);
    (0..T).map(|_| r.range(0, 49) as u32).collect()
}

#[test]
fn tokens_are_embedded_by_the_first_operation_and_a_cheater_loses_anywhere() {
    let m = token_model();
    m.check().unwrap();
    let toks = tokens();
    let honest = run_input(&m, &Input::Tokens(toks.clone()), &mut |_, _, v| v).unwrap();
    assert_eq!(honest[0].len(), T * D);
    assert!(honest[0].iter().any(|v| v.abs() > 500), "the embedding is not trivial");
    // a different token list gives a different trace, and a fixed tensor cannot be given to an Embed program
    let other = run_input(&m, &Input::Tokens(tokens().iter().map(|t| (t + 1) % 50).collect()), &mut |_, _, v| v).unwrap();
    assert_ne!(Trace::new(honest.clone()).root(), Trace::new(other).root());
    assert!(run(&m, &input(1)).is_err());
    assert!(run_input(&m, &Input::Tokens(vec![50]), &mut |_, _, v| v).is_err(), "token outside the vocabulary");
    let c = Ctx::for_tokens(m.program.clone(), m.weights_root(), toks.clone()).unwrap();
    for k in 0..m.program.ops.len() {
        let cell = (k * 131 + 17) % (m.program.shapes_for(T).unwrap()[k].0 * m.program.shapes_for(T).unwrap()[k].1);
        let cheat = run_input(&m, &Input::Tokens(toks.clone()), &mut |kk, cc, v| if kk == k && cc == cell { bump(v) } else { v });
        // the first operation is also computed by `run_input` from the tokens: tamper is applied from operation 1 only,
        // so for k = 0 the cheater alters the published tensor afterwards
        let mut cheat = match cheat {
            Ok(t) => t,
            Err(e) => panic!("{e}"),
        };
        if k == 0 {
            cheat = honest.clone();
            cheat[0][cell] = bump(cheat[0][cell]);
        }
        let (h, ch) = (Prover::with_tokens(&m, honest.clone(), toks.clone()), Prover::with_tokens(&m, cheat, toks.clone()));
        let play = |a: &Prover, b: &Prover| {
            let mut d = Dispute::new(c.clone(), a.trace.root(), b.trace.root()).unwrap();
            for _ in 0..200 {
                if let Some(l) = d.outcome() {
                    return l;
                }
                for (p, pr) in [(Party::A, a), (Party::B, b)] {
                    if let Some(mv) = pr.next_move(&d, p) {
                        d.mv(p, mv).unwrap_or_else(|e| panic!("op {k} {p:?}: {e}"));
                    }
                }
            }
            panic!("op {k}: no end");
        };
        assert_eq!(play(&h, &ch), Loser::B, "op {k}");
        assert_eq!(play(&ch, &h), Loser::A, "op {k}");
    }
}

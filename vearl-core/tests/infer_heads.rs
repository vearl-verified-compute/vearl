//! Multi-head attention with shared key heads, a word table and a transposition, in the verified format (docs/24): the bulk execution
//! gives, cell by cell, what the judge's function gives, and a cheater at any operation loses a dispute.
use vearl_core::crypto::*;
use vearl_core::infer::*;

const D: usize = 64;
const HEADS: usize = 4;
const KV: usize = 2;
const HD: usize = 16;
const VOCAB: usize = 50;
const MAXT: usize = 24;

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

fn model() -> Model {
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

fn toks(n: usize) -> Vec<u32> {
    let mut r = Rng(5);
    (0..n).map(|_| r.range(0, VOCAB as i64 - 1) as u32).collect()
}

#[test]
fn a_job_costs_what_its_compute_costs() {
    let m = model();
    let (a, b) = (m.program.macs_for(2).unwrap(), m.program.macs_for(8).unwrap());
    assert!(a > 0 && b > a, "more tokens, more multiply-accumulates ({a} then {b})");
    let f2 = vearl_core::inferjob::floor_price(&m.program, 8, 2).unwrap();
    let f3 = vearl_core::inferjob::floor_price(&m.program, 8, 3).unwrap();
    assert!(f2 >= vearl_core::state::MIN_ESCROW && f3 >= f2, "the flat floor, and one more execution never costs less");
}

#[test]
fn the_bulk_execution_equals_the_judge_function_cell_by_cell() {
    let m = model();
    m.check().unwrap();
    let t = toks(9);
    let tensors = run_input(&m, &Input::Tokens(t.clone()), &mut |_, _, v| v).unwrap();
    let shapes = m.program.shapes_for(t.len()).unwrap();
    assert_eq!(shapes[9], (HEADS * 9, 9));
    assert_eq!(shapes[12], (9, HEADS * HD));
    assert_eq!(shapes[11], (KV * HD, 9));
    for k in 0..m.program.ops.len() {
        assert_eq!(tensors[k].len(), shapes[k].0 * shapes[k].1);
        for cell in 0..tensors[k].len() {
            assert_eq!(reference_cell(&m, &t, &tensors, k, cell).unwrap(), tensors[k][cell], "op {k} cell {cell}");
        }
    }
    // the attention rows are distributions and causal for every head
    for r in 0..HEADS * 9 {
        let (tok, row) = (r % 9, &tensors[10][r * 9..(r + 1) * 9]);
        assert!(row[tok + 1..].iter().all(|v| *v == 0));
        assert!(row[..=tok].iter().map(|v| *v as i64).sum::<i64>() > 32000);
    }
    assert!(tensors[14].iter().any(|v| v.abs() > 500));
    assert_eq!(shapes[15], (1, D));
    assert_eq!(shapes[17], (1, VOCAB));
    assert_eq!(shapes[18], (1, VOCAB));
    assert_eq!(tensors[15], tensors[14][8 * D..9 * D].to_vec());
}

#[test]
fn a_cheater_at_any_operation_of_a_multi_head_model_loses() {
    let m = model();
    let t = toks(7);
    let honest = run_input(&m, &Input::Tokens(t.clone()), &mut |_, _, v| v).unwrap();
    let c = Ctx::for_tokens(m.program.clone(), m.weights_root(), t.clone()).unwrap();
    let shapes = m.program.shapes_for(t.len()).unwrap();
    for k in 0..m.program.ops.len() {
        let cell = (k * 131 + 17) % (shapes[k].0 * shapes[k].1);
        let cheat = run_input(&m, &Input::Tokens(t.clone()), &mut |kk, cc, v| if kk == k && cc == cell { if v >= 32766 { v - 1 } else { v + 1 } } else { v }).unwrap();
        assert_ne!(cheat[k][cell], honest[k][cell]);
        let (h, ch) = (Prover::with_tokens(&m, honest.clone(), t.clone()), Prover::with_tokens(&m, cheat, t.clone()));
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

#[test]
fn badly_shaped_attention_programs_are_refused() {
    let m = model();
    let mut p = m.program.clone();
    p.ops[9] = Op::Scores { q: 7, k: 8, heads: 3, kv_heads: 2, hd: HD as u32, m: 900, s: 20 };
    assert!(p.shapes_for(5).is_err(), "heads not a multiple of kv_heads");
    let mut p = m.program.clone();
    p.ops[12] = Op::Context { p: 10, vt: 4, heads: HEADS as u32, kv_heads: KV as u32, hd: HD as u32, m: 16000, s: 15 };
    assert!(p.shapes_for(5).is_err(), "values not transposed");
    let mut p = m.program.clone();
    p.ops[0] = Op::EmbedT { table: 2, cols: 7 };
    assert!(p.shapes_for(5).is_err(), "table does not hold whole rows");
    assert!(run_input(&m, &Input::Tokens(vec![VOCAB as u32]), &mut |_, _, v| v).is_err(), "token outside the vocabulary");
}

#[test]
fn a_genesis_file_lists_models_and_its_hash_covers_them() {
    use vearl_core::chain::devnet_genesis;
    use vearl_core::genesis::{genesis_to_json, parse_genesis};
    use vearl_core::inferjob::ModelGenesis;
    use vearl_core::net::genesis_hash;
    let m = model();
    let plain = devnet_genesis();
    let mut with = devnet_genesis();
    with.models = vec![ModelGenesis { program: m.program.clone(), weights_root: m.weights_root() }];
    assert_ne!(genesis_hash(&plain), genesis_hash(&with));
    let (_, back) = parse_genesis(&genesis_to_json("t", &with)).unwrap();
    assert_eq!(back.models, with.models);
    assert_eq!(genesis_hash(&back), genesis_hash(&with));
    // no models: the file has no "models" key and the hash is the one of before
    assert!(!genesis_to_json("t", &plain).contains("models"));
    let chain = vearl_core::chain::Chain::from_config(&with);
    assert!(chain.state.models.contains_key(&m.id()));
}

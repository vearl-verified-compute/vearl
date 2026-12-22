//! Fuzz of the INFERENCE state machine (docs/24): the transactions of real life cycles (honest generation, a cheater found by the dispute,
//! a wrong token judged on the logits) are mutated byte by byte, re-signed with a valid key and applied to every state the life cycle went
//! through. Two properties: NO panic (a forged transaction must never crash a node), and CONSERVATION of the money
//! (balances + escrows + bonds + burned == genesis + emission) whatever is accepted.
use bincode::Options;
use ed25519_dalek::SigningKey;
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;
use vearl_core::chain::*;
use vearl_core::crypto::*;
use vearl_core::infer::*;
use vearl_core::inferjob::*;
use vearl_core::state::*;
use vearl_core::types::*;
use vearl_core::work::*;

#[path = "support/infer_lm.rs"]
mod lm;
use lm::*;

const P: WorkParams = WorkParams::TESTNET;
const CLIENT: u8 = 10;
const MINER: u8 = 12;
const WORKERS: [u8; 4] = [20, 21, 22, 23];

fn key(seed: u8) -> SigningKey {
    SigningKey::from_bytes(&[seed; 32])
}
fn pk(seed: u8) -> PubKey {
    pubkey(&key(seed))
}
fn who(p: &PubKey) -> u8 {
    WORKERS.iter().copied().find(|s| pk(*s) == *p).unwrap()
}

/// A chain that records, before each transaction it applies, the state it applied it to.
struct Rec {
    c: Chain,
    snaps: Vec<(State, u64, u64)>,
    kinds: Vec<InferTx>,
    gs: u64,
}

impl Rec {
    fn new(model: &Model) -> (Rec, Hash) {
        let mut alloc: Vec<(PubKey, u64)> = vec![(pk(CLIENT), 1000 * COIN), (pk(MINER), 1000 * COIN)];
        alloc.extend(WORKERS.iter().map(|s| (pk(*s), 1000 * COIN)));
        let mut c = Chain::genesis(P, &alloc, 1_000, u64::MAX / 64);
        c.state.timing = Timing { challenge_secs: 60, serve_secs: 10 };
        let mid = c.state.register_model(model.program.clone(), model.weights_root()).unwrap();
        let gs = c.genesis_supply;
        (Rec { c, snaps: vec![], kinds: vec![], gs }, mid)
    }
    fn mine(&mut self, txs: Vec<SignedTx>) {
        let t = self.c.tip_ts() + BLOCK_TIME;
        let out = self.c.mine(&key(MINER), WorkClass::Native, None, txs, t).unwrap();
        self.c.validate_and_apply(out.block).unwrap();
    }
    fn send(&mut self, who: u8, m: InferTx) {
        self.snaps.push((self.c.state.clone(), self.c.height(), self.c.tip_ts()));
        self.kinds.push(m.clone());
        let tx = make_tx(&self.c, &key(who), 0, TxKind::Infer(m));
        self.mine(vec![tx]);
    }
    fn advance(&mut self, n: usize) {
        for _ in 0..n {
            self.mine(vec![]);
        }
    }
    fn status(&self, id: &JobId) -> InferStatus {
        self.c.state.infer[id].status.clone()
    }
}

/// One generation job: `cheat` = None for an honest pair, Some((step, op)) for a cheater, `lie` = a wrong token at that step.
fn lifecycle(name: &'static str, cheat: Option<(usize, usize)>, lie: Option<usize>) -> (&'static str, Rec) {
    lifecycle_of(model(), name, cheat, lie)
}

/// The same with the program of version 2 (docs/28): its dispute has other phases and moves.
fn lifecycle_v2(name: &'static str, cheat: Option<(usize, usize)>, lie: Option<usize>) -> (&'static str, Rec) {
    let m = model();
    lifecycle_of(Model::new(m.program.fused().unwrap(), m.mats, m.tables), name, cheat, lie)
}

fn lifecycle_of(model: Model, name: &'static str, cheat: Option<(usize, usize)>, lie: Option<usize>) -> (&'static str, Rec) {
    let (mut r, mid) = Rec::new(&model);
    let weights = Arc::new(model.weights_tree());
    let model = Arc::new(model);
    let prompt = toks(5);
    for w in WORKERS {
        r.send(w, InferTx::Hold { model: mid, bond: 5 * COIN });
    }
    let nonce = r.c.state.nonce(&pk(CLIENT));
    let id = infer_gen_id(&pk(CLIENT), nonce, &mid, &prompt, 4, None, 2);
    let deadline = r.c.height() + 400;
    r.send(CLIENT, InferTx::SubmitGen { model: mid, tokens: prompt.clone(), new: 4, eos: None, k: 2, escrow: 3 * COIN, deadline });
    r.advance(3);
    r.send(MINER, InferTx::Draw { job: id });
    let InferStatus::Committing { drawn, .. } = r.status(&id) else { panic!("not drawn") };
    let ph = Prover::generate(model.clone(), weights.clone(), prompt.clone(), 4, None, None).unwrap();
    let mut pb = Prover::generate(model.clone(), weights.clone(), prompt.clone(), 4, None, cheat).unwrap();
    if let Some(s) = lie {
        let truth = pb.claim().unwrap().tokens[s];
        pb.lie_about_token(s, (truth + 1) % VOCAB as u32);
    }
    let roots = [(drawn[0], ph.root()), (drawn[1], pb.root())];
    for (w, root) in roots {
        r.send(who(&w), InferTx::Commit { job: id, c: commitment(&root, &[who(&w); 32]) });
    }
    for (w, root) in roots {
        r.send(who(&w), InferTx::Reveal { job: id, root, salt: [who(&w); 32] });
    }
    for _ in 0..400 {
        let duel = match r.status(&id) {
            InferStatus::Disputing { duel, .. } => duel,
            InferStatus::Agreed { challenge: Some(d), .. } => d,
            _ => break,
        };
        let mut moved = false;
        for (w, pr) in [(drawn[0], &ph), (drawn[1], &pb)] {
            let party = if duel.a.contains(&w) {
                Party::A
            } else if duel.b.contains(&w) {
                Party::B
            } else {
                continue;
            };
            if let Some(mv) = pr.next_move(&duel.dispute, party) {
                r.send(who(&w), InferTx::Move { job: id, mv });
                moved = true;
                break;
            }
        }
        assert!(moved, "nobody can move");
    }
    r.advance(40);
    r.kinds.push(InferTx::Close { job: id });
    r.send(MINER, InferTx::Settle { job: id });
    r.send(WORKERS[0], InferTx::Unhold { amount: 1 });
    // seeds that the cycle never sends
    r.kinds.push(InferTx::Submit { model: mid, tokens: prompt.clone(), k: 2, escrow: 3 * COIN, deadline: 500 });
    r.kinds.push(InferTx::Challenge { job: id, root: ph.root() });
    r.kinds.push(InferTx::SettleGen { job: id, claim: ph.claim().unwrap().clone() });
    (name, r)
}

// ---------------- mutations ----------------

fn mutate(bytes: &mut Vec<u8>, rng: &mut StdRng) {
    if bytes.is_empty() {
        return;
    }
    for _ in 0..rng.gen_range(1..=3) {
        let len = bytes.len();
        if len == 0 {
            return;
        }
        match rng.gen_range(0..8) {
            0 => bytes[rng.gen_range(0..len)] ^= 1 << rng.gen_range(0..8),
            1 => bytes[rng.gen_range(0..len)] = rng.gen(),
            2 => {
                // 8 bytes at 0xFF: gigantic lengths / indices / amounts
                let p = rng.gen_range(0..len);
                for b in bytes.iter_mut().skip(p).take(8) {
                    *b = 0xFF;
                }
            }
            3 => {
                let p = rng.gen_range(0..len);
                for b in bytes.iter_mut().skip(p).take(8) {
                    *b = 0;
                }
            }
            4 => bytes.truncate(rng.gen_range(0..len)),
            5 => {
                let extra: Vec<u8> = (0..rng.gen_range(1..40)).map(|_| rng.gen()).collect();
                bytes.extend(extra);
            }
            6 if len > 70 => {
                // swap of two 32-byte windows (identifiers, roots)
                let (p, q) = (rng.gen_range(0..len - 32), rng.gen_range(0..len - 32));
                for k in 0..32 {
                    bytes.swap(p + k, q + k);
                }
            }
            _ => {
                let p = rng.gen_range(0..len);
                bytes[p] = bytes[p].wrapping_add(rng.gen_range(1..=3));
            }
        }
    }
}

struct Stats {
    tried: usize,
    decoded: usize,
    applied: usize,
    panics: Vec<String>,
    broken: Vec<String>,
}

fn fuzz(name: &str, rec: &Rec, per_pair: usize, seed: u64, st: &mut Stats) {
    let mut rng = StdRng::seed_from_u64(seed);
    let codec = bincode::options().with_fixint_encoding().with_limit(4 << 20);
    let signers = [CLIENT, MINER, WORKERS[0], WORKERS[1], WORKERS[2], WORKERS[3]];
    for (state, height, ts) in &rec.snaps {
        for kind in &rec.kinds {
            let orig = bincode::serialize(&TxKind::Infer(kind.clone())).unwrap();
            for m in 0..per_pair {
                let mut bytes = orig.clone();
                if m > 0 {
                    mutate(&mut bytes, &mut rng);
                }
                st.tried += 1;
                let Ok(k) = codec.deserialize::<TxKind>(&bytes) else { continue };
                st.decoded += 1;
                let who = signers[rng.gen_range(0..signers.len())];
                let from = pk(who);
                let t = SignedTx::new(Tx { from, nonce: state.nonce(&from), fee: if rng.gen_bool(0.9) { 0 } else { rng.gen_range(0..1000) }, kind: k.clone() }, &key(who));
                let mut s2 = state.clone();
                let miner = pk(MINER);
                match catch_unwind(AssertUnwindSafe(|| s2.apply_tx(&t, height + 1, ts + BLOCK_TIME, &miner, &P))) {
                    Err(_) => st.panics.push(format!("[{name}] PANIC on {:?}", format!("{k:?}").chars().take(300).collect::<String>())),
                    Ok(Ok(())) => {
                        st.applied += 1;
                        if s2.total_value() + s2.burned != rec.gs + s2.minted {
                            st.broken.push(format!("[{name}] CONSERVATION broken by {:?}", format!("{k:?}").chars().take(300).collect::<String>()));
                        }
                    }
                    Ok(Err(_)) => {}
                }
            }
        }
    }
}

#[test]
fn mutated_inference_transactions_never_panic_and_never_break_conservation() {
    check(&[lifecycle("honest", None, None), lifecycle("cheater step 2", Some((2, 9)), None), lifecycle("wrong token", None, Some(2))], 0);
}

#[test]
fn mutated_transactions_of_version_2_never_panic_and_never_break_conservation() {
    check(&[lifecycle_v2("v2 wrong attention cell", Some((2, 9)), None), lifecycle_v2("v2 wrong logits", Some((1, 14)), None), lifecycle_v2("v2 wrong token", None, Some(2))], 100);
}

fn check(fams: &[(&'static str, Rec)], seed_base: u64) {
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        if std::thread::current().name().map_or(false, |n| n.contains("mutated")) && std::env::var("FUZZ_VERBOSE").is_err() {
            return;
        }
        default_hook(info);
    }));
    let per_pair: usize = std::env::var("FUZZ_ITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(40);
    let seed0: u64 = std::env::var("FUZZ_SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let mut st = Stats { tried: 0, decoded: 0, applied: 0, panics: vec![], broken: vec![] };
    for (i, (name, rec)) in fams.iter().enumerate() {
        fuzz(name, rec, per_pair, 5000 + seed_base + i as u64 + seed0, &mut st);
    }
    println!("fuzz: {} mutants, {} decoded, {} accepted (including the originals), {} panics, {} conservation violations", st.tried, st.decoded, st.applied, st.panics.len(), st.broken.len());
    for p in st.panics.iter().take(5).chain(st.broken.iter().take(5)) {
        println!("{p}");
    }
    assert!(st.panics.is_empty(), "{} panics: {:?}", st.panics.len(), st.panics.iter().take(3).collect::<Vec<_>>());
    assert!(st.broken.is_empty(), "{:?}", st.broken.iter().take(3).collect::<Vec<_>>());
    assert!(st.decoded > st.tried / 10, "too few decodable mutants for the test to be significant");
    assert!(st.applied > 30, "too few accepted transactions: the fuzz does not reach the deep logic");
}

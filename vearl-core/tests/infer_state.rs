//! Large-model jobs on the chain (docs/24): holders, k blind executions with commit-reveal, agreement, disputes, public challenge, payment
//! only after the window, and the supply invariant at every step.
use ed25519_dalek::SigningKey;
use vearl_core::chain::*;
use vearl_core::crypto::*;
use vearl_core::infer::*;
use vearl_core::inferjob::*;
use vearl_core::state::*;
use vearl_core::types::*;
use vearl_core::work::*;

#[path = "support/infer_model.rs"]
mod support;
use support::*;

const P: WorkParams = WorkParams::TESTNET;
const CLIENT: u8 = 10;
const MINER: u8 = 12;
const WORKERS: [u8; 5] = [20, 21, 22, 23, 24];

fn key(seed: u8) -> SigningKey {
    SigningKey::from_bytes(&[seed; 32])
}

fn pk(seed: u8) -> PubKey {
    pubkey(&key(seed))
}

fn who(p: &PubKey) -> u8 {
    [CLIENT, MINER].iter().chain(WORKERS.iter()).copied().find(|s| pk(*s) == *p).unwrap()
}

struct Net {
    c: Chain,
    model: std::rc::Rc<Model>,
    mid: Hash,
}

fn net() -> Net {
    let mut alloc: Vec<(PubKey, u64)> = vec![(pk(CLIENT), 1000 * COIN), (pk(MINER), 1000 * COIN)];
    alloc.extend(WORKERS.iter().map(|s| (pk(*s), 1000 * COIN)));
    let mut c = Chain::genesis(P, &alloc, 1_000, u64::MAX / 64);
    c.state.timing = Timing { challenge_secs: 60, serve_secs: 10 };
    let model = token_model();
    let mid = c.state.register_model(model.program.clone(), model.weights_root()).unwrap();
    Net { c, model: std::rc::Rc::new(model), mid }
}

fn mine(c: &mut Chain, txs: Vec<SignedTx>) -> Result<(), String> {
    let t = c.tip_ts() + BLOCK_TIME;
    let out = c.mine(&key(MINER), WorkClass::Native, None, txs, t)?;
    c.validate_and_apply(out.block)
}

fn send(c: &mut Chain, who: u8, m: InferTx) -> Result<(), String> {
    let tx = make_tx(c, &key(who), 0, TxKind::Infer(m));
    mine(c, vec![tx])
}

fn advance(c: &mut Chain, blocks: usize) {
    for _ in 0..blocks {
        mine(c, vec![]).unwrap();
    }
    assert!(c.check_supply_invariant());
}

/// Enough blocks for every window of the tests to be over (blocks AND seconds).
fn long_wait(c: &mut Chain) {
    advance(c, 40);
}

fn status(n: &Net, id: &JobId) -> InferStatus {
    n.c.state.infer[id].status.clone()
}

fn job_id(n: &Net, nonce: u64, toks: &[u32], k: u8) -> JobId {
    infer_id(&pk(CLIENT), nonce, &n.mid, toks, k)
}

/// Every worker holds the model with 5 VRL of bond; one job of 3 VRL, tokens `toks`, k executions; drawn.
fn start(n: &mut Net, toks: &[u32], k: u8) -> (JobId, Vec<PubKey>) {
    for w in WORKERS {
        send(&mut n.c, w, InferTx::Hold { model: n.mid, bond: 5 * COIN }).unwrap();
    }
    let nonce = n.c.state.nonce(&pk(CLIENT));
    let id = job_id(n, nonce, toks, k);
    let deadline = n.c.height() + 400;
    send(&mut n.c, CLIENT, InferTx::Submit { model: n.mid, tokens: toks.to_vec(), k, escrow: 3 * COIN, deadline }).unwrap();
    // too early: the seed block does not exist yet
    assert!(send(&mut n.c, MINER, InferTx::Draw { job: id }).is_err());
    advance(&mut n.c, 3);
    send(&mut n.c, MINER, InferTx::Draw { job: id }).unwrap();
    let InferStatus::Committing { drawn, .. } = status(n, &id) else { panic!("not drawn") };
    assert_eq!(drawn.len(), k as usize);
    assert!(n.c.check_supply_invariant());
    (id, drawn)
}

fn honest(n: &Net, toks: &[u32]) -> Vec<Vec<i16>> {
    run_input(&n.model, &Input::Tokens(toks.to_vec()), &mut |_, _, v| v).unwrap()
}

fn cheating(n: &Net, toks: &[u32], op: usize) -> Vec<Vec<i16>> {
    let sh = n.model.program.shapes_for(toks.len()).unwrap();
    let cell = (op * 131 + 17) % (sh[op].0 * sh[op].1);
    run_input(&n.model, &Input::Tokens(toks.to_vec()), &mut |k, c, v| if k == op && c == cell { bump(v) } else { v }).unwrap()
}

/// Every drawn worker commits then reveals the root of the trace given for it.
fn commit_reveal(n: &mut Net, id: &JobId, roots: &[(PubKey, Hash)]) {
    for (w, r) in roots {
        send(&mut n.c, who(w), InferTx::Commit { job: *id, c: commitment(r, &[who(w); 32]) }).unwrap();
    }
    assert!(matches!(status(n, id), InferStatus::Revealing { .. }));
    for (w, r) in roots {
        send(&mut n.c, who(w), InferTx::Reveal { job: *id, root: *r, salt: [who(w); 32] }).unwrap();
    }
}

/// Plays the dispute running on the job until it is over, each party answering from its own trace.
fn play_duel(n: &mut Net, id: &JobId, provers: &[(PubKey, &Prover)]) {
    for _ in 0..300 {
        let duel = match status(n, id) {
            InferStatus::Disputing { duel, .. } => duel,
            InferStatus::Agreed { challenge: Some(d), .. } => d,
            _ => return,
        };
        let mut moved = false;
        for (w, pr) in provers {
            let party = if duel.a.contains(w) {
                Party::A
            } else if duel.b.contains(w) {
                Party::B
            } else {
                continue;
            };
            if let Some(mv) = pr.next_move(&duel.dispute, party) {
                send(&mut n.c, who(w), InferTx::Move { job: *id, mv }).unwrap();
                moved = true;
                break;
            }
        }
        assert!(moved, "nobody can move");
    }
    panic!("the dispute does not end");
}

#[test]
fn k_honest_executions_agree_and_are_paid_only_after_the_window() {
    let mut n = net();
    let mm = n.model.clone();
    let toks = tokens(20, 5);
    let (id, drawn) = start(&mut n, &toks, 2);
    let root = Trace::new(honest(&n, &toks)).root();
    let before: Vec<u64> = drawn.iter().map(|w| n.c.state.balance(w)).collect();
    // a worker that was not drawn cannot commit; a wrong reveal is refused
    let other = WORKERS.iter().copied().find(|s| !drawn.contains(&pk(*s))).unwrap();
    assert!(send(&mut n.c, other, InferTx::Commit { job: id, c: [1; 32] }).is_err());
    let roots: Vec<(PubKey, Hash)> = drawn.iter().map(|w| (*w, root)).collect();
    for (w, r) in &roots {
        send(&mut n.c, who(w), InferTx::Commit { job: id, c: commitment(r, &[who(w); 32]) }).unwrap();
    }
    assert!(send(&mut n.c, who(&drawn[0]), InferTx::Reveal { job: id, root, salt: [99; 32] }).is_err(), "wrong salt");
    for (w, r) in &roots {
        send(&mut n.c, who(w), InferTx::Reveal { job: id, root: *r, salt: [who(w); 32] }).unwrap();
    }
    assert!(matches!(status(&n, &id), InferStatus::Agreed { .. }));
    // agreed but not paid: the window is open
    assert!(send(&mut n.c, MINER, InferTx::Settle { job: id }).is_err());
    assert_eq!(drawn.iter().map(|w| n.c.state.balance(w)).collect::<Vec<_>>(), before);
    long_wait(&mut n.c);
    send(&mut n.c, MINER, InferTx::Settle { job: id }).unwrap();
    assert!(matches!(status(&n, &id), InferStatus::Settled { .. }));
    let net_escrow = 3 * COIN - bps(3 * COIN, BURN_BPS);
    let paid: u64 = drawn.iter().map(|w| n.c.state.balance(w)).sum::<u64>() - before.iter().sum::<u64>();
    assert_eq!(paid, net_escrow, "the whole net escrow is shared");
    // the stakes are back in the free bond
    for w in &drawn {
        assert_eq!(n.c.state.holders[w].bond, 5 * COIN);
    }
    assert!(n.c.check_supply_invariant());
    // the other executor's settlement arrives late: accepted, and nothing moves (settled once)
    let after: Vec<u64> = drawn.iter().map(|w| n.c.state.balance(w)).collect();
    send(&mut n.c, who(&drawn[0]), InferTx::Settle { job: id }).unwrap();
    send(&mut n.c, MINER, InferTx::Draw { job: id }).unwrap();
    send(&mut n.c, MINER, InferTx::Close { job: id }).unwrap();
    assert_eq!(drawn.iter().map(|w| n.c.state.balance(w)).collect::<Vec<_>>(), after);
    assert!(matches!(status(&n, &id), InferStatus::Settled { .. }) && n.c.check_supply_invariant());
}

#[test]
fn a_cheating_executor_is_found_by_the_dispute_and_loses_its_stake() {
    for op in [0usize, 4, 9] {
        let mut n = net();
        let mm = n.model.clone();
        let toks = tokens(20, 6);
        let (id, drawn) = start(&mut n, &toks, 2);
        let (good, bad) = (drawn[0], drawn[1]);
        let (th, tc) = (honest(&n, &toks), cheating(&n, &toks, op));
        let (ph, pc) = (Prover::with_tokens(&mm, th, toks.clone()), Prover::with_tokens(&mm, tc, toks.clone()));
        commit_reveal(&mut n, &id, &[(good, ph.trace.root()), (bad, pc.trace.root())]);
        assert!(matches!(status(&n, &id), InferStatus::Disputing { .. }), "op {op}");
        play_duel(&mut n, &id, &[(good, &ph), (bad, &pc)]);
        let InferStatus::Agreed { workers, root, .. } = status(&n, &id) else { panic!("op {op}: {:?}", status(&n, &id)) };
        assert_eq!((workers.clone(), root), (vec![good], ph.trace.root()));
        assert!(!n.c.state.infer[&id].locked.contains_key(&bad), "the cheater's stake was taken");
        let stake = n.c.state.infer[&id].stake;
        assert_eq!(n.c.state.infer[&id].pot, stake);
        long_wait(&mut n.c);
        let (b_good, burned) = (n.c.state.balance(&good), n.c.state.burned);
        send(&mut n.c, MINER, InferTx::Settle { job: id }).unwrap();
        let net_escrow = 3 * COIN - bps(3 * COIN, BURN_BPS);
        assert_eq!(n.c.state.balance(&good) - b_good, net_escrow + stake / 2, "the winner gets the escrow and half of the cheater's stake");
        assert_eq!(n.c.state.burned - burned, stake - stake / 2, "the other half is burned");
        assert_eq!(n.c.state.holders[&bad].bond, 5 * COIN - stake);
        assert_eq!(n.c.state.holders[&good].bond, 5 * COIN);
        assert!(n.c.check_supply_invariant(), "op {op}");
    }
}

#[test]
fn a_silent_executor_loses_its_stake_and_the_job_is_drawn_again_without_it() {
    let mut n = net();
    let mm = n.model.clone();
    let toks = tokens(12, 7);
    let (id, drawn) = start(&mut n, &toks, 2);
    let root = Trace::new(honest(&n, &toks)).root();
    let (talks, silent) = (drawn[0], drawn[1]);
    send(&mut n.c, who(&talks), InferTx::Commit { job: id, c: commitment(&root, &[who(&talks); 32]) }).unwrap();
    send(&mut n.c, MINER, InferTx::Close { job: id }).unwrap(); // nothing is overdue yet: no effect
    assert!(matches!(status(&n, &id), InferStatus::Committing { .. }));
    long_wait(&mut n.c);
    // the late commit is refused, then anybody closes the phase
    assert!(send(&mut n.c, who(&silent), InferTx::Commit { job: id, c: [2; 32] }).is_err());
    send(&mut n.c, MINER, InferTx::Close { job: id }).unwrap();
    let j = &n.c.state.infer[&id];
    assert!(matches!(j.status, InferStatus::Drawing { tries: 1, .. }), "{:?}", j.status);
    assert!(j.excluded.contains(&silent));
    assert!(j.locked.is_empty(), "the other stakes were given back");
    assert_eq!(n.c.state.holders[&talks].bond, 5 * COIN);
    assert_eq!(n.c.state.holders[&silent].bond, 5 * COIN - j.stake);
    assert!(n.c.check_supply_invariant());
    advance(&mut n.c, 3);
    send(&mut n.c, MINER, InferTx::Draw { job: id }).unwrap();
    let InferStatus::Committing { drawn, .. } = status(&n, &id) else { panic!() };
    assert!(!drawn.contains(&silent));
}

#[test]
fn colluding_executors_are_caught_by_a_public_challenge() {
    let mut n = net();
    let mm = n.model.clone();
    let toks = tokens(20, 8);
    let (id, drawn) = start(&mut n, &toks, 2);
    let (th, tc) = (honest(&n, &toks), cheating(&n, &toks, 5));
    let (ph, pc) = (Prover::with_tokens(&mm, th, toks.clone()), Prover::with_tokens(&mm, tc, toks.clone()));
    // both drawn executors publish the SAME wrong trace: nothing disagrees
    commit_reveal(&mut n, &id, &[(drawn[0], pc.trace.root()), (drawn[1], pc.trace.root())]);
    let InferStatus::Agreed { root, .. } = status(&n, &id) else { panic!() };
    assert_eq!(root, pc.trace.root());
    // a watcher that recomputed the job challenges during the window; an executor or a stranger without bond cannot
    let watcher = WORKERS.iter().copied().find(|s| !drawn.contains(&pk(*s))).unwrap();
    assert!(send(&mut n.c, who(&drawn[0]), InferTx::Challenge { job: id, root: ph.trace.root() }).is_err());
    assert!(send(&mut n.c, CLIENT, InferTx::Challenge { job: id, root: ph.trace.root() }).is_err());
    assert!(send(&mut n.c, watcher, InferTx::Challenge { job: id, root: root }).is_err(), "that is the agreed root");
    send(&mut n.c, watcher, InferTx::Challenge { job: id, root: ph.trace.root() }).unwrap();
    assert!(send(&mut n.c, MINER, InferTx::Settle { job: id }).is_err(), "no settlement during a challenge");
    play_duel(&mut n, &id, &[(drawn[0], &pc), (drawn[1], &pc), (pk(watcher), &ph)]);
    let InferStatus::Agreed { workers, root, challenge, .. } = status(&n, &id) else { panic!("{:?}", status(&n, &id)) };
    assert!(challenge.is_none());
    assert_eq!((workers, root), (vec![pk(watcher)], ph.trace.root()), "the watcher is the executor of record");
    let stake = n.c.state.infer[&id].stake;
    assert_eq!(n.c.state.infer[&id].pot, 2 * stake, "both colluders lost their stake");
    long_wait(&mut n.c);
    let b = n.c.state.balance(&pk(watcher));
    send(&mut n.c, MINER, InferTx::Settle { job: id }).unwrap();
    let net_escrow = 3 * COIN - bps(3 * COIN, BURN_BPS);
    assert_eq!(n.c.state.balance(&pk(watcher)) - b, net_escrow + stake);
    assert!(n.c.check_supply_invariant());
}

#[test]
fn a_wrong_challenge_costs_the_challenger_its_stake_and_the_result_stands() {
    let mut n = net();
    let mm = n.model.clone();
    let toks = tokens(20, 9);
    let (id, drawn) = start(&mut n, &toks, 2);
    let (th, tc) = (honest(&n, &toks), cheating(&n, &toks, 3));
    let (ph, pc) = (Prover::with_tokens(&mm, th, toks.clone()), Prover::with_tokens(&mm, tc, toks.clone()));
    commit_reveal(&mut n, &id, &[(drawn[0], ph.trace.root()), (drawn[1], ph.trace.root())]);
    let watcher = WORKERS.iter().copied().find(|s| !drawn.contains(&pk(*s))).unwrap();
    send(&mut n.c, watcher, InferTx::Challenge { job: id, root: pc.trace.root() }).unwrap();
    play_duel(&mut n, &id, &[(drawn[0], &ph), (drawn[1], &ph), (pk(watcher), &pc)]);
    let InferStatus::Agreed { workers, root, challenge: None, .. } = status(&n, &id) else { panic!("{:?}", status(&n, &id)) };
    assert_eq!((workers.len(), root), (2, ph.trace.root()));
    let stake = n.c.state.infer[&id].stake;
    assert_eq!(n.c.state.holders[&pk(watcher)].bond, 5 * COIN - stake);
    long_wait(&mut n.c);
    send(&mut n.c, MINER, InferTx::Settle { job: id }).unwrap();
    assert!(n.c.check_supply_invariant());
    // the two honest executors share the escrow and half of the challenger's stake
    let net_escrow = 3 * COIN - bps(3 * COIN, BURN_BPS);
    let balance = |w: &PubKey| n.c.state.balance(w);
    let paid = balance(&drawn[0]) + balance(&drawn[1]) - 2 * (1000 * COIN - 5 * COIN);
    assert_eq!(paid, net_escrow + stake / 2, "the escrow and half of the challenger's stake");
}

#[test]
fn lost_challenges_do_not_hold_a_result_back_for_ever() {
    let mut n = net();
    let mm = n.model.clone();
    let toks = tokens(20, 9);
    let (id, drawn) = start(&mut n, &toks, 2);
    let (th, tc) = (honest(&n, &toks), cheating(&n, &toks, 3));
    let (ph, pc) = (Prover::with_tokens(&mm, th, toks.clone()), Prover::with_tokens(&mm, tc, toks.clone()));
    commit_reveal(&mut n, &id, &[(drawn[0], ph.trace.root()), (drawn[1], ph.trace.root())]);
    let watchers: Vec<u8> = WORKERS.iter().copied().filter(|s| !drawn.contains(&pk(*s))).collect();
    assert_eq!(watchers.len(), 3);
    let InferStatus::Agreed { at, .. } = status(&n, &id) else { panic!() };
    let start = n.c.height();
    for w in &watchers {
        // every one is heard while the window is open, none opens it again
        send(&mut n.c, *w, InferTx::Challenge { job: id, root: pc.trace.root() }).unwrap();
        if !matches!(status(&n, &id), InferStatus::Agreed { challenge: Some(_), .. }) {
            assert!(n.c.height() > start + CHALLENGE_WINDOW, "refused only once the window is over");
            assert_eq!(n.c.state.holders[&pk(*w)].bond, 5 * COIN, "no effect: its bond is not taken");
            continue;
        }
        play_duel(&mut n, &id, &[(drawn[0], &ph), (drawn[1], &ph), (pk(*w), &pc)]);
        let InferStatus::Agreed { at: now, root, challenge: None, .. } = status(&n, &id) else { panic!("{:?}", status(&n, &id)) };
        assert_eq!((now, root), (at, ph.trace.root()), "a lost challenge: the result stands and its window does not start again");
    }
    long_wait(&mut n.c);
    send(&mut n.c, MINER, InferTx::Settle { job: id }).unwrap();
    assert!(matches!(status(&n, &id), InferStatus::Settled { .. }));
    assert!(n.c.check_supply_invariant());
}

#[test]
fn three_executions_one_of_them_wrong_the_two_right_ones_win() {
    let mut n = net();
    let mm = n.model.clone();
    let toks = tokens(20, 10);
    let (id, drawn) = start(&mut n, &toks, 3);
    let (th, tc) = (honest(&n, &toks), cheating(&n, &toks, 7));
    let (ph, pc) = (Prover::with_tokens(&mm, th, toks.clone()), Prover::with_tokens(&mm, tc, toks.clone()));
    commit_reveal(&mut n, &id, &[(drawn[0], ph.trace.root()), (drawn[1], pc.trace.root()), (drawn[2], ph.trace.root())]);
    play_duel(&mut n, &id, &[(drawn[0], &ph), (drawn[1], &pc), (drawn[2], &ph)]);
    let InferStatus::Agreed { mut workers, root, .. } = status(&n, &id) else { panic!("{:?}", status(&n, &id)) };
    workers.sort();
    let mut want = vec![drawn[0], drawn[2]];
    want.sort();
    assert_eq!((workers, root), (want, ph.trace.root()));
    long_wait(&mut n.c);
    send(&mut n.c, MINER, InferTx::Settle { job: id }).unwrap();
    assert!(n.c.check_supply_invariant());
}

#[test]
fn a_dispute_whose_party_goes_silent_is_lost_by_that_party() {
    let mut n = net();
    let mm = n.model.clone();
    let toks = tokens(20, 11);
    let (id, drawn) = start(&mut n, &toks, 2);
    let (th, tc) = (honest(&n, &toks), cheating(&n, &toks, 2));
    let (ph, pc) = (Prover::with_tokens(&mm, th, toks.clone()), Prover::with_tokens(&mm, tc, toks.clone()));
    commit_reveal(&mut n, &id, &[(drawn[0], ph.trace.root()), (drawn[1], pc.trace.root())]);
    // only the cheater moves, then nobody: the honest one answers nothing and loses by timeout... the awaited party is the honest one
    let InferStatus::Disputing { duel, .. } = status(&n, &id) else { panic!() };
    let party = if duel.a.contains(&drawn[1]) { Party::A } else { Party::B };
    let mv = pc.next_move(&duel.dispute, party).unwrap();
    send(&mut n.c, who(&drawn[1]), InferTx::Move { job: id, mv }).unwrap();
    send(&mut n.c, MINER, InferTx::Close { job: id }).unwrap(); // not overdue yet: no effect
    assert!(matches!(status(&n, &id), InferStatus::Disputing { .. }));
    advance(&mut n.c, 12); // the answers may be kept out of a few blocks by a cheater that mines: no side loses for that
    send(&mut n.c, MINER, InferTx::Close { job: id }).unwrap();
    assert!(matches!(status(&n, &id), InferStatus::Disputing { .. }), "lost after 12 blocks only");
    advance(&mut n.c, vearl_core::inferjob::CLOCK_BLOCKS as usize);
    send(&mut n.c, MINER, InferTx::Close { job: id }).unwrap();
    // the honest executor never answered: it lost, the cheater (who moved) is the survivor
    let InferStatus::Agreed { workers, .. } = status(&n, &id) else { panic!("{:?}", status(&n, &id)) };
    assert_eq!(workers, vec![drawn[1]]);
    assert!(n.c.check_supply_invariant());
}

#[test]
fn bonds_models_and_submissions_are_checked() {
    let mut n = net();
    let mm = n.model.clone();
    assert!(send(&mut n.c, 20, InferTx::Hold { model: [7; 32], bond: COIN }).is_err(), "unknown model");
    assert!(send(&mut n.c, 20, InferTx::Hold { model: n.mid, bond: 0 }).is_err(), "a new holder needs a bond");
    assert!(send(&mut n.c, 20, InferTx::Hold { model: n.mid, bond: COIN / 2 }).is_err(), "no dust holders: a new holder brings at least 1 VRL");
    send(&mut n.c, 20, InferTx::Hold { model: n.mid, bond: 2 * COIN }).unwrap();
    assert!(send(&mut n.c, 20, InferTx::Unhold { amount: 3 * COIN }).is_err());
    send(&mut n.c, 20, InferTx::Unhold { amount: COIN }).unwrap();
    assert_eq!(n.c.state.holders[&pk(20)].bond, COIN);
    let sub = |model, tokens: Vec<u32>, k, escrow| InferTx::Submit { model, tokens, k, escrow, deadline: 10_000 };
    assert!(send(&mut n.c, CLIENT, sub([7; 32], vec![1], 2, COIN)).is_err(), "unknown model");
    assert!(send(&mut n.c, CLIENT, sub(n.mid, vec![], 2, COIN)).is_err(), "no tokens");
    assert!(send(&mut n.c, CLIENT, sub(n.mid, vec![50], 2, COIN)).is_err(), "token outside the vocabulary");
    assert!(send(&mut n.c, CLIENT, sub(n.mid, vec![1; 3000], 2, COIN)).is_err(), "too long");
    assert!(send(&mut n.c, CLIENT, sub(n.mid, vec![1], 1, COIN)).is_err(), "k = 1 proves nothing");
    assert!(send(&mut n.c, CLIENT, sub(n.mid, vec![1], 4, COIN)).is_err());
    assert!(send(&mut n.c, CLIENT, sub(n.mid, vec![1], 2, COIN / 2)).is_err(), "below the floor price");
    // with too few holders, the job waits and then expires: the client is refunded
    let b = n.c.state.balance(&pk(CLIENT));
    let toks = vec![1u32, 2, 3];
    let id = job_id(&n, n.c.state.nonce(&pk(CLIENT)), &toks, 2);
    let deadline = n.c.height() + 6;
    send(&mut n.c, CLIENT, InferTx::Submit { model: n.mid, tokens: toks, k: 2, escrow: 2 * COIN, deadline }).unwrap();
    advance(&mut n.c, 3);
    assert!(send(&mut n.c, MINER, InferTx::Draw { job: id }).is_err(), "not enough holders (and this one's bond is below the stake)");
    send(&mut n.c, MINER, InferTx::Close { job: id }).unwrap(); // not overdue: no effect
    assert!(!matches!(status(&n, &id), InferStatus::Expired));
    advance(&mut n.c, 6);
    send(&mut n.c, MINER, InferTx::Close { job: id }).unwrap();
    assert!(matches!(status(&n, &id), InferStatus::Expired));
    assert_eq!(b - n.c.state.balance(&pk(CLIENT)), bps(2 * COIN, BURN_BPS), "only the burn is lost");
    assert!(n.c.check_supply_invariant());
}

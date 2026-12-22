//! Generation jobs on the chain (docs/24 section 15): one job, many tokens; k blind executions agree on the generation root, a cheater at
//! any step is found by the dispute, a wrong token is judged on the logits, and the price grows with the number of tokens.
use ed25519_dalek::SigningKey;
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
    [CLIENT, MINER].iter().chain(WORKERS.iter()).copied().find(|s| pk(*s) == *p).unwrap()
}

struct Net {
    c: Chain,
    model: Arc<Model>,
    weights: Arc<MerkleTree>,
    mid: Hash,
}

fn net() -> Net {
    let mut alloc: Vec<(PubKey, u64)> = vec![(pk(CLIENT), 1000 * COIN), (pk(MINER), 1000 * COIN)];
    alloc.extend(WORKERS.iter().map(|s| (pk(*s), 1000 * COIN)));
    let mut c = Chain::genesis(P, &alloc, 1_000, u64::MAX / 64);
    c.state.timing = Timing { challenge_secs: 60, serve_secs: 10 };
    let model = model();
    let mid = c.state.register_model(model.program.clone(), model.weights_root()).unwrap();
    let weights = Arc::new(model.weights_tree());
    Net { c, model: Arc::new(model), weights, mid }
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
fn status(n: &Net, id: &JobId) -> InferStatus {
    n.c.state.infer[id].status.clone()
}

fn prover(n: &Net, prompt: &[u32], gen: u32, eos: Option<u32>, cheat: Option<(usize, usize)>) -> Prover {
    Prover::generate(n.model.clone(), n.weights.clone(), prompt.to_vec(), gen, eos, cheat).unwrap()
}

/// Every worker holds the model with 5 VRL of bond; one generation job of 3 VRL; drawn.
fn start(n: &mut Net, prompt: &[u32], gen: u32, eos: Option<u32>, k: u8) -> (JobId, Vec<PubKey>) {
    for w in WORKERS {
        send(&mut n.c, w, InferTx::Hold { model: n.mid, bond: 5 * COIN }).unwrap();
    }
    let nonce = n.c.state.nonce(&pk(CLIENT));
    let id = infer_gen_id(&pk(CLIENT), nonce, &n.mid, prompt, gen, eos, k);
    let deadline = n.c.height() + 400;
    send(&mut n.c, CLIENT, InferTx::SubmitGen { model: n.mid, tokens: prompt.to_vec(), new: gen, eos, k, escrow: 3 * COIN, deadline }).unwrap();
    advance(&mut n.c, 3);
    send(&mut n.c, MINER, InferTx::Draw { job: id }).unwrap();
    let InferStatus::Committing { drawn, .. } = status(n, &id) else { panic!("not drawn") };
    (id, drawn)
}

fn commit_reveal(n: &mut Net, id: &JobId, roots: &[(PubKey, Hash)]) {
    for (w, r) in roots {
        send(&mut n.c, who(w), InferTx::Commit { job: *id, c: commitment(r, &[who(w); 32]) }).unwrap();
    }
    for (w, r) in roots {
        send(&mut n.c, who(w), InferTx::Reveal { job: *id, root: *r, salt: [who(w); 32] }).unwrap();
    }
}

fn play_duel(n: &mut Net, id: &JobId, provers: &[(PubKey, &Prover)]) {
    for _ in 0..400 {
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
fn a_generation_job_is_priced_by_its_steps_and_refused_when_it_cannot_run() {
    let mut n = net();
    let prompt = toks(5);
    let program = n.model.program.clone();
    // the price grows with the number of tokens to generate, and is more than a one-pass job
    let (f1, f8, f30) = (floor_price_gen(&program, 5, 1, 2).unwrap(), floor_price_gen(&program, 5, 8, 2).unwrap(), floor_price_gen(&program, 5, 30, 2).unwrap());
    assert!(f1 >= MIN_ESCROW && f8 >= f1 && f30 >= f8);
    assert_eq!(f1, floor_price(&program, 5, 2).unwrap(), "one step is the one-pass job");
    let sub = |new: u32, eos: Option<u32>, prompt: Vec<u32>, escrow: u64| InferTx::SubmitGen { model: n.mid, tokens: prompt, new, eos, k: 2, escrow, deadline: 500 };
    assert!(send(&mut n.c, CLIENT, sub(0, None, prompt.clone(), 3 * COIN)).is_err(), "nothing to generate");
    assert!(send(&mut n.c, CLIENT, sub(60, None, prompt.clone(), 30 * COIN)).is_err(), "the sequence outgrows what the program can read");
    assert!(send(&mut n.c, CLIENT, sub(4, Some(VOCAB as u32), prompt.clone(), 3 * COIN)).is_err(), "a stop token outside the vocabulary");
    assert!(send(&mut n.c, CLIENT, sub(4, None, vec![VOCAB as u32], 3 * COIN)).is_err(), "a prompt token outside the vocabulary");
    assert!(send(&mut n.c, CLIENT, sub(4, None, prompt.clone(), 1)).is_err(), "escrow below the floor");
    send(&mut n.c, CLIENT, sub(4, None, prompt.clone(), 3 * COIN)).unwrap();
    assert!(n.c.check_supply_invariant());
}

#[test]
fn k_honest_generations_agree_and_are_paid_after_the_window() {
    let mut n = net();
    let prompt = toks(6);
    let (id, drawn) = start(&mut n, &prompt, 6, None, 2);
    let p = prover(&n, &prompt, 6, None, None);
    let before: Vec<u64> = drawn.iter().map(|w| n.c.state.balance(w)).collect();
    commit_reveal(&mut n, &id, &drawn.iter().map(|w| (*w, p.root())).collect::<Vec<_>>());
    let InferStatus::Agreed { root, .. } = status(&n, &id) else { panic!("{:?}", status(&n, &id)) };
    assert_eq!(root, p.root());
    // the client reads the tokens from an executor and checks them against the agreed root
    let claim = p.claim().unwrap();
    assert_eq!(gen_root(claim), root);
    assert_eq!(claim.tokens.len(), 6);
    advance(&mut n.c, 40);
    send(&mut n.c, MINER, InferTx::Settle { job: id }).unwrap();
    let paid: u64 = drawn.iter().map(|w| n.c.state.balance(w)).sum::<u64>() - before.iter().sum::<u64>();
    assert_eq!(paid, 3 * COIN - bps(3 * COIN, BURN_BPS));
    // a finished job keeps no prompt in memory (a flood of cheap jobs must not grow the state for ever), only its length
    assert!(n.c.state.infer[&id].tokens.is_empty());
    assert_eq!(n.c.state.infer[&id].n_tokens, 6);
    assert!(n.c.check_supply_invariant());
}

#[test]
fn a_cheater_at_a_late_step_loses_its_stake_through_the_chain() {
    for (step, op) in [(0usize, 2usize), (2, 9), (3, 17)] {
        let mut n = net();
        let prompt = toks(5);
        let (id, drawn) = start(&mut n, &prompt, 5, None, 2);
        let (good, bad) = (drawn[0], drawn[1]);
        let (ph, pc) = (prover(&n, &prompt, 5, None, None), prover(&n, &prompt, 5, None, Some((step, op))));
        commit_reveal(&mut n, &id, &[(good, ph.root()), (bad, pc.root())]);
        assert!(matches!(status(&n, &id), InferStatus::Disputing { .. }), "step {step} op {op}");
        play_duel(&mut n, &id, &[(good, &ph), (bad, &pc)]);
        let InferStatus::Agreed { workers, root, .. } = status(&n, &id) else { panic!("step {step} op {op}: {:?}", status(&n, &id)) };
        assert_eq!((workers, root), (vec![good], ph.root()));
        let stake = n.c.state.infer[&id].stake;
        assert_eq!(n.c.state.infer[&id].pot, stake, "the cheater's stake was taken");
        assert!(n.c.check_supply_invariant());
    }
}

#[test]
fn a_wrong_token_with_right_steps_loses_on_the_logits() {
    let mut n = net();
    let prompt = toks(5);
    let (id, drawn) = start(&mut n, &prompt, 5, None, 2);
    let (good, bad) = (drawn[0], drawn[1]);
    let ph = prover(&n, &prompt, 5, None, None);
    let mut pl = prover(&n, &prompt, 5, None, None);
    let truth = ph.claim().unwrap().tokens[2];
    pl.lie_about_token(2, (truth + 1) % VOCAB as u32);
    commit_reveal(&mut n, &id, &[(good, ph.root()), (bad, pl.root())]);
    play_duel(&mut n, &id, &[(good, &ph), (bad, &pl)]);
    let InferStatus::Agreed { workers, .. } = status(&n, &id) else { panic!("{:?}", status(&n, &id)) };
    assert_eq!(workers, vec![good]);
    assert!(!n.c.state.infer[&id].locked.contains_key(&bad));
    assert!(n.c.check_supply_invariant());
}

/// A wrong token AND other steps after it (what a cheater that goes on from its wrong token has). The two trees of steps differ, but not at the step of that token: the honest side proves that
/// step against ITS tree. The judge used to accept the tree of side A only: when the liar was side A, nobody else could make the last move, and both sides lost their stakes by default.
#[test]
fn a_wrong_token_followed_by_other_steps_loses_on_whichever_side_the_liar_is() {
    let mut sides = [0, 0];
    for lie in 1..5u32 {
        let mut n = net();
        let prompt = toks(5);
        let (id, drawn) = start(&mut n, &prompt, 5, None, 2);
        let (good, bad) = if lie % 2 == 0 { (drawn[0], drawn[1]) } else { (drawn[1], drawn[0]) };
        let ph = prover(&n, &prompt, 5, None, None);
        let mut pl = prover(&n, &prompt, 5, None, Some((3, 9)));
        let truth = ph.claim().unwrap().tokens[1];
        pl.lie_about_token(1, (truth + lie) % VOCAB as u32);
        commit_reveal(&mut n, &id, &[(good, ph.root()), (bad, pl.root())]);
        let liar_is_a = match status(&n, &id) {
            InferStatus::Disputing { duel, .. } => duel.a.contains(&bad),
            s => panic!("{s:?}"),
        };
        sides[liar_is_a as usize] += 1;
        while let InferStatus::Disputing { duel, .. } = status(&n, &id) {
            let me = if liar_is_a { Party::B } else { Party::A };
            let last = matches!(duel.dispute.phase, Phase::Argmax { .. });
            let (w, mv) = if last || duel.dispute.waiting_for().contains(&me) {
                (good, ph.next_move(&duel.dispute, me)) // the liar does not help at the last move
            } else {
                (bad, pl.next_move(&duel.dispute, if liar_is_a { Party::A } else { Party::B }))
            };
            send(&mut n.c, who(&w), InferTx::Move { job: id, mv: mv.unwrap() }).unwrap();
            let InferStatus::Disputing { duel: after, .. } = status(&n, &id) else { break };
            assert!(!last || !matches!(after.dispute.phase, Phase::Argmax { .. }), "the proof of the honest side is refused (the liar is side {})", if liar_is_a { "A" } else { "B" });
        }
        let InferStatus::Agreed { workers, .. } = status(&n, &id) else { panic!("{:?}", status(&n, &id)) };
        assert_eq!(workers, vec![good]);
        assert!(!n.c.state.infer[&id].locked.contains_key(&bad));
        assert!(n.c.check_supply_invariant());
    }
    assert!(sides[0] > 0 && sides[1] > 0, "both sides must be tried: {sides:?}");
}

#[test]
fn a_root_that_commits_to_no_possible_generation_loses_without_a_dispute_game() {
    // an executor whose claim is longer than the limit: its root can be revealed, the first move of the dispute settles it
    let mut n = net();
    let prompt = toks(5);
    let (id, drawn) = start(&mut n, &prompt, 4, None, 2);
    let (good, bad) = (drawn[0], drawn[1]);
    let ph = prover(&n, &prompt, 4, None, None);
    let longer = prover(&n, &prompt, 6, None, None); // generated 6 tokens although the job allows 4
    commit_reveal(&mut n, &id, &[(good, ph.root()), (bad, longer.root())]);
    play_duel(&mut n, &id, &[(good, &ph), (bad, &longer)]);
    let InferStatus::Agreed { workers, .. } = status(&n, &id) else { panic!("{:?}", status(&n, &id)) };
    assert_eq!(workers, vec![good]);
}

#[test]
fn a_generation_that_stops_early_is_refunded_for_the_steps_it_did_not_run() {
    let mut n = net();
    let prompt = toks(5);
    // find a stop token that the honest run reaches before the limit
    let probe = prover(&n, &prompt, 8, None, None);
    let eos = probe.claim().unwrap().tokens[2];
    let first = probe.claim().unwrap().tokens.iter().position(|t| *t == eos).unwrap();
    assert!(first + 1 < 8);
    for w in WORKERS {
        send(&mut n.c, w, InferTx::Hold { model: n.mid, bond: 5 * COIN }).unwrap();
    }
    let nonce = n.c.state.nonce(&pk(CLIENT));
    let id = infer_gen_id(&pk(CLIENT), nonce, &n.mid, &prompt, 8, Some(eos), 2);
    let deadline = n.c.height() + 400;
    let escrow = 4 * COIN;
    let client_before = n.c.state.balance(&pk(CLIENT));
    send(&mut n.c, CLIENT, InferTx::SubmitGen { model: n.mid, tokens: prompt.clone(), new: 8, eos: Some(eos), k: 2, escrow, deadline }).unwrap();
    advance(&mut n.c, 3);
    send(&mut n.c, MINER, InferTx::Draw { job: id }).unwrap();
    let InferStatus::Committing { drawn, .. } = status(&n, &id) else { panic!("not drawn") };
    let p = prover(&n, &prompt, 8, Some(eos), None);
    commit_reveal(&mut n, &id, &drawn.iter().map(|w| (*w, p.root())).collect::<Vec<_>>());
    advance(&mut n.c, 40);
    // the plain settlement is refused: only the claim says how many steps ran
    assert!(send(&mut n.c, MINER, InferTx::Settle { job: id }).is_err());
    let claim = p.claim().unwrap().clone();
    let claim_len = claim.tokens.len();
    assert_eq!(claim_len, first + 1);
    // a claim that the agreed root does not commit to is refused
    let mut forged = claim.clone();
    forged.tokens.push(0);
    assert!(send(&mut n.c, MINER, InferTx::SettleGen { job: id, claim: forged }).is_err());
    let before: u64 = drawn.iter().map(|w| n.c.state.balance(w)).sum();
    let net_escrow = n.c.state.infer[&id].escrow_net;
    send(&mut n.c, MINER, InferTx::SettleGen { job: id, claim }).unwrap();
    let paid = drawn.iter().map(|w| n.c.state.balance(w)).sum::<u64>() - before;
    let refund = n.c.state.balance(&pk(CLIENT)) - (client_before - escrow);
    // the refund is the share of the compute that did not run (nothing for this tiny model, whose floor is the flat part)
    let prog = &n.model.program;
    let (part, whole) = (floor_price_gen(prog, 5, claim_len as u32, 2).unwrap(), floor_price_gen(prog, 5, 8, 2).unwrap());
    assert_eq!(refund, net_escrow - early_stop_pay(net_escrow, part, whole));
    assert!(refund < net_escrow);
    assert_eq!(paid + refund, net_escrow, "the escrow is paid out or refunded, nothing is lost");
    assert!(paid > 0, "the steps that ran are paid");
    assert!(n.c.check_supply_invariant());
    assert!(n.c.state.infer[&id].tokens.is_empty());
}

#[test]
fn the_early_stop_payment_is_proportional_and_never_more_than_the_escrow() {
    assert_eq!(early_stop_pay(1000, 50, 100), 500);
    assert_eq!(early_stop_pay(1000, 100, 100), 1000);
    assert_eq!(early_stop_pay(1000, 200, 100), 1000);
    assert_eq!(early_stop_pay(1000, 0, 0), 1000);
    assert_eq!(early_stop_pay(u64::MAX, u64::MAX - 1, u64::MAX), u64::MAX - 1);
    assert_eq!(early_stop_pay(0, 1, 2), 0);
}

fn unit_for_spread() -> u16 {
    // the tiny model's best logit is far above the others: a wide unit keeps the draw flat enough for the other candidates to come up
    4000
}

#[test]
fn a_drawn_generation_is_deterministic_in_its_seed_and_differs_from_the_greedy_one() {
    let m = model();
    let prompt = toks(5);
    let s = Sampling { top_k: 8, unit: unit_for_spread() };
    let p = |seed: u8| Prover::generate_sampled(Arc::new(m.clone()), Arc::new(m.weights_tree()), prompt.clone(), 10, None, None, Some((s, [seed; 32]))).unwrap();
    let (a, b, c) = (p(1), p(1), p(2));
    assert_eq!(a.root(), b.root(), "the same seed gives the same generation");
    assert_ne!(a.claim().unwrap().tokens, c.claim().unwrap().tokens, "another seed draws other tokens");
    let greedy = prover_of(&m, &prompt, 10);
    assert_ne!(a.claim().unwrap().tokens, greedy.claim().unwrap().tokens);
    // every drawn token is among the 8 highest logits of its step
    let ids = a.claim().unwrap().tokens.clone();
    for step in 0..ids.len() {
        let mut seq = prompt.clone();
        seq.extend_from_slice(&ids[..step]);
        let t = run_input(&m, &Input::Tokens(seq), &mut |_, _, v| v).unwrap();
        let row = t.last().unwrap();
        let mut sorted: Vec<(i16, usize)> = row.iter().enumerate().map(|(i, v)| (*v, i)).collect();
        sorted.sort_by(|x, y| y.0.cmp(&x.0).then(x.1.cmp(&y.1)));
        assert!(sorted[..8].iter().any(|(_, i)| *i as u32 == ids[step]), "step {step}");
        assert_eq!(pick(row, Some(&s), &[1; 32], step), ids[step]);
    }
}

fn prover_of(m: &Model, prompt: &[u32], gen: u32) -> Prover {
    Prover::generate(Arc::new(m.clone()), Arc::new(m.weights_tree()), prompt.to_vec(), gen, None, None).unwrap()
}

#[test]
fn a_drawn_generation_is_paid_and_a_wrong_draw_is_judged_on_the_logits() {
    let mut n = net();
    let prompt = toks(5);
    let s = Sampling { top_k: 8, unit: unit_for_spread() };
    for w in WORKERS {
        send(&mut n.c, w, InferTx::Hold { model: n.mid, bond: 5 * COIN }).unwrap();
    }
    // a bad sampler is refused
    let bad = |sampling: Sampling| InferTx::SubmitSample { model: n.mid, tokens: prompt.clone(), new: 5, eos: None, sampling, k: 2, escrow: 3 * COIN, deadline: 500 };
    assert!(send(&mut n.c, CLIENT, bad(Sampling { top_k: 1, unit: 4 })).is_err());
    assert!(send(&mut n.c, CLIENT, bad(Sampling { top_k: 9, unit: 0 })).is_err());
    assert!(send(&mut n.c, CLIENT, bad(Sampling { top_k: 257, unit: 4 })).is_err());
    let nonce = n.c.state.nonce(&pk(CLIENT));
    let id = infer_sample_id(&infer_gen_id(&pk(CLIENT), nonce, &n.mid, &prompt, 5, None, 2), &s);
    let deadline = n.c.height() + 400;
    send(&mut n.c, CLIENT, InferTx::SubmitSample { model: n.mid, tokens: prompt.clone(), new: 5, eos: None, sampling: s, k: 2, escrow: 3 * COIN, deadline }).unwrap();
    assert!(n.c.state.infer.contains_key(&id));
    advance(&mut n.c, 3);
    send(&mut n.c, MINER, InferTx::Draw { job: id }).unwrap();
    let InferStatus::Committing { drawn, .. } = status(&n, &id) else { panic!("not drawn") };
    let (good, bad_w) = (drawn[0], drawn[1]);
    let mk = |lie: Option<usize>| {
        let mut p = Prover::generate_sampled(n.model.clone(), n.weights.clone(), prompt.clone(), 5, None, None, Some((s, id))).unwrap();
        if let Some(st) = lie {
            let t = p.claim().unwrap().tokens[st];
            p.lie_about_token(st, (t + 1) % VOCAB as u32);
        }
        p
    };
    let (ph, pl) = (mk(None), mk(Some(2)));
    commit_reveal(&mut n, &id, &[(good, ph.root()), (bad_w, pl.root())]);
    play_duel(&mut n, &id, &[(good, &ph), (bad_w, &pl)]);
    let InferStatus::Agreed { workers, .. } = status(&n, &id) else { panic!("{:?}", status(&n, &id)) };
    assert_eq!(workers, vec![good], "the draw is judged with the sampler of the job");
    assert!(n.c.check_supply_invariant());
}

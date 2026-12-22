//! Jobs of version 2 on the chain (docs/28): the challenge queue against colluding executors, and the personal liability of a member that sabotages its own side.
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
const WORKERS: [u8; 7] = [20, 21, 22, 23, 24, 25, 26];

fn key(s: u8) -> SigningKey {
    SigningKey::from_bytes(&[s; 32])
}
fn pk(s: u8) -> PubKey {
    pubkey(&key(s))
}
fn who(p: &PubKey) -> u8 {
    WORKERS.iter().copied().find(|s| pk(*s) == *p).unwrap()
}

struct Net {
    c: Chain,
    model: Arc<Model>,
    weights: Arc<MerkleTree>,
    mid: Hash,
    prompt: Vec<u32>,
    id: JobId,
}

const GEN: u32 = 5;

impl Net {
    fn mine(&mut self, txs: Vec<SignedTx>) -> Result<(), String> {
        let t = self.c.tip_ts() + BLOCK_TIME;
        let out = self.c.mine(&key(MINER), WorkClass::Native, None, txs, t)?;
        self.c.validate_and_apply(out.block)?;
        assert!(self.c.check_supply_invariant());
        Ok(())
    }
    fn send(&mut self, who: u8, m: InferTx) -> Result<(), String> {
        let tx = make_tx(&self.c, &key(who), 0, TxKind::Infer(m));
        self.mine(vec![tx])
    }
    fn advance(&mut self, n: usize) {
        for _ in 0..n {
            self.mine(vec![]).unwrap();
        }
    }
    fn status(&self) -> InferStatus {
        self.c.state.infer[&self.id].status.clone()
    }
    fn job(&self) -> &InferJob {
        &self.c.state.infer[&self.id]
    }
    fn prover(&self, cheat: Option<(usize, usize)>) -> Prover {
        Prover::generate(self.model.clone(), self.weights.clone(), self.prompt.clone(), GEN, None, cheat).unwrap()
    }
    fn duel(&self) -> Option<Box<Duel>> {
        match self.status() {
            InferStatus::Disputing { duel, .. } | InferStatus::Agreed { challenge: Some(duel), .. } => Some(duel),
            _ => None,
        }
    }
    /// Plays until the duel in progress is over. `forge` may replace the move of a player (its key, the phase): Some(None) = it stays silent.
    #[allow(clippy::type_complexity)]
    fn play(&mut self, players: &[(PubKey, &Prover)], forge: &dyn Fn(&PubKey, &Phase) -> Option<Option<Move>>) {
        let first = self.duel().expect("a duel").b_root;
        for _ in 0..500 {
            let Some(duel) = self.duel().filter(|d| d.b_root == first) else { return };
            let mut moved = false;
            for (w, pr) in players {
                let party = if duel.a.contains(w) { Party::A } else if duel.b.contains(w) { Party::B } else { continue };
                if !duel.dispute.waiting_for().contains(&party) {
                    continue;
                }
                let mv = match forge(w, &duel.dispute.phase) {
                    Some(m) => m,
                    None => pr.next_move(&duel.dispute, party),
                };
                if let Some(mv) = mv {
                    self.send(who(w), InferTx::Move { job: self.id, mv }).unwrap();
                    moved = true;
                    break;
                }
            }
            if !moved {
                self.advance(CLOCK_BLOCKS as usize + 1);
                self.send(MINER, InferTx::Close { job: self.id }).unwrap();
            }
        }
        panic!("the dispute does not end");
    }
}

fn no_forge(_: &PubKey, _: &Phase) -> Option<Option<Move>> {
    None
}

/// The seven workers hold a model of version 2; one generation job, drawn; returns the drawn ones.
fn start(k: u8) -> (Net, Vec<PubKey>) {
    let mut alloc: Vec<(PubKey, u64)> = vec![(pk(CLIENT), 1000 * COIN), (pk(MINER), 1000 * COIN)];
    alloc.extend(WORKERS.iter().map(|s| (pk(*s), 1000 * COIN)));
    let mut c = Chain::genesis(P, &alloc, 1_000, u64::MAX / 64);
    c.state.timing = Timing { challenge_secs: 60, serve_secs: 10 };
    let v1 = model();
    let model = Model::new(v1.program.fused().unwrap(), v1.mats, v1.tables);
    let mid = c.state.register_model(model.program.clone(), model.weights_root()).unwrap();
    let mut n = Net { c, weights: Arc::new(model.weights_tree()), model: Arc::new(model), mid, prompt: toks(5), id: [0; 32] };
    for w in WORKERS {
        n.send(w, InferTx::Hold { model: mid, bond: 20 * COIN }).unwrap();
    }
    let nonce = n.c.state.nonce(&pk(CLIENT));
    n.id = infer_gen_id(&pk(CLIENT), nonce, &mid, &n.prompt, GEN, None, k);
    let deadline = n.c.height() + 900;
    n.send(CLIENT, InferTx::SubmitGen { model: mid, tokens: n.prompt.clone(), new: GEN, eos: None, k, escrow: 3 * COIN, deadline }).unwrap();
    n.advance(3);
    n.send(MINER, InferTx::Draw { job: n.id }).unwrap();
    let InferStatus::Committing { drawn, .. } = n.status() else { panic!("not drawn") };
    (n, drawn)
}

fn commit_reveal(n: &mut Net, roots: &[(PubKey, Hash)]) {
    for (w, r) in roots {
        n.send(who(w), InferTx::Commit { job: n.id, c: commitment(r, &[who(w); 32]) }).unwrap();
    }
    for (w, r) in roots {
        n.send(who(w), InferTx::Reveal { job: n.id, root: *r, salt: [who(w); 32] }).unwrap();
    }
}

fn others(drawn: &[PubKey]) -> Vec<PubKey> {
    WORKERS.iter().map(|s| pk(*s)).filter(|p| !drawn.contains(p)).collect()
}

#[test]
fn an_honest_generation_is_agreed_and_settled() {
    let (mut n, drawn) = start(2);
    let p = n.prover(None);
    commit_reveal(&mut n, &[(drawn[0], p.root()), (drawn[1], p.root())]);
    n.advance(40);
    n.send(MINER, InferTx::Settle { job: n.id }).unwrap();
    assert!(matches!(n.status(), InferStatus::Settled { root, .. } if root == p.root()));
}

#[test]
fn colluding_executors_cannot_use_up_the_challenges() {
    let (mut n, drawn) = start(2);
    let (honest, wrong) = (n.prover(None), n.prover(Some((1, 9))));
    commit_reveal(&mut n, &[(drawn[0], wrong.root()), (drawn[1], wrong.root())]);
    let o = others(&drawn);
    // four accomplices challenge first, each with another root nobody can defend, to be lost on purpose; the watcher files its own while the first one is being heard
    for (i, w) in o[..4].iter().enumerate() {
        n.send(who(w), InferTx::Challenge { job: n.id, root: [i as u8 + 1; 32] }).unwrap();
    }
    n.send(who(&o[4]), InferTx::Challenge { job: n.id, root: honest.root() }).unwrap();
    assert_eq!(n.job().challengers.len(), 4);
    assert!(n.send(who(&o[4]), InferTx::Challenge { job: n.id, root: [9; 32] }).is_err(), "one challenge at a time for one holder");
    let players = [(drawn[0], &wrong), (drawn[1], &wrong), (o[4], &honest)];
    for _ in 0..5 {
        n.play(&players, &no_forge);
    }
    let InferStatus::Agreed { root, workers, challenge: None, .. } = n.status() else { panic!("{:?}", n.status()) };
    assert_eq!((root, workers), (honest.root(), vec![o[4]]), "the watcher was heard after the four others");
    let stake = n.job().stake;
    assert_eq!(n.job().pot, 6 * stake, "the two executors and their four accomplices paid");
    n.advance(40);
    n.send(MINER, InferTx::Settle { job: n.id }).unwrap();
    assert!(matches!(n.status(), InferStatus::Settled { root, .. } if root == honest.root()));
}

#[test]
fn a_lost_challenge_does_not_open_the_window_again_and_a_won_one_does() {
    let (mut n, drawn) = start(2);
    let (honest, wrong) = (n.prover(None), n.prover(Some((1, 9))));
    commit_reveal(&mut n, &[(drawn[0], honest.root()), (drawn[1], honest.root())]);
    let InferStatus::Agreed { at: at0, .. } = n.status() else { panic!() };
    let o = others(&drawn);
    n.send(who(&o[0]), InferTx::Challenge { job: n.id, root: wrong.root() }).unwrap();
    n.play(&[(drawn[0], &honest), (drawn[1], &honest), (o[0], &wrong)], &no_forge);
    let InferStatus::Agreed { at, root, challenge: None, .. } = n.status() else { panic!("{:?}", n.status()) };
    assert_eq!((at, root), (at0, honest.root()));
    // the executors throw their right result away near the end: whoever watched and kept quiet, because the result was right, gets a whole window again
    let (mut n, drawn) = start(2);
    commit_reveal(&mut n, &[(drawn[0], honest.root()), (drawn[1], honest.root())]);
    let InferStatus::Agreed { at: at1, .. } = n.status() else { panic!() };
    n.send(who(&o_first(&drawn)), InferTx::Challenge { job: n.id, root: wrong.root() }).unwrap();
    let c = o_first(&drawn);
    n.play(&[(c, &wrong)], &no_forge); // the executors stay silent
    let InferStatus::Agreed { at, root, challenge: None, .. } = n.status() else { panic!("{:?}", n.status()) };
    assert_eq!(root, wrong.root());
    assert!(at > at1, "a new result: a whole new window");
    let w = others(&drawn)[1];
    n.send(who(&w), InferTx::Challenge { job: n.id, root: honest.root() }).unwrap();
    n.play(&[(c, &wrong), (w, &honest)], &no_forge);
    assert!(matches!(n.status(), InferStatus::Agreed { root, .. } if root == honest.root()));
}

fn o_first(drawn: &[PubKey]) -> PubKey {
    others(drawn)[0]
}

/// Three executors: one cheats, two published the right root, but one of these two is an accomplice: it answers first with statements made to lose. It pays alone.
#[test]
fn a_member_that_sabotages_its_own_side_pays_alone() {
    // no wrong value but a wrong token (prefix roots); (2, 9): a wrong attention cell (the rows behind the cell)
    for (name, cheat, silent_after) in [("tokens", None, false), ("tokens, then silence", None, true), ("attention", Some((2usize, 9usize)), false), ("attention, then silence", Some((2, 9)), true)] {
        let (mut n, drawn) = start(3);
        let (honest, mut wrong) = (n.prover(None), n.prover(cheat));
        if cheat.is_none() {
            let t = wrong.claim().unwrap().tokens[2];
            wrong.lie_about_token(2, (t + 1) % VOCAB as u32);
        }
        assert_ne!(honest.root(), wrong.root());
        let (good, sab, bad) = (drawn[0], drawn[1], drawn[2]);
        commit_reveal(&mut n, &[(good, honest.root()), (sab, honest.root()), (bad, wrong.root())]);
        let forge = |w: &PubKey, ph: &Phase| -> Option<Option<Move>> {
            if *w != sab {
                return None;
            }
            match ph {
                Phase::PrefixRoots { .. } => Some(Some(Move::PrefixRoot([7; 32]))),
                Phase::AttnRoots { .. } => Some(Some(Move::AttnRoots([[7; 32]; 3]))),
                _ if silent_after => Some(None),
                _ => None,
            }
        };
        // the accomplice always plays before the honest one
        n.play(&[(sab, &honest), (good, &honest), (bad, &wrong)], &forge);
        let InferStatus::Agreed { root, workers, .. } = n.status() else { panic!("{name}: {:?}", n.status()) };
        assert_eq!(root, honest.root(), "{name}");
        assert!(workers.contains(&good) && !workers.contains(&bad), "{name}");
        assert_eq!(n.job().locked.contains_key(&sab), workers.contains(&sab));
        if workers.contains(&sab) {
            assert_eq!(n.job().pot, n.job().stake, "{name}: the game never reached a statement of the accomplice");
            panic!("{name}: the case does not test the sabotage");
        }
        assert_eq!(n.job().pot, 2 * n.job().stake, "{name}: the cheater and the accomplice pay");
        n.advance(40);
        n.send(MINER, InferTx::Settle { job: n.id }).unwrap();
    }
}

#[test]
fn an_accomplice_that_joins_an_honest_challenge_cannot_make_it_lose() {
    let (mut n, drawn) = start(2);
    let (honest, wrong) = (n.prover(None), n.prover(Some((2, 9))));
    commit_reveal(&mut n, &[(drawn[0], wrong.root()), (drawn[1], wrong.root())]);
    let o = others(&drawn);
    n.send(who(&o[0]), InferTx::Challenge { job: n.id, root: honest.root() }).unwrap();
    n.send(who(&o[1]), InferTx::Challenge { job: n.id, root: honest.root() }).unwrap();
    assert_eq!(n.duel().unwrap().b.len(), 2, "the same claim: one side");
    let sab = o[1];
    let forge = |w: &PubKey, ph: &Phase| match ph {
        Phase::AttnRoots { .. } if *w == sab => Some(Some(Move::AttnRoots([[7; 32]; 3]))),
        _ => None,
    };
    n.play(&[(sab, &honest), (o[0], &honest), (drawn[0], &wrong), (drawn[1], &wrong)], &forge);
    let InferStatus::Agreed { root, workers, challenge: None, .. } = n.status() else { panic!("{:?}", n.status()) };
    assert_eq!((root, workers), (honest.root(), vec![o[0]]));
    assert_eq!(n.job().pot, 3 * n.job().stake);
}

#[test]
fn a_generation_of_version_2_costs_one_pass_and_has_its_own_limits() {
    let (n, _) = start(2);
    let (v1, v2) = (model().program, n.model.program.clone());
    assert_eq!((max_seq(&v1), max_seq(&v2)), (MAX_SEQ, MAX_SEQ_V2));
    // the compute of a generation is the one of a pass on the whole sequence, with as many rows of logits as tokens
    assert_eq!(v2.macs_tail(20, 1).unwrap(), v2.macs_for(20).unwrap());
    let steps: u64 = (0..10).map(|i| v1.macs_for(20 + i).unwrap()).sum();
    assert!(v2.macs_tail(29, 10).unwrap() * 5 < steps);
    assert!(floor_price_gen(&v2, 20, 10, 2).unwrap() >= MIN_ESCROW);
    assert_eq!(n.job().phase_scale(), 1);
    assert_eq!(n.job().move_scale(), 1);
}

/// One step of the duel in progress by `w`, if its answer is awaited.
fn answer(n: &mut Net, w: PubKey, pr: &Prover) -> bool {
    let Some(duel) = n.duel() else { return false };
    let party = if duel.a.contains(&w) { Party::A } else { Party::B };
    let Some(mv) = duel.dispute.waiting_for().contains(&party).then(|| pr.next_move(&duel.dispute, party)).flatten() else { return false };
    n.send(who(&w), InferTx::Move { job: n.id, mv }).unwrap();
    true
}

#[test]
fn an_answer_kept_out_of_the_chain_for_a_while_does_not_lose_the_dispute() {
    let (mut n, drawn) = start(2);
    let (honest, wrong) = (n.prover(None), n.prover(Some((2, 9))));
    commit_reveal(&mut n, &[(drawn[0], honest.root()), (drawn[1], wrong.root())]);
    let (good, bad) = (drawn[0], drawn[1]);
    let mut stolen = 0;
    while n.duel().is_some() {
        while answer(&mut n, bad, &wrong) {}
        if n.duel().is_none() {
            break;
        }
        // the cheater mines a few blocks without the answer of the honest one, and asks for its victory
        if stolen < 160 {
            n.advance(8);
            stolen += 8;
            n.send(who(&bad), InferTx::Close { job: n.id }).unwrap();
            assert!(n.duel().is_some(), "lost after {stolen} blocks in all");
        }
        while answer(&mut n, good, &honest) {}
    }
    let InferStatus::Agreed { root, .. } = n.status() else { panic!("{:?}", n.status()) };
    assert_eq!(root, honest.root());
}

#[test]
fn a_side_that_says_nothing_or_delays_every_answer_runs_out_of_time() {
    for delay in [0usize, 25] {
        let (mut n, drawn) = start(2);
        let (honest, wrong) = (n.prover(None), n.prover(Some((2, 9))));
        commit_reveal(&mut n, &[(drawn[0], honest.root()), (drawn[1], wrong.root())]);
        let from = n.c.height();
        while n.duel().is_some() {
            while answer(&mut n, drawn[0], &honest) {}
            if n.duel().is_none() {
                break;
            }
            n.advance(if delay == 0 { 10 } else { delay });
            n.send(who(&drawn[0]), InferTx::Close { job: n.id }).unwrap();
            if delay > 0 && n.duel().is_some() {
                answer(&mut n, drawn[1], &wrong);
            }
        }
        // the liar has lost its stake (alone, one execution proves nothing: the job is drawn again)
        assert!(n.c.height() - from < CLOCK_BLOCKS + CLOCK_FLOOR + 90, "{delay}: {} blocks", n.c.height() - from);
        assert_eq!(n.c.state.rep[&drawn[1]].slashed, 1, "{delay}");
        assert_eq!(n.c.state.rep.get(&drawn[0]).map_or(0, |r| r.slashed), 0, "{delay}");
    }
}

/// What a client is told before it pays: a job at the least price is taken, one unit less is refused, and nobody can be drawn above the stakes of the executors.
#[test]
fn the_quote_is_what_the_chain_takes_and_what_the_executors_can_carry() {
    let (mut n, _) = start(2);
    let (len, model) = (n.prompt.len(), n.mid);
    let (floor, most) = n.c.state.infer_quote(&model, len, GEN, 2).unwrap();
    assert!(floor <= most, "{floor} {most}");
    let bond = |n: &Net| n.c.state.holders.values().map(|h| h.bond).max().unwrap();
    let submit = |n: &mut Net, escrow: u64| {
        let nonce = n.c.state.nonce(&pk(CLIENT));
        let (tokens, deadline) = (n.prompt.clone(), n.c.height() + 5000);
        n.send(CLIENT, InferTx::SubmitGen { model, tokens: tokens.clone(), new: GEN, eos: None, k: 2, escrow, deadline }).map(|_| infer_gen_id(&pk(CLIENT), nonce, &model, &tokens, GEN, None, 2))
    };
    assert!(submit(&mut n, floor - 1).is_err());
    let ids = [submit(&mut n, floor).unwrap(), submit(&mut n, most).unwrap()];
    for id in ids {
        assert!(n.c.state.infer_can_draw(&n.c.state.infer[&id]));
    }
    let above = (bond(&n) as f64 * 1.2) as u64;
    assert!(above > most);
    let id = submit(&mut n, above).unwrap();
    assert!(!n.c.state.infer_can_draw(&n.c.state.infer[&id]), "this one waits until its deadline");
    for (p, g, k) in [(0, 1, 2), (1, u32::MAX, 2), (usize::MAX, 1, 2), (1, 1, 1), (1, 1, 4)] {
        assert!(n.c.state.infer_quote(&model, p, g, k).is_err());
    }
    assert!(n.c.state.infer_quote(&[9; 32], 1, 1, 2).is_err());
}

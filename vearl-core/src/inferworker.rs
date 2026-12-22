//! The worker side of large-model jobs (docs/24): a node that holds models declares itself a holder, computes the traces of the jobs
//! it is drawn for (in the background), commits, reveals, answers the moves of a dispute from its own trace, settles after the window,
//! and, if it is a watcher, recomputes agreed jobs to challenge a wrong one.
//!
//! `step` is a pure function of the chain and of the node's own pending transactions: it returns the transactions to send, so the node
//! (`net.rs`) only has to push them.
use crate::relock::Relock;
use crate::chain::Chain;
use crate::crypto::*;
use crate::infer::{self, Input, Model, Party, Prover};
use crate::inferjob::*;
use crate::types::*;
use ed25519_dalek::SigningKey;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::thread;

const KEEP_SETTLED: usize = 8;

/// A model this node can run, with the Merkle tree of its weights (built once: it is what answers the weight openings of a dispute).
pub struct Loaded {
    pub model: Arc<Model>,
    pub weights: Arc<MerkleTree>,
}

impl Loaded {
    pub fn new(model: Model) -> Loaded {
        let weights = Arc::new(model.weights_tree());
        Loaded { model: Arc::new(model), weights }
    }
}

#[derive(Default)]
pub struct InferWorker {
    pub models: HashMap<Hash, Loaded>,
    /// Free bond to post when declaring as a holder.
    pub bond: u64,
    /// TEST ONLY: a wrong value at one cell of this operation, committed in the trace.
    pub cheat_op: Option<usize>,
    /// Recompute the agreed jobs of the models held, and challenge a root that differs.
    pub watch: bool,
    runs: HashMap<JobId, Arc<Prover>>,
    /// Order in which the traces were computed (the oldest finished ones are dropped first).
    order: Vec<JobId>,
    inbox: Arc<Mutex<Vec<(JobId, Option<Prover>)>>>,
    computing: HashSet<JobId>,
}

impl InferWorker {
    /// `model` must have been checked (`Model::load` does it): the jobs do not check it again.
    pub fn add_model(&mut self, mut model: Model) -> Hash {
        let id = model.id();
        if cfg!(feature = "gpu") {
            match model.accelerate() {
                Ok(on) => eprintln!("[infer] model {}: matrix products on {on}", hex8(&id)),
                Err(e) => eprintln!("[infer] model {}: computed on the CPU ({e})", hex8(&id)),
            }
        }
        self.models.insert(id, Loaded::new(model));
        id
    }

    /// Values of the output of operation `op` of a job this node computed, opened against its trace root.
    pub fn span(&self, job: &JobId, op: usize, lo: usize, len: usize) -> Result<crate::infer::Opening, String> {
        self.runs.get(job).ok_or_else(|| "no such job here".to_string())?.open_span(op, lo, len)
    }

    /// The trace of a job this node computed, to answer a request AFTER the node lock is released (opening a span hashes a whole tensor).
    pub fn prover(&self, job: &JobId) -> Option<Arc<Prover>> {
        self.runs.get(job).cloned()
    }

    /// The tokens and steps root of a generation job this node computed.
    pub fn claim(&self, job: &JobId) -> Option<crate::infer::GenClaim> {
        self.runs.get(job)?.claim().cloned()
    }

    /// A trace is being computed.
    pub fn busy(&self) -> bool {
        !self.computing.is_empty()
    }

    fn start(&mut self, id: JobId, model: Hash, tokens: Vec<u32>, gen: u32, eos: Option<u32>, sampling: Option<crate::infer::Sampling>) {
        let Some(lm) = self.models.get(&model) else { return };
        if !self.computing.insert(id) {
            return;
        }
        let (m, w, inbox, cheat) = (lm.model.clone(), lm.weights.clone(), self.inbox.clone(), self.cheat_op);
        thread::spawn(move || {
            if gen > 0 {
                // a generation: one program run per generated token (a test cheater cheats at its second step)
                let cheat = cheat.map(|op| (1.min(gen as usize - 1), op));
                let prover = match Prover::generate_checked(m, w, tokens, gen, eos, cheat, sampling.map(|s| (s, id))) {
                    Ok(p) => Some(p),
                    Err(e) => {
                        eprintln!("[infer] job {}: {e}", hex8(&id));
                        None
                    }
                };
                inbox.relock().push((id, prover));
                return;
            }
            if m.program.version() == 2 {
                // (a test cheater: one wrong value in the row of the last token)
                let bad_cell = cheat.and_then(|op| m.program.shapes_for(tokens.len()).ok().map(|sh| (op, tokens.len() - 1, (op * 131 + 17) % sh[op].1)));
                let p = Prover::stream_pass(m, w, tokens, 1, bad_cell).map_err(|e| eprintln!("[infer] job {}: {e}", hex8(&id))).ok();
                inbox.relock().push((id, p));
                return;
            }
            let shapes = m.program.shapes_for(tokens.len());
            // an honest run on a card that keeps the trace there: the host holds the output and the roots, the trace is computed again if a dispute needs it
            if cheat.is_none() && shapes.is_ok() {
                if let Ok(Some((tensors, roots, held))) = infer::run_lean_traced(&m, &tokens, false) {
                    inbox.relock().push((id, Some(Prover::shared_lean(m, w, tensors, roots, held, tokens))));
                    return;
                }
            }
            let res = shapes.map_err(|e| e.to_string()).and_then(|sh| {
                let mut bump = |k: usize, cell: usize, v: i16| {
                    if cheat == Some(k) && cell == (k * 131 + 17) % (sh[k].0 * sh[k].1) {
                        if v >= 32766 { v - 1 } else { v + 1 }
                    } else {
                        v
                    }
                };
                infer::run_loaded_traced(&m, &Input::Tokens(tokens.clone()), if cheat.is_some() { Some(&mut bump) } else { None })
            });
            let prover = match res {
                Ok((tensors, roots)) => Some(Prover::shared_traced(m, w, tensors, roots, tokens)),
                Err(e) => {
                    eprintln!("[infer] job {}: {e}", hex8(&id));
                    None
                }
            };
            inbox.relock().push((id, prover));
        });
    }

    /// A watcher's work on an agreed result: compute the job again, and challenge a root that differs (once: a party of the job has its stake locked in it).
    #[allow(clippy::too_many_arguments)]
    fn watch_result(&mut self, id: JobId, j: &InferJob, root: &Hash, workers: &[PubKey], at: u64, at_ts: u64, chain: &Chain, me: &PubKey, pending: &[TxKind], height: u64, now: u64, out: &mut Vec<TxKind>) {
        let st = &chain.state;
        if !self.watch || j.client == *me || workers.contains(me) || j.locked.contains_key(me) || j.excluded.contains(me) || !j.challenge_is_open(&st.timing, height, now, at, at_ts) {
            return;
        }
        match self.runs.get(&id) {
            None => self.start(id, j.model, j.tokens.clone(), j.gen, j.eos, j.sampling),
            Some(p) => {
                let sent = pending.iter().any(|k| matches!(k, TxKind::Infer(InferTx::Challenge { job, .. }) if *job == id));
                if p.root() != *root && st.holders.get(me).is_some_and(|h| h.bond >= j.stake) && !sent {
                    out.push(TxKind::Infer(InferTx::Challenge { job: id, root: p.root() }));
                }
            }
        }
    }

    /// What this node should send now.
    pub fn step(&mut self, chain: &Chain, pending: &[TxKind], sk: &SigningKey, height: u64, now: u64) -> Vec<TxKind> {
        for (id, p) in std::mem::take(&mut *self.inbox.relock()) {
            self.computing.remove(&id);
            if let Some(p) = p {
                self.runs.insert(id, Arc::new(p));
                self.order.push(id);
            }
        }
        let st = &chain.state;
        let me = pubkey(sk);
        let mut out: Vec<TxKind> = vec![];
        let has = |f: &dyn Fn(&InferTx) -> bool| pending.iter().any(|k| matches!(k, TxKind::Infer(m) if f(m)));
        let push = |out: &mut Vec<TxKind>, m: InferTx| out.push(TxKind::Infer(m));

        // declare as a holder of every model we run and the chain knows
        for mid in self.models.keys() {
            if st.models.contains_key(mid) && !st.holders.get(&me).is_some_and(|h| h.models.contains(mid)) && !has(&|m| matches!(m, InferTx::Hold { model, .. } if model == mid)) {
                let first = !st.holders.contains_key(&me);
                if !first || self.bond > 0 {
                    push(&mut out, InferTx::Hold { model: *mid, bond: if first { self.bond } else { 0 } });
                }
            }
        }
        let Some(holder) = st.holders.get(&me) else { return out };

        for (id, j) in st.infer.iter() {
            let runs_it = holder.models.contains(&j.model) && self.models.contains_key(&j.model);
            if !runs_it {
                continue;
            }
            let id = *id;
            if j.overdue(&st.timing, height, now) {
                if !has(&|m| matches!(m, InferTx::Close { job } if *job == id)) {
                    push(&mut out, InferTx::Close { job: id });
                }
                continue;
            }
            match &j.status {
                InferStatus::Drawing { at, .. } if st.infer_can_draw(j) => {
                    // the holders take turns: the first one tries right away, the others a little later (an invalid Draw is only wasted)
                    let mut ranks: Vec<(Hash, PubKey)> = st.holders.iter().filter(|(_, x)| x.models.contains(&j.model)).map(|(p, _)| (h("vearl/infer/rank/v1", &[&id, p]), *p)).collect();
                    ranks.sort();
                    let rank = ranks.iter().position(|(_, p)| *p == me).unwrap_or(0) as u64;
                    if height >= at + DRAW_DELAY + 1 + rank * 2 && st.hashes.contains_key(&(at + DRAW_DELAY)) && !has(&|m| matches!(m, InferTx::Draw { job } if *job == id)) {
                        push(&mut out, InferTx::Draw { job: id });
                    }
                }
                InferStatus::Committing { drawn, commits, .. } if drawn.contains(&me) && !commits.contains_key(&me) => match self.runs.get(&id) {
                    None => self.start(id, j.model, j.tokens.clone(), j.gen, j.eos, j.sampling),
                    Some(p) => {
                        if !has(&|m| matches!(m, InferTx::Commit { job, .. } if *job == id)) {
                            push(&mut out, InferTx::Commit { job: id, c: commitment(&p.root(), &salt(sk, &id)) });
                        }
                    }
                },
                InferStatus::Revealing { commits, reveals, .. } if commits.contains_key(&me) && !reveals.contains_key(&me) => match self.runs.get(&id) {
                    None => self.start(id, j.model, j.tokens.clone(), j.gen, j.eos, j.sampling),
                    Some(p) => {
                        if !has(&|m| matches!(m, InferTx::Reveal { job, .. } if *job == id)) {
                            push(&mut out, InferTx::Reveal { job: id, root: p.root(), salt: salt(sk, &id) });
                        }
                    }
                },
                InferStatus::Disputing { duel, .. } | InferStatus::Agreed { challenge: Some(duel), .. } => {
                    let party = if duel.a.contains(&me) {
                        Some(Party::A)
                    } else if duel.b.contains(&me) {
                        Some(Party::B)
                    } else {
                        None
                    };
                    if party.is_none() {
                        if let InferStatus::Agreed { root, workers, at, at_ts, .. } = &j.status {
                            // another challenge is being heard: ours is filed all the same, the window does not wait for that one to end
                            self.watch_result(id, j, root, workers, *at, *at_ts, chain, &me, pending, height, now, &mut out);
                        }
                    }
                    if let Some(party) = party {
                        match self.runs.get(&id) {
                            None => self.start(id, j.model, j.tokens.clone(), j.gen, j.eos, j.sampling),
                            Some(p) => {
                                if !has(&|m| matches!(m, InferTx::Move { job, .. } if *job == id)) {
                                    if let Some(mv) = p.next_move(&duel.dispute, party) {
                                        push(&mut out, InferTx::Move { job: id, mv });
                                    }
                                }
                            }
                        }
                    }
                }
                InferStatus::Agreed { root, workers, at, at_ts, challenge: None } => {
                    if workers.contains(&me) {
                        if !j.challenge_is_open(&st.timing, height, now, *at, *at_ts) && !has(&|m| matches!(m, InferTx::Settle { job } | InferTx::SettleGen { job, .. } if *job == id)) {
                            if j.gen > 0 && j.eos.is_some() {
                                // it may have stopped early: the claim tells the chain how many steps ran
                                match self.runs.get(&id) {
                                    None => self.start(id, j.model, j.tokens.clone(), j.gen, j.eos, j.sampling),
                                    Some(p) => {
                                        if let Some(c) = p.claim() {
                                            push(&mut out, InferTx::SettleGen { job: id, claim: c.clone() });
                                        }
                                    }
                                }
                            } else {
                                push(&mut out, InferTx::Settle { job: id });
                            }
                        }
                    } else {
                        self.watch_result(id, j, root, workers, *at, *at_ts, chain, &me, pending, height, now, &mut out);
                    }
                }
                _ => {}
            }
        }
        // forget the traces of jobs that failed or expired, and keep only the last few settled ones (a client may still read its result)
        let mut settled = 0;
        for id in self.order.clone().iter().rev() {
            let keep = match st.infer.get(id).map(|j| &j.status) {
                Some(InferStatus::Settled { .. }) => {
                    settled += 1;
                    settled <= KEEP_SETTLED
                }
                Some(InferStatus::Failed) | Some(InferStatus::Expired) | None => false,
                _ => true,
            };
            if !keep {
                self.runs.remove(id);
            }
        }
        self.order.retain(|id| self.runs.contains_key(id));
        out
    }
}

/// The salt of a commitment: derived from the key and the job, so a restart can still reveal.
fn salt(sk: &SigningKey, job: &JobId) -> [u8; 32] {
    h("vearl/infer/salt/v1", &[&sk.to_bytes(), job])
}

fn hex8(h: &Hash) -> String {
    h.iter().take(4).map(|b| format!("{b:02x}")).collect()
}

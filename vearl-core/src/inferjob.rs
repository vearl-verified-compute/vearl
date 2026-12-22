//! Large-model inference jobs on the chain (docs/24): holders of a model, `k` blind executions with commit-reveal, agreement,
//! disputes down to one operation (the game of `infer.rs`), a public challenge window, and payment only after that window.
//!
//! Part of the testnet 2 consensus: wired into `State` and `TxKind::Infer`; the chain feeds it the block hashes (`State::record_block_hash`) and a
//! `Draw` fails closed while its seed block is missing.
use crate::crypto::*;
use crate::infer::{self, Ctx, Dispute, Loser, Party, Program, Sampling};
use crate::state::*;
use crate::types::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Blocks between a submission and the block whose hash draws the executors.
pub const DRAW_DELAY: u64 = 2;
/// Blocks of each of the commit and reveal phases (the seconds come from `Timing::infer_phase_secs`).
pub const PHASE_BLOCKS: u64 = 30;
/// Each side of a duel has ONE clock for the whole dispute, like chess players, instead of a few blocks for each answer. With 3 blocks per answer, a cheater that also mines
/// can win "by default": it builds a private branch in which the answer of its opponent never enters, once in 25 answers is enough (`tools/adversary_sim.py default`: 13 % of the disputes
/// with 10 % of the mining power). With a clock the whole time left has to be stolen at once; and a side that delays every answer runs out of time instead of buying some.
pub const CLOCK_BLOCKS: u64 = 180;
/// ... and never less than this for one answer, whatever was used before.
pub const CLOCK_FLOOR: u64 = 12;
pub const MIN_STAKE: u64 = COIN;
pub const MAX_K: u8 = 3;
/// Price of a billion multiply-accumulates of ONE execution (testnet value, to be set again on the mainnet from measured costs: a 4B
/// model on 8 tokens is about 32 of them, a 6B protein model on 300 residues about 1,900).
pub const PRICE_PER_GMAC: u64 = COIN / 1000;

/// The least escrow a job may carry: the flat floor of every job plus the compute of its `k` executions.
pub fn floor_price(program: &Program, tokens: usize, k: u8) -> Result<u64, String> {
    let gmacs = program.macs_for(tokens)?.div_ceil(1_000_000_000);
    Ok(MIN_ESCROW.saturating_add(gmacs.saturating_mul(k as u64).saturating_mul(PRICE_PER_GMAC)))
}

/// `floor_price` of a generation of version 2: one growing run on the prompt and the generated tokens, every row computed once.
fn floor_price_gen_v2(program: &Program, prompt: usize, gen: u32, k: u8) -> Result<u64, String> {
    let gmacs = program.macs_tail((prompt + gen as usize).saturating_sub(1), gen as usize)?.div_ceil(1_000_000_000);
    Ok(MIN_ESCROW.saturating_add(gmacs.saturating_mul(k as u64).saturating_mul(PRICE_PER_GMAC)))
}

/// The least escrow of a generation job: the flat floor plus the compute of the `k` executions of a generation that runs all its `gen`
/// steps (step `i` runs the program on the prompt and the `i` first generated tokens; there is no cache: every step recomputes the whole sequence).
pub fn floor_price_gen(program: &Program, prompt: usize, gen: u32, k: u8) -> Result<u64, String> {
    if program.version() == 2 {
        return floor_price_gen_v2(program, prompt, gen, k);
    }
    let mut macs: u64 = 0;
    for i in 0..gen as usize {
        macs = macs.saturating_add(program.macs_for(prompt + i)?);
    }
    let gmacs = macs.div_ceil(1_000_000_000);
    Ok(MIN_ESCROW.saturating_add(gmacs.saturating_mul(k as u64).saturating_mul(PRICE_PER_GMAC)))
}
pub const MAX_TRIES: u8 = 3;
/// Longest sequence (prompt + generated tokens). The trace of one step of a 4B model is about 7.5 GB at 1,000 tokens (measured), and an executor of a
/// generation holds two of them (the step before is reused), next to its 9 GB of weights: 1,024 is what a 40 GB machine serves.
pub const MAX_SEQ: usize = 1024;
/// The same limit for a program of version 2, whose tensors are never held together (docs/28); the Rope tables of a model may set a lower one.
pub const MAX_SEQ_V2: usize = 32_768;

pub fn max_seq(program: &Program) -> usize {
    if program.version() == 2 { MAX_SEQ_V2 } else { MAX_SEQ }
}
pub const MAX_HISTORY_HASHES: u64 = 4096;

/// A model listed in the genesis of the network.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ModelGenesis {
    pub program: Program,
    pub weights_root: Hash,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ModelRec {
    pub program: Program,
    pub weights_root: Hash,
}

/// An executor: free bond, and the models it declared it can run.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct Holder {
    pub bond: u64,
    pub models: BTreeSet<Hash>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub enum InferTx {
    /// Adds `bond` to the free bond of the sender and declares that it runs `model`.
    Hold { model: Hash, bond: u64 },
    /// Gives back free bond.
    Unhold { amount: u64 },
    Submit { model: Hash, tokens: Vec<u32>, k: u8, escrow: u64, deadline: u64 },
    /// A job that GENERATES up to `new` tokens greedily after the prompt `tokens` (stopping at `eos`), in one job (docs/24 section 15).
    SubmitGen { model: Hash, tokens: Vec<u32>, new: u32, eos: Option<u32>, k: u8, escrow: u64, deadline: u64 },
    /// Anyone, once the block `DRAW_DELAY` after the submission exists: draws the executors.
    Draw { job: JobId },
    /// `c = H(root, salt)`.
    Commit { job: JobId, c: Hash },
    Reveal { job: JobId, root: Hash, salt: [u8; 32] },
    /// Anyone, once a phase or a move is overdue: makes the silent parties lose, or ends the job.
    Close { job: JobId },
    /// A move of a party in a dispute (any member of the group the root belongs to).
    Move { job: JobId, mv: infer::Move },
    /// A holder of the model that recomputed the job and found another trace root than the agreed one.
    Challenge { job: JobId, root: Hash },
    Settle { job: JobId },
    /// Settles a generation job that may have stopped before its limit (docs/24 section 17): the executors give the claim (tokens and steps root)
    /// that the agreed root commits to, and the client is refunded the part of the escrow that the steps not run would have cost.
    SettleGen { job: JobId, claim: infer::GenClaim },
    /// A generation that DRAWS its tokens instead of taking the highest logit (docs/24 section 17): `sampling` says among how many and how flat.
    SubmitSample { model: Hash, tokens: Vec<u32>, new: u32, eos: Option<u32>, sampling: Sampling, k: u8, escrow: u64, deadline: u64 },
}

/// The id of a drawn generation: the id of the greedy job with the same parameters, bound to the sampler.
pub fn infer_sample_id(greedy_id: &JobId, s: &Sampling) -> JobId {
    h("vearl/infer/job/sample/v1", &[greedy_id, &s.top_k.to_le_bytes(), &s.unit.to_le_bytes()])
}

/// What the executors of a generation that ran `part` of the compute of the `whole` the limit allowed are paid out of the escrow.
pub fn early_stop_pay(escrow_net: u64, part: u64, whole: u64) -> u64 {
    if whole == 0 || part >= whole {
        return escrow_net;
    }
    ((escrow_net as u128 * part as u128) / whole as u128) as u64
}

/// The claim carried by a `SettleGen`.
fn tx_kind_claim(m: &InferTx) -> Option<infer::GenClaim> {
    match m {
        InferTx::SettleGen { claim, .. } => Some(claim.clone()),
        _ => None,
    }
}

pub fn commitment(root: &Hash, salt: &[u8; 32]) -> Hash {
    h("vearl/infer/commit/v1", &[root, salt])
}

pub fn infer_id(client: &PubKey, nonce: u64, model: &Hash, tokens: &[u32], k: u8) -> JobId {
    let mut t = Vec::with_capacity(tokens.len() * 4);
    for x in tokens {
        t.extend_from_slice(&x.to_le_bytes());
    }
    h("vearl/infer/job/v1", &[client, &nonce.to_le_bytes(), model, &t, &[k]])
}

/// Identifier of a generation job (it also commits to the length limit and the stop token).
pub fn infer_gen_id(client: &PubKey, nonce: u64, model: &Hash, tokens: &[u32], new: u32, eos: Option<u32>, k: u8) -> JobId {
    let mut t = Vec::with_capacity(tokens.len() * 4);
    for x in tokens {
        t.extend_from_slice(&x.to_le_bytes());
    }
    let e = eos.map_or([0u8; 5], |e| {
        let mut b = [1u8; 5];
        b[1..].copy_from_slice(&e.to_le_bytes());
        b
    });
    h("vearl/infer/gen-job/v1", &[client, &nonce.to_le_bytes(), model, &t, &new.to_le_bytes(), &e, &[k]])
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Duel {
    pub a: Vec<PubKey>,
    pub b: Vec<PubKey>,
    pub a_root: Hash,
    pub b_root: Hash,
    pub dispute: Dispute,
    pub at: u64,
    pub at_ts: u64,
    /// Set when the duel is a public challenge of an agreed result: the challenger (group `b`).
    pub challenge: bool,
    /// Blocks each side has used to answer (version 2)
    pub spent: [u64; 2],
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub enum InferStatus {
    Drawing { at: u64, tries: u8 },
    Committing { drawn: Vec<PubKey>, commits: BTreeMap<PubKey, Hash>, at: u64, at_ts: u64, tries: u8 },
    Revealing { commits: BTreeMap<PubKey, Hash>, reveals: BTreeMap<PubKey, Hash>, at: u64, at_ts: u64, tries: u8 },
    /// Groups of executors by trace root: `survivor` already won its duels, `queue` has the groups yet to face it.
    Disputing { survivor: Option<(Hash, Vec<PubKey>)>, queue: Vec<(Hash, Vec<PubKey>)>, duel: Box<Duel> },
    Agreed { root: Hash, workers: Vec<PubKey>, at: u64, at_ts: u64, challenge: Option<Box<Duel>> },
    /// Paid. The root and the executors stay, so that a client can still read and check its result.
    Settled { root: Hash, workers: Vec<PubKey> },
    Failed,
    Expired,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct InferJob {
    pub client: PubKey,
    pub model: Hash,
    /// The prompt. Emptied (memory of every node, for ever) once the job is over: only `n_tokens` stays.
    pub tokens: Vec<u32>,
    pub n_tokens: u32,
    /// How the tokens of a generation are chosen (None = greedy) and the seed of the draws (the job id).
    pub sampling: Option<Sampling>,
    pub seed: Hash,
    /// Generation: 0 = one forward pass, otherwise the most tokens to generate, and the stop token.
    pub gen: u32,
    pub eos: Option<u32>,
    pub k: u8,
    pub escrow_net: u64,
    pub deadline: u64,
    pub stake: u64,
    /// Stakes taken from the free bond of the executors (and of a challenger) while the job runs.
    pub locked: BTreeMap<PubKey, u64>,
    /// Stakes of the parties that lost: half goes to the winners, half is burned.
    pub pot: u64,
    pub excluded: BTreeSet<PubKey>,
    /// Public challenges accepted for this job so far (statistics: nothing limits them, see `challengers`).
    pub challenges: u32,
    /// The challengers that wait for their duel, by the root they claim. EVERY challenge filed during the window is heard, one after the other: with a limit, executors that
    /// published a wrong result could use it up themselves with challenges made to be lost, and lock the honest watchers out. A challenge that is lost does not open the
    /// window again, so holding a result back costs its author one stake per duel; one that wins does, because the new result has been checked by nobody else.
    pub challengers: Vec<(Hash, Vec<PubKey>)>,
    /// The program is of version 2.
    pub v2: bool,
    pub status: InferStatus,
}

fn bad<T>(m: &str) -> Result<T, String> {
    Err(m.to_string())
}

fn over(height: u64, ts: u64, at: u64, at_ts: u64, blocks: u64, secs: u64) -> bool {
    height > at + blocks && ts >= at_ts + secs
}

impl InferJob {
    /// A finished job no longer needs its prompt (up to 8 KB): without this, a flood of cheap jobs grows every node's memory for ever.
    fn release_tokens(&mut self) {
        self.tokens = Vec::new();
    }

    /// A generation computes one program run per token before it can commit: its commit and reveal phases are longer (1 + gen/32 times).
    pub fn phase_scale(&self) -> u64 {
        if self.v2 {
            return self.move_scale(); // every row is computed once: what counts is the length of the sequence
        }
        1 + self.gen as u64 / 32
    }

    /// A move of a dispute can need the run again: a long sequence (version 2) gets a longer time for it.
    pub fn move_scale(&self) -> u64 {
        if self.v2 { 1 + (self.n_tokens as u64 + self.gen as u64) / 4096 } else { 1 }
    }

    /// Who loses the duel by default now, if anybody: the sides whose answer is awaited and whose time is over. If the judgement itself is awaited, nobody gave the evidence: both.
    fn defaulted(&self, duel: &Duel, timing: &Timing, height: u64, ts: u64) -> Option<Loser> {
        let sc = self.move_scale();
        let waiting = duel.dispute.waiting_for();
        let late = |side: usize| {
            let blocks = (CLOCK_BLOCKS * sc).saturating_sub(duel.spent[side]).max(CLOCK_FLOOR * sc);
            over(height, ts, duel.at, duel.at_ts, blocks, timing.infer_move_secs() * sc)
        };
        let (a, b) = (waiting.contains(&Party::A), waiting.contains(&Party::B));
        match (a && late(0), b && late(1)) {
            (true, true) => Some(Loser::Both),
            (true, false) => Some(Loser::A),
            (false, true) => Some(Loser::B),
            _ if !a && !b && late(1) => Some(Loser::B),
            _ => None,
        }
    }

    /// Is the public challenge window of an agreed result still open? It lasts as long as the base window times `phase_scale`: re-running a generation of
    /// hundreds of tokens takes far longer than the 5 minutes of the base window, and a result that nobody has the time to check is a result that nobody can
    /// challenge (the executors themselves get `phase_scale` times longer phases to compute it).
    pub fn challenge_is_open(&self, timing: &Timing, height: u64, ts: u64, at: u64, at_ts: u64) -> bool {
        let s = self.phase_scale();
        !(height > at.saturating_add(CHALLENGE_WINDOW.saturating_mul(s)) && ts >= at_ts.saturating_add(timing.challenge_secs.saturating_mul(s)))
    }

    /// True when a `Close` transaction would do something now (a phase, a move or the deadline is overdue).
    pub fn overdue(&self, timing: &Timing, height: u64, ts: u64) -> bool {
        match &self.status {
            InferStatus::Drawing { .. } => height > self.deadline,
            InferStatus::Committing { at, at_ts, .. } | InferStatus::Revealing { at, at_ts, .. } => over(height, ts, *at, *at_ts, PHASE_BLOCKS * self.phase_scale(), timing.infer_phase_secs() * self.phase_scale()),
            InferStatus::Disputing { duel, .. } | InferStatus::Agreed { challenge: Some(duel), .. } => self.defaulted(duel, timing, height, ts).is_some(),
            _ => false,
        }
    }
}

impl Timing {
    /// Time to compute a trace, for the commit and the reveal phases.
    pub fn infer_phase_secs(&self) -> u64 {
        self.serve_secs.saturating_mul(5)
    }
    pub fn infer_move_secs(&self) -> u64 {
        self.serve_secs
    }
}

impl State {
    /// Called by the chain for every block it applies: the draw of the executors reads these hashes.
    pub fn record_block_hash(&mut self, height: u64, hash: Hash) {
        self.hashes.insert(height, hash);
        if height > MAX_HISTORY_HASHES {
            let cut = height - MAX_HISTORY_HASHES;
            self.hashes = self.hashes.split_off(&cut);
        }
    }

    /// Registers a model (genesis list of testnet 2): its program and weights root. The weights themselves are off chain.
    pub fn register_model(&mut self, program: Program, weights_root: Hash) -> Result<Hash, String> {
        program.shapes_for(1)?;
        let id = h("vearl/model/v1", &[&program.arch_hash(), &weights_root]);
        self.models.insert(id, ModelRec { program, weights_root });
        Ok(id)
    }

    pub(crate) fn infer_held(&self) -> u64 {
        let bonds: u64 = self.holders.values().map(|x| x.bond).sum();
        let jobs: u64 = self
            .infer
            .values()
            .map(|j| match j.status {
                InferStatus::Settled { .. } | InferStatus::Failed | InferStatus::Expired => 0,
                _ => j.escrow_net + j.locked.values().sum::<u64>() + j.pot,
            })
            .sum();
        bonds + jobs
    }

    fn unlock(&mut self, j: &mut InferJob, who: &PubKey) {
        if let Some(a) = j.locked.remove(who) {
            self.holders.entry(*who).or_default().bond += a;
        }
    }

    fn unlock_all(&mut self, j: &mut InferJob) {
        for w in j.locked.keys().cloned().collect::<Vec<_>>() {
            self.unlock(j, &w);
        }
    }

    fn seize(&mut self, j: &mut InferJob, who: &[PubKey]) {
        for w in who {
            if let Some(a) = j.locked.remove(w) {
                j.pot += a;
                self.rep.entry(*w).or_default().slashed += 1;
            }
        }
    }

    /// Nobody can be trusted with the result: the client is refunded, what is left of the stakes is returned, the pot is burned.
    fn infer_fail(&mut self, j: &mut InferJob, status: InferStatus) {
        self.credit(&j.client, j.escrow_net);
        j.escrow_net = 0;
        self.burned += j.pot;
        j.pot = 0;
        self.unlock_all(j);
        j.release_tokens();
        j.status = status;
    }

    fn infer_ctx(&self, j: &InferJob) -> Result<Ctx, String> {
        let m = self.models.get(&j.model).ok_or("unknown model")?;
        let c = Ctx::for_tokens(m.program.clone(), m.weights_root, j.tokens.clone())?;
        if j.gen > 0 {
            c.with_gen(j.gen, j.eos)?.with_sampling(j.sampling, j.seed)
        } else {
            Ok(c)
        }
    }

    /// The least escrow of a job (`gen` 0: one pass), and the largest one for which `k` executors can be drawn now: each one must have as much at stake as the job pays, so a job that offers
    /// more than their stakes waits for others until its deadline.
    pub fn infer_quote(&self, model: &Hash, prompt: usize, gen: u32, k: u8) -> Result<(u64, u64), String> {
        let mr = self.models.get(model).ok_or("unknown model")?;
        let longest = max_seq(&mr.program);
        if prompt == 0 || prompt.saturating_add(gen as usize) > longest || !(2..=MAX_K).contains(&k) {
            return Err(format!("1 to {longest} tokens in all, 2 or 3 executions"));
        }
        let floor = if gen == 0 { floor_price(&mr.program, prompt, k)? } else { floor_price_gen(&mr.program, prompt, gen, k)? };
        let mut bonds: Vec<u64> = self.holders.values().filter(|x| x.models.contains(model) && x.bond >= MIN_STAKE).map(|x| x.bond).collect();
        bonds.sort_unstable_by(|a, b| b.cmp(a));
        let most = bonds.get(k as usize - 1).map_or(0, |b| (*b as u128 * 10_000 / (10_000 - BURN_BPS) as u128) as u64);
        Ok((floor, most))
    }

    /// Creates a job (one pass when `gen` is 0, a generation otherwise).
    #[allow(clippy::too_many_arguments)]
    fn infer_submit(&mut self, from: &PubKey, nonce: u64, model: &Hash, tokens: &[u32], gen: u32, eos: Option<u32>, sampling: Option<Sampling>, k: u8, escrow: u64, deadline: u64, height: u64) -> Result<(), String> {
        let mr = self.models.get(model).ok_or("unknown model")?;
        let longest = max_seq(&mr.program);
        if tokens.is_empty() || tokens.len() > longest {
            return Err(format!("1 to {longest} tokens"));
        }
        if gen > 0 && (gen as usize > longest || tokens.len() + gen as usize > longest) {
            return Err(format!("the prompt and the generated tokens must fit in {longest}"));
        }
        if !(2..=MAX_K).contains(&k) {
            return bad("2 or 3 executions");
        }
        let floor = if gen == 0 { floor_price(&mr.program, tokens.len(), k)? } else { floor_price_gen(&mr.program, tokens.len(), gen, k)? };
        if escrow < floor {
            return Err(format!("escrow below the floor price of this job ({:.3} VRL: flat floor plus its compute)", floor as f64 / COIN as f64));
        }
        if deadline <= height {
            return bad("deadline in the past");
        }
        // a bad token would make the job impossible: refuse it now
        let ctx = Ctx::for_tokens(mr.program.clone(), mr.weights_root, tokens.to_vec())?;
        if gen > 0 {
            ctx.with_gen(gen, eos)?;
        }
        let mut id = if gen == 0 { infer_id(from, nonce, model, tokens, k) } else { infer_gen_id(from, nonce, model, tokens, gen, eos, k) };
        if let Some(s) = sampling {
            // a drawn generation is another job than the greedy one with the same parameters
            id = infer_sample_id(&id, &s);
        }
        if self.infer.contains_key(&id) {
            return bad("duplicate job");
        }
        let v2 = mr.program.version() == 2;
        self.debit(from, escrow)?;
        let burn = bps(escrow, BURN_BPS);
        self.burned += burn;
        let net = escrow - burn;
        self.infer.insert(
            id,
            InferJob { client: *from, model: *model, tokens: tokens.to_vec(), n_tokens: tokens.len() as u32, sampling, seed: id, gen, eos, k, escrow_net: net, deadline, stake: net.max(MIN_STAKE), locked: BTreeMap::new(), pot: 0, excluded: BTreeSet::new(), challenges: 0, challengers: vec![], v2, status: InferStatus::Drawing { at: height, tries: 0 } },
        );
        Ok(())
    }

    fn draw_executors(&self, j: &InferJob, seed: &Hash, id: &JobId) -> Result<Vec<PubKey>, String> {
        let mut cands: Vec<(PubKey, u64)> = self
            .holders
            .iter()
            .filter(|(pk, x)| x.models.contains(&j.model) && x.bond >= j.stake && **pk != j.client && !j.excluded.contains(*pk))
            .map(|(pk, x)| (*pk, x.bond))
            .collect();
        if cands.len() < j.k as usize {
            return bad("not enough holders of this model");
        }
        let mut out = vec![];
        for i in 0..j.k {
            let total: u128 = cands.iter().map(|c| c.1 as u128).sum();
            let r = h("vearl/infer/draw/v1", &[seed, id, &[i]]);
            let mut x = u128::from_le_bytes(r[..16].try_into().unwrap()) % total;
            let pos = cands.iter().position(|c| if x < c.1 as u128 { true } else { x -= c.1 as u128; false }).unwrap();
            out.push(cands.remove(pos).0);
        }
        Ok(out)
    }

    /// Starts the duels of the groups that revealed different roots, or agrees if there is a single root.
    fn infer_after_reveals(&mut self, id: &JobId, j: &mut InferJob, reveals: &BTreeMap<PubKey, Hash>, height: u64, ts: u64) -> Result<(), String> {
        let mut groups: Vec<(Hash, Vec<PubKey>)> = vec![];
        for (w, r) in reveals {
            match groups.iter_mut().find(|g| g.0 == *r) {
                Some(g) => g.1.push(*w),
                None => groups.push((*r, vec![*w])),
            }
        }
        if groups.len() == 1 {
            let (root, workers) = groups.remove(0);
            j.status = InferStatus::Agreed { root, workers, at: height, at_ts: ts, challenge: None };
            return Ok(());
        }
        let _ = id;
        self.infer_next_duel(j, None, groups, height, ts)
    }

    /// `survivor` faces the first group of `queue`; with no survivor the first two groups of the queue face each other.
    fn infer_next_duel(&mut self, j: &mut InferJob, survivor: Option<(Hash, Vec<PubKey>)>, mut queue: Vec<(Hash, Vec<PubKey>)>, height: u64, ts: u64) -> Result<(), String> {
        let (a, b) = match survivor {
            Some(s) if !queue.is_empty() => (s, queue.remove(0)),
            Some(s) => {
                j.status = InferStatus::Agreed { root: s.0, workers: s.1, at: height, at_ts: ts, challenge: None };
                return Ok(());
            }
            None if queue.len() >= 2 => {
                let a = queue.remove(0);
                (a, queue.remove(0))
            }
            None if queue.len() == 1 => {
                // a single group is left after the others lost: it is the only execution, which proves nothing: start over
                let g = queue.remove(0);
                self.infer_restart(j, g.1, height);
                return Ok(());
            }
            None => {
                self.infer_fail(j, InferStatus::Failed);
                return Ok(());
            }
        };
        let ctx = self.infer_ctx(j)?;
        let dispute = Dispute::new(ctx, a.0, b.0)?;
        j.status = InferStatus::Disputing { survivor: None, queue, duel: Box::new(Duel { a: a.1, b: b.1, a_root: a.0, b_root: b.0, dispute, at: height, at_ts: ts, challenge: false, spent: [0; 2] }) };
        Ok(())
    }

    /// Fewer than two independent executions are left: those that are left get their stake back and the job is drawn again.
    fn infer_restart(&mut self, j: &mut InferJob, innocents: Vec<PubKey>, height: u64) {
        for w in &innocents {
            self.unlock(j, w);
        }
        self.unlock_all(j);
        let tries = match j.status {
            InferStatus::Committing { tries, .. } | InferStatus::Revealing { tries, .. } => tries + 1,
            _ => 1,
        };
        if tries >= MAX_TRIES {
            self.infer_fail(j, InferStatus::Failed);
        } else {
            j.status = InferStatus::Drawing { at: height, tries };
        }
    }

    /// A duel is over. `survivor`/`queue` are the tournament in progress (empty for a public challenge).
    fn infer_duel_done(&mut self, j: &mut InferJob, loser: Loser, duel: &Duel, survivor: Option<(Hash, Vec<PubKey>)>, queue: Vec<(Hash, Vec<PubKey>)>, height: u64, ts: u64) -> Result<(), String> {
        let (lose_a, lose_b) = (loser != Loser::B, loser != Loser::A);
        if lose_a {
            self.seize(j, &duel.a);
        }
        if lose_b {
            self.seize(j, &duel.b);
        }
        if duel.challenge {
            // a = the agreed executors, b = the challengers of one root. Only a NEW result opens the window again.
            let InferStatus::Agreed { at, at_ts, .. } = j.status else { return bad("no result is being challenged") };
            let record = match (lose_a, lose_b) {
                (false, _) => Some((duel.a_root, duel.a.clone(), at, at_ts)),
                (true, false) => Some((duel.b_root, duel.b.clone(), height, ts)),
                _ if !j.challengers.is_empty() => {
                    let (root, w) = j.challengers.remove(0);
                    Some((root, w, height, ts))
                }
                _ => None,
            };
            let Some((root, workers, at, at_ts)) = record else {
                self.infer_fail(j, InferStatus::Failed);
                return Ok(());
            };
            return self.infer_next_challenge(j, root, workers, at, at_ts, height, ts);
        }
        let winner = match (lose_a, lose_b) {
            (false, true) => Some((duel.a_root, duel.a.clone())),
            (true, false) => Some((duel.b_root, duel.b.clone())),
            _ => None,
        };
        let _ = survivor;
        self.infer_next_duel(j, winner, queue, height, ts)
    }

    /// The result `root` of `workers` stands for now (its window started at `at`): the next challengers in the queue face it, if any.
    #[allow(clippy::too_many_arguments)]
    fn infer_next_challenge(&mut self, j: &mut InferJob, root: Hash, mut workers: Vec<PubKey>, at: u64, at_ts: u64, height: u64, ts: u64) -> Result<(), String> {
        let mut challenge = None;
        while challenge.is_none() && !j.challengers.is_empty() {
            let (r, group) = j.challengers.remove(0);
            if r == root {
                workers.extend(group); // they claimed what is now the result
                continue;
            }
            let dispute = Dispute::new(self.infer_ctx(j)?, root, r)?;
            challenge = Some(Box::new(Duel { a: workers.clone(), b: group, a_root: root, b_root: r, dispute, at: height, at_ts: ts, challenge: true, spent: [0; 2] }));
        }
        if let Some(d) = challenge.as_mut() {
            // a group further down the queue may claim the result too
            while let Some(i) = j.challengers.iter().position(|c| c.0 == root) {
                workers.extend(j.challengers.remove(i).1);
            }
            d.a = workers.clone();
        }
        j.status = InferStatus::Agreed { root, workers, at, at_ts, challenge };
        Ok(())
    }

    /// The game of a duel ended against `loser`. When a losing side has members that did not make the statement it lost by (`Dispute::blame`), only the one who made it
    /// pays and is put out: `None`, the game goes on without it. Otherwise the side(s) that really lost.
    fn infer_verdict(&mut self, j: &mut InferJob, duel: &mut Duel, loser: Loser) -> Result<Option<Loser>, String> {
        let (mut out, mut lost) = (vec![], [false; 2]);
        for (side, party, group) in [(0, Party::A, &mut duel.a), (1, Party::B, &mut duel.b)] {
            if loser == (if side == 0 { Loser::B } else { Loser::A }) {
                continue;
            }
            match duel.dispute.blame(party) {
                Some(w) if group.len() > 1 && group.contains(&w) => {
                    group.retain(|x| *x != w);
                    out.push(w);
                }
                _ => lost[side] = true,
            }
        }
        self.seize(j, &out);
        j.excluded.extend(out.iter().cloned());
        match lost {
            [true, true] => Ok(Some(Loser::Both)),
            [true, false] => Ok(Some(Loser::A)),
            [false, true] => Ok(Some(Loser::B)),
            _ => {
                duel.dispute.rewind(&out)?;
                Ok(None)
            }
        }
    }

    /// Enough holders can be drawn for this job now (a `Draw` sent without them is refused).
    pub fn infer_can_draw(&self, j: &InferJob) -> bool {
        self.holders.iter().filter(|(pk, x)| x.models.contains(&j.model) && x.bond >= j.stake && **pk != j.client && !j.excluded.contains(*pk)).count() >= j.k as usize
    }

    // LATE COPIES. `Draw`, `Close`, `Settle`, `Challenge` and the moves of a side of a dispute are sent by SEVERAL nodes for the same job: one of them does
    // the work. The others are accepted with NO effect, not refused: a refused transaction stays in the queues and holds back every later
    // transaction of its sender (nonces are a sequence) -- an executor then missed its commit window and lost its stake.
    pub(crate) fn apply_infer(&mut self, from: &PubKey, nonce: u64, m: &InferTx, height: u64, ts: u64) -> Result<(), String> {
        match m {
            InferTx::Hold { model, bond } => {
                if !self.models.contains_key(model) {
                    return bad("unknown model");
                }
                // no dust holders (audit 2026-12-21, B4): every entry stays in the state of every node and in the draw
                if *bond < MIN_STAKE && !self.holders.contains_key(from) {
                    return bad("a new holder needs a bond of at least 1 VRL");
                }
                self.debit(from, *bond)?;
                let hd = self.holders.entry(*from).or_default();
                hd.bond += bond;
                hd.models.insert(*model);
            }
            InferTx::Unhold { amount } => {
                let hd = self.holders.get_mut(from).ok_or("not a holder")?;
                hd.bond = hd.bond.checked_sub(*amount).ok_or("more than the free bond")?;
                self.credit(from, *amount);
            }
            InferTx::Submit { model, tokens, k, escrow, deadline } => self.infer_submit(from, nonce, model, tokens, 0, None, None, *k, *escrow, *deadline, height)?,
            InferTx::SubmitSample { model, tokens, new, eos, sampling, k, escrow, deadline } => {
                if *new == 0 {
                    return bad("a generation makes at least one token");
                }
                if !sampling.is_valid() {
                    return bad("sampling: top_k between 2 and 256, unit at least 1");
                }
                self.infer_submit(from, nonce, model, tokens, *new, *eos, Some(*sampling), *k, *escrow, *deadline, height)?
            }
            InferTx::SubmitGen { model, tokens, new, eos, k, escrow, deadline } => {
                if *new == 0 {
                    return bad("a generation makes at least one token");
                }
                self.infer_submit(from, nonce, model, tokens, *new, *eos, None, *k, *escrow, *deadline, height)?
            }
            InferTx::Draw { job } => {
                let mut j = self.infer.get(job).ok_or("unknown job")?.clone();
                let InferStatus::Drawing { at, tries } = j.status else { return Ok(()) }; // drawn already
                if height > j.deadline {
                    return bad("past the deadline: close the job");
                }
                if height < at + DRAW_DELAY {
                    return bad("too early: the seed block does not exist yet");
                }
                let seed = *self.hashes.get(&(at + DRAW_DELAY)).ok_or("the seed block is not known")?;
                let drawn = self.draw_executors(&j, &seed, job)?;
                for w in &drawn {
                    let hd = self.holders.get_mut(w).unwrap();
                    hd.bond -= j.stake;
                    j.locked.insert(*w, j.stake);
                }
                j.status = InferStatus::Committing { drawn, commits: BTreeMap::new(), at: height, at_ts: ts, tries };
                self.infer.insert(*job, j);
            }
            InferTx::Commit { job, c } => {
                let j = self.infer.get_mut(job).ok_or("unknown job")?;
                let sc = j.phase_scale();
                let InferStatus::Committing { drawn, commits, at, at_ts, .. } = &mut j.status else { return bad("the job is not collecting commitments") };
                if !drawn.contains(from) || commits.contains_key(from) {
                    return bad("not drawn, or already committed");
                }
                if over(height, ts, *at, *at_ts, PHASE_BLOCKS * sc, self.timing.infer_phase_secs() * sc) {
                    return bad("the commit phase is over");
                }
                commits.insert(*from, *c);
                if commits.len() == drawn.len() {
                    let (commits, tries) = match std::mem::replace(&mut j.status, InferStatus::Failed) {
                        InferStatus::Committing { commits, tries, .. } => (commits, tries),
                        _ => unreachable!(),
                    };
                    j.status = InferStatus::Revealing { commits, reveals: BTreeMap::new(), at: height, at_ts: ts, tries };
                }
            }
            InferTx::Reveal { job, root, salt } => {
                let mut j = self.infer.get(job).ok_or("unknown job")?.clone();
                let InferStatus::Revealing { commits, mut reveals, at, at_ts, tries } = j.status.clone() else { return bad("the job is not collecting reveals") };
                if over(height, ts, at, at_ts, PHASE_BLOCKS * j.phase_scale(), self.timing.infer_phase_secs() * j.phase_scale()) {
                    return bad("the reveal phase is over");
                }
                if commits.get(from) != Some(&commitment(root, salt)) || reveals.contains_key(from) {
                    return bad("no such commitment, or already revealed");
                }
                reveals.insert(*from, *root);
                if reveals.len() == commits.len() {
                    self.infer_after_reveals(job, &mut j, &reveals, height, ts)?;
                } else {
                    j.status = InferStatus::Revealing { commits, reveals, at, at_ts, tries };
                }
                self.infer.insert(*job, j);
            }
            InferTx::Close { job } => {
                let mut j = self.infer.get(job).ok_or("unknown job")?.clone();
                match j.status.clone() {
                    // "nothing is overdue": another node closed the phase first, so no effect (see LATE COPIES above)
                    InferStatus::Drawing { .. } => {
                        if height <= j.deadline {
                            return Ok(());
                        }
                        self.infer_fail(&mut j, InferStatus::Expired);
                    }
                    InferStatus::Committing { drawn, commits, at, at_ts, tries } => {
                        if !over(height, ts, at, at_ts, PHASE_BLOCKS * j.phase_scale(), self.timing.infer_phase_secs() * j.phase_scale()) {
                            return Ok(());
                        }
                        let silent: Vec<PubKey> = drawn.iter().filter(|w| !commits.contains_key(*w)).cloned().collect();
                        self.seize(&mut j, &silent);
                        j.excluded.extend(silent);
                        let ok: Vec<PubKey> = commits.keys().cloned().collect();
                        if ok.len() >= 2 {
                            j.status = InferStatus::Revealing { commits, reveals: BTreeMap::new(), at: height, at_ts: ts, tries };
                        } else {
                            j.status = InferStatus::Committing { drawn: ok.clone(), commits, at, at_ts, tries };
                            self.infer_restart(&mut j, ok, height);
                        }
                    }
                    InferStatus::Revealing { commits, reveals, at, at_ts, tries } => {
                        if !over(height, ts, at, at_ts, PHASE_BLOCKS * j.phase_scale(), self.timing.infer_phase_secs() * j.phase_scale()) {
                            return Ok(());
                        }
                        let silent: Vec<PubKey> = commits.keys().filter(|w| !reveals.contains_key(*w)).cloned().collect();
                        self.seize(&mut j, &silent);
                        j.excluded.extend(silent);
                        if reveals.len() >= 2 {
                            self.infer_after_reveals(job, &mut j, &reveals, height, ts)?;
                        } else {
                            j.status = InferStatus::Revealing { commits, reveals: reveals.clone(), at, at_ts, tries };
                            self.infer_restart(&mut j, reveals.keys().cloned().collect(), height);
                        }
                    }
                    InferStatus::Disputing { survivor, queue, mut duel } => {
                        let Some(loser) = j.defaulted(&duel, &self.timing, height, ts) else { return Ok(()) };
                        match self.infer_verdict(&mut j, &mut duel, loser)? {
                            Some(loser) => self.infer_duel_done(&mut j, loser, &duel, survivor, queue, height, ts)?,
                            None => {
                                (duel.at, duel.at_ts, duel.spent) = (height, ts, [0; 2]);
                                j.status = InferStatus::Disputing { survivor, queue, duel };
                            }
                        }
                    }
                    InferStatus::Agreed { root, at, at_ts, challenge: Some(mut duel), .. } => {
                        let Some(loser) = j.defaulted(&duel, &self.timing, height, ts) else { return Ok(()) };
                        match self.infer_verdict(&mut j, &mut duel, loser)? {
                            Some(loser) => self.infer_duel_done(&mut j, loser, &duel, None, vec![], height, ts)?,
                            None => {
                                (duel.at, duel.at_ts, duel.spent) = (height, ts, [0; 2]);
                                j.status = InferStatus::Agreed { root, workers: duel.a.clone(), at, at_ts, challenge: Some(duel) };
                            }
                        }
                    }
                    _ => return Ok(()), // over already
                }
                self.infer.insert(*job, j);
            }
            InferTx::Move { job, mv } => {
                let mut j = self.infer.get(job).ok_or("unknown job")?.clone();
                let (mut duel, survivor, queue, in_challenge) = match j.status.clone() {
                    InferStatus::Disputing { survivor, queue, duel } => (duel, survivor, queue, false),
                    InferStatus::Agreed { challenge: Some(duel), .. } => (duel, None, vec![], true),
                    _ => return Ok(()), // the dispute is over
                };
                let party = if duel.a.contains(from) {
                    Party::A
                } else if duel.b.contains(from) {
                    Party::B
                } else {
                    return bad("not a party of this dispute");
                };
                // a move the game refuses (the other node of this side made it first, or it answers a round that is over) changes nothing
                if duel.dispute.mv_by(party, from, mv.clone()).is_err() {
                    return Ok(());
                }
                duel.spent[if party == Party::A { 0 } else { 1 }] += height.saturating_sub(duel.at);
                duel.at = height;
                duel.at_ts = ts;
                let verdict = match duel.dispute.outcome() {
                    Some(loser) => {
                        let v = self.infer_verdict(&mut j, &mut duel, loser)?;
                        if v.is_none() {
                            duel.spent = [0; 2]; // the game goes back without a member of a side: the others do not pay for the time it used
                        }
                        v
                    }
                    None => None,
                };
                match verdict {
                    Some(loser) => self.infer_duel_done(&mut j, loser, &duel, survivor, queue, height, ts)?,
                    None => {
                        j.status = if in_challenge {
                            let InferStatus::Agreed { root, at, at_ts, .. } = j.status else { return bad("no result is being challenged") };
                            InferStatus::Agreed { root, workers: duel.a.clone(), at, at_ts, challenge: Some(duel) }
                        } else {
                            InferStatus::Disputing { survivor, queue, duel }
                        }
                    }
                }
                self.infer.insert(*job, j);
            }
            InferTx::Challenge { job, root } => {
                let mut j = self.infer.get(job).ok_or("unknown job")?.clone();
                // no result to challenge (yet or any more), or too late: no effect
                let InferStatus::Agreed { root: agreed, workers, at, at_ts, challenge } = j.status.clone() else { return Ok(()) };
                if !j.challenge_is_open(&self.timing, height, ts, at, at_ts) {
                    return Ok(());
                }
                if *root == agreed {
                    return bad("that is the agreed root");
                }
                if workers.contains(from) || *from == j.client || j.excluded.contains(from) || j.locked.contains_key(from) {
                    return bad("an executor, the client or a party of the job cannot challenge");
                }
                let hd = self.holders.get_mut(from).filter(|x| x.models.contains(&j.model) && x.bond >= j.stake).ok_or("only a holder of the model with enough bond can challenge")?;
                hd.bond -= j.stake;
                j.locked.insert(*from, j.stake);
                j.challenges = j.challenges.saturating_add(1);
                match challenge {
                    // the same claim as the one being heard: it joins that side
                    Some(mut duel) if duel.b_root == *root => {
                        duel.b.push(*from);
                        j.status = InferStatus::Agreed { root: agreed, workers, at, at_ts, challenge: Some(duel) };
                    }
                    Some(_) => match j.challengers.iter_mut().find(|c| c.0 == *root) {
                        Some(c) => c.1.push(*from),
                        None => j.challengers.push((*root, vec![*from])),
                    },
                    None => {
                        j.challengers.push((*root, vec![*from]));
                        self.infer_next_challenge(&mut j, agreed, workers, at, at_ts, height, ts)?;
                    }
                }
                self.infer.insert(*job, j);
            }
            InferTx::Settle { job } | InferTx::SettleGen { job, .. } => {
                let mut j = self.infer.get(job).ok_or("unknown job")?.clone();
                if matches!(j.status, InferStatus::Settled { .. } | InferStatus::Failed | InferStatus::Expired) {
                    return Ok(()); // the other executor settled it
                }
                let InferStatus::Agreed { root: agreed_root, workers, at, at_ts, challenge: None } = j.status.clone() else { return bad("nothing to settle") };
                if j.challenge_is_open(&self.timing, height, ts, at, at_ts) {
                    return bad("the challenge window is still open");
                }
                match &tx_kind_claim(m) {
                    None => {
                        if j.gen > 0 && j.eos.is_some() {
                            return bad("a generation with a stop token may be shorter than its limit: settle it with the claim");
                        }
                    }
                    Some(claim) => {
                        if j.gen == 0 {
                            return bad("only a generation job has a claim");
                        }
                        if !self.infer_ctx(&j)?.claim_is_well_formed(claim) || infer::gen_root(claim) != agreed_root {
                            return bad("the claim is not the one the agreed root commits to");
                        }
                        // the client pays for the steps that ran: the floor of n steps over the floor of the steps the limit allowed
                        let n = claim.tokens.len() as u32;
                        if n < j.gen {
                            let prog = &self.models.get(&j.model).ok_or("unknown model")?.program;
                            let (part, whole) = (floor_price_gen(prog, j.n_tokens as usize, n, j.k)?, floor_price_gen(prog, j.n_tokens as usize, j.gen, j.k)?);
                            let refund = j.escrow_net - early_stop_pay(j.escrow_net, part, whole);
                            self.credit(&j.client, refund);
                            j.escrow_net -= refund;
                        }
                    }
                }
                let n = workers.len() as u64;
                let share = j.escrow_net / n;
                let half = j.pot / 2;
                let bonus = half / n;
                for (i, w) in workers.iter().enumerate() {
                    let extra = if i == 0 { (j.escrow_net - share * n) + (half - bonus * n) } else { 0 };
                    self.credit(w, share + bonus + extra);
                    self.rep.entry(*w).or_default().done += 1;
                }
                self.burned += j.pot - half;
                j.escrow_net = 0;
                j.pot = 0;
                self.unlock_all(&mut j);
                j.release_tokens();
                j.status = InferStatus::Settled { root: agreed_root, workers: workers.clone() };
                self.infer.insert(*job, j);
            }
        }
        let _ = nonce;
        Ok(())
    }
}

impl InferStatus {
    pub fn name(&self) -> &'static str {
        match self {
            InferStatus::Drawing { .. } => "drawing",
            InferStatus::Committing { .. } => "committing",
            InferStatus::Revealing { .. } => "revealing",
            InferStatus::Disputing { .. } => "disputing",
            InferStatus::Agreed { challenge: None, .. } => "agreed",
            InferStatus::Agreed { challenge: Some(_), .. } => "challenged",
            InferStatus::Settled { .. } => "settled",
            InferStatus::Failed => "failed",
            InferStatus::Expired => "expired",
        }
    }

    /// The trace root the executors agreed on (a client opens its result against it).
    pub fn agreed_root(&self) -> Option<Hash> {
        match self {
            InferStatus::Agreed { root, .. } | InferStatus::Settled { root, .. } => Some(*root),
            _ => None,
        }
    }

    /// The executors of record once agreed.
    pub fn executors(&self) -> Vec<PubKey> {
        match self {
            InferStatus::Agreed { workers, .. } | InferStatus::Settled { workers, .. } => workers.clone(),
            _ => vec![],
        }
    }
}

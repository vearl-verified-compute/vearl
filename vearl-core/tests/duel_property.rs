//! The property the whole system rests on, tried on many random games: THE SIDE THAT COMPUTED RIGHT NEVER LOSES A DISPUTE, whatever the other side says, and the right side always has an answer that
//! the judge takes. The adversary has several wrong executions and the right one, mixes their answers, forges and replays messages, answers out of turn or stays silent.
//! Tried, not proved. `DUEL_GAMES=100000 cargo test --release --test duel_property` plays more games.
use rand::{rngs::StdRng, seq::SliceRandom, Rng, SeedableRng};
use std::sync::Arc;
use vearl_core::crypto::Hash;
use vearl_core::infer::*;

#[path = "support/infer_lm.rs"]
mod lm;
use lm::*;

const GEN: u32 = 4;

fn forged(rng: &mut StdRng, d: &Dispute, m: Option<&Move>) -> Move {
    let mut h = || -> Hash { rng.gen() };
    let (x, y, z) = (h(), h(), h());
    match rng.gen_range(0..9) {
        0 => Move::Children(x, y),
        1 => Move::TensorRoot(x),
        2 => Move::PrefixRoot(x),
        3 => Move::AttnRoots([x, y, z]),
        4 => Move::PrefixRoot(if rng.gen() { d.a_root } else { d.b_root }),
        5 => Move::Chunk((0..rng.gen_range(0..1100)).map(|_| rng.gen()).collect()),
        6 => Move::RowChunk((0..rng.gen_range(0..1100)).map(|_| rng.gen_range(-9..9)).collect()),
        _ => {
            // a real message with a few bytes changed
            let Some(m) = m else { return Move::TensorRoot(y) };
            let mut b = bincode::serialize(m).unwrap();
            for _ in 0..rng.gen_range(1..4) {
                let i = rng.gen_range(0..b.len());
                b[i] ^= 1 << rng.gen_range(0..8);
            }
            use bincode::Options;
            bincode::DefaultOptions::new().with_fixint_encoding().with_limit(1 << 20).deserialize(&b).unwrap_or(Move::TensorRoot(z))
        }
    }
}

fn play(model: Model, seed: u64, games: usize) -> [usize; 5] {
    let ops = model.program.ops.len();
    let (weights, model, prompt) = (Arc::new(model.weights_tree()), Arc::new(model), toks(5));
    let seed_of_job: Hash = [7; 32];
    let run = |gen, eos, sampling: Option<Sampling>, cheat| Prover::generate_sampled(model.clone(), weights.clone(), prompt.clone(), gen, eos, cheat, sampling.map(|s| (s, seed_of_job))).unwrap();
    let mut honest = run(GEN, None, None, None);
    let (mut eos, mut sampling) = (None, None);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut seen = [0usize; 5]; // decided by the judge, by silence, moves of the adversary taken, refused, longest game
    let mut pool: Vec<(Prover, bool)> = vec![];
    for game in 0..games {
        if game % 50 == 0 {
            // other wrong executions: one wrong value somewhere, or right steps and a wrong token
            pool.clear();
            sampling = rng.gen_bool(0.3).then(|| Sampling { top_k: 8, unit: 200 });
            let free = run(GEN, None, sampling, None);
            // a stop token that the right answer reaches, or not
            eos = rng.gen_bool(0.4).then(|| if rng.gen() { *free.claim().unwrap().tokens.choose(&mut rng).unwrap() } else { rng.gen_range(0..VOCAB as u32) });
            honest = run(GEN, eos, sampling, None);
            while pool.len() < 4 {
                // sometimes it goes past the stop token or the limit, stops too early, or draws its tokens another way
                let gen = if rng.gen_bool(0.15) { rng.gen_range(1..GEN + 2) } else { GEN };
                let (e, how) = (if rng.gen_bool(0.2) { None } else { eos }, if rng.gen_bool(0.1) { None } else { sampling });
                let mut p = run(gen, e, how, if rng.gen_bool(0.25) { None } else { Some((rng.gen_range(0..GEN as usize), rng.gen_range(0..ops))) });
                if rng.gen_bool(0.4) || p.root() == honest.root() {
                    let n = p.claim().unwrap().tokens.len();
                    p.lie_about_token(rng.gen_range(0..n), rng.gen_range(0..VOCAB as u32));
                }
                if p.root() != honest.root() {
                    pool.push((p, gen == GEN));
                }
            }
        }
        let main = rng.gen_range(0..pool.len());
        let bad_is_a = rng.gen();
        let (good, bad) = if bad_is_a { (Party::B, Party::A) } else { (Party::A, Party::B) };
        let ctx = Ctx::for_tokens(model.program.clone(), model.weights_root(), prompt.clone()).unwrap().with_sampling(sampling, seed_of_job).unwrap().with_gen(GEN, eos).unwrap();
        let (a, b) = if bad_is_a { (pool[main].0.root(), honest.root()) } else { (honest.root(), pool[main].0.root()) };
        let mut d = Dispute::new(ctx, a, b).unwrap();
        let (noise, first) = (*[0.0, 0.1, 0.5].choose(&mut rng).unwrap(), rng.gen_bool(0.5));
        let mut old: Vec<Move> = vec![];
        let mut turns = 0;
        let decided = loop {
            if let Some(l) = d.outcome() {
                break Some(l);
            }
            turns += 1;
            assert!(turns < 400, "game {game} of seed {seed}: no end");
            // out of turn, or before the honest side: nothing that is refused may change the game
            let go = |d: &mut Dispute, rng: &mut StdRng, old: &mut Vec<Move>, seen: &mut [usize; 5]| -> bool {
                for attempt in 0..6 {
                    // (an execution of another length has no tree of the right size to go on with after its claim)
                    let say = |(p, full): &(Prover, bool), d: &Dispute| (*full || matches!(d.phase, Phase::GenReveal { .. })).then(|| p.next_move(d, bad)).flatten();
                    let own = say(&pool[main], d);
                    let m = if rng.gen_bool(noise) || (attempt > 0 && own.is_none()) {
                        match rng.gen_range(0..4) {
                            0 => say(pool.choose(rng).unwrap(), d),
                            1 => honest.next_move(d, bad),
                            2 => old.choose(rng).cloned(),
                            _ => Some(forged(rng, d, own.as_ref())),
                        }
                    } else {
                        own
                    };
                    let Some(m) = m else { continue };
                    let before = bincode::serialize(&*d).unwrap();
                    match d.mv(bad, m.clone()) {
                        Ok(()) => {
                            seen[2] += 1;
                            old.push(m);
                            return true;
                        }
                        Err(_) => {
                            seen[3] += 1;
                            assert!(bincode::serialize(&*d).unwrap() == before, "a refused move changed the game");
                        }
                    }
                }
                false
            };
            let mut moved = false;
            if first && d.waiting_for().contains(&bad) {
                moved = go(&mut d, &mut rng, &mut old, &mut seen);
                if d.outcome().is_some() {
                    continue;
                }
            }
            if d.waiting_for().contains(&good) {
                // in a phase where either side may speak, the honest one answers in any case
                let m = honest.next_move(&d, good).unwrap_or_else(|| panic!("game {game} of seed {seed}: the honest side has nothing to say in {:?}", d.phase));
                d.mv(good, m).unwrap_or_else(|e| panic!("game {game} of seed {seed}: the answer of the honest side is refused: {e}"));
            } else if !moved && !go(&mut d, &mut rng, &mut old, &mut seen) {
                break None; // the adversary has nothing acceptable to say: it loses by its clock
            }
        };
        seen[4] = seen[4].max(turns);
        match decided {
            None => seen[1] += 1,
            Some(l) => {
                assert_eq!(l, if bad_is_a { Loser::A } else { Loser::B }, "game {game} of seed {seed}: the honest side lost");
                seen[0] += 1;
            }
        }
    }
    seen
}

fn both(v2: bool) {
    let games: usize = std::env::var("DUEL_GAMES").ok().and_then(|v| v.parse().ok()).unwrap_or(2000);
    let t = std::time::Instant::now();
    let hs: Vec<_> = (0..4u64)
        .map(|i| {
            std::thread::spawn(move || {
                let m = model();
                let m = if v2 { Model::new(m.program.fused().unwrap(), m.mats, m.tables) } else { m };
                play(m, 0xD0E1 + i, games / 4)
            })
        })
        .collect();
    let mut s = [0usize; 5];
    for h in hs {
        let x = h.join().expect("a game failed");
        (0..4).for_each(|i| s[i] += x[i]);
        s[4] = s[4].max(x[4]);
    }
    eprintln!("version {}: {games} games, {} decided by the judge, {} by silence; {} moves of the adversary taken, {} refused; at most {} turns; {:.1} s", if v2 { 2 } else { 1 }, s[0], s[1], s[2], s[3], s[4], t.elapsed().as_secs_f64());
    assert!(s[0] > games / 10 && s[3] > games / 10, "the games do not reach what they should test");
}

#[test]
fn the_right_side_never_loses_in_version_1() {
    both(false);
}
#[test]
fn the_right_side_never_loses_in_version_2() {
    both(true);
}

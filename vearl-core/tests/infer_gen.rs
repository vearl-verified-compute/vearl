//! Generation in ONE job (docs/24 section 15): an executor runs the program once per generated token and commits to the tokens and to the
//! Merkle root of its step roots. Two executors that disagree reveal their claims, walk down the step trees to the first step that differs,
//! and then play the ordinary game on that step; a wrong token with right steps is judged on the logits of the step.
use std::sync::Arc;
use vearl_core::crypto::*;
use vearl_core::infer::*;

#[path = "support/infer_lm.rs"]
mod lm;
use lm::*;

fn ctx(m: &Model, prompt: &[u32], gen: u32, eos: Option<u32>) -> Ctx {
    Ctx::for_tokens(m.program.clone(), m.weights_root(), prompt.to_vec()).unwrap().with_gen(gen, eos).unwrap()
}

fn prover(m: &Model, prompt: &[u32], gen: u32, eos: Option<u32>, cheat: Option<(usize, usize)>) -> Prover {
    Prover::generate(Arc::new(m.clone()), Arc::new(m.weights_tree()), prompt.to_vec(), gen, eos, cheat).unwrap()
}

/// Both parties play with what they computed until the dispute is over.
fn play(c: Ctx, pa: &Prover, pb: &Prover) -> (Loser, usize) {
    let mut d = Dispute::new(c, pa.root(), pb.root()).unwrap();
    for round in 0..10_000 {
        if let Some(l) = d.outcome() {
            return (l, round);
        }
        for party in d.waiting_for() {
            let pr = if party == Party::A { pa } else { pb };
            if let Some(mv) = pr.next_move(&d, party) {
                d.mv(party, mv).unwrap();
                break;
            }
        }
    }
    panic!("the dispute does not end");
}

#[test]
fn a_generation_is_deterministic_and_stops_at_the_stop_token() {
    let m = model();
    let prompt = toks(5);
    let a = prover(&m, &prompt, 6, None, None);
    let b = prover(&m, &prompt, 6, None, None);
    assert_eq!(a.root(), b.root());
    let ca = a.claim().unwrap();
    assert_eq!(ca.tokens.len(), 6);
    // a stop token ends the generation where it first comes up
    let eos = ca.tokens[2];
    let first = ca.tokens.iter().position(|t| *t == eos).unwrap();
    let s = prover(&m, &prompt, 6, Some(eos), None);
    assert_eq!(s.claim().unwrap().tokens, ca.tokens[..=first].to_vec());
    assert_ne!(s.root(), a.root());
    // step 0 is the ordinary one-pass job on the prompt
    let one = run_input(&m, &Input::Tokens(prompt.clone()), &mut |_, _, v| v).unwrap();
    assert_eq!(argmax(one.last().unwrap()), ca.tokens[0]);
    // the claims are what the contexts accept
    let c = ctx(&m, &prompt, 6, None);
    assert!(c.claim_is_well_formed(ca));
    let mut short = ca.clone();
    short.tokens.truncate(3);
    assert!(!c.claim_is_well_formed(&short), "shorter than the limit without a stop token");
    let c_eos = ctx(&m, &prompt, 6, Some(eos));
    let mut past = s.claim().unwrap().clone();
    past.tokens.push(1);
    assert!(!c_eos.claim_is_well_formed(&past), "a token after the stop token");
}

#[test]
fn a_generation_of_a_model_that_was_checked_at_load_is_the_same_generation() {
    // `generate_checked` skips the check of the model (a worker checked it when it loaded it): the steps, the tokens and the root are the same ones
    let m = model();
    m.check().unwrap();
    let prompt = toks(5);
    let (model, w) = (Arc::new(m.clone()), Arc::new(m.weights_tree()));
    let a = Prover::generate(model.clone(), w.clone(), prompt.clone(), 6, None, None).unwrap();
    let b = Prover::generate_checked(model, w, prompt, 6, None, None, None).unwrap();
    assert_eq!(a.root(), b.root());
    assert_eq!(a.claim().unwrap().tokens, b.claim().unwrap().tokens);
}

#[test]
fn a_model_that_does_not_check_is_refused_by_generate() {
    // the checked entry point refuses a model whose data is not what its program says (generate_checked is for models that passed `check`)
    let mut m = model();
    m.tables[0][0] = i16::MIN; // a forbidden value in a table
    let w = Arc::new(m.weights_tree());
    assert!(Prover::generate(Arc::new(m), w, toks(3), 2, None, None).is_err());
}

#[test]
fn a_cheater_at_any_step_and_operation_loses() {
    let m = model();
    let prompt = toks(5);
    let honest = prover(&m, &prompt, 5, None, None);
    for (step, op) in [(0usize, 2usize), (1, 9), (2, 13), (3, 17), (4, 18), (2, 0)] {
        let cheat = prover(&m, &prompt, 5, None, Some((step, op)));
        assert_ne!(cheat.root(), honest.root(), "the cheat changed nothing at step {step} op {op}");
        let (l, rounds) = play(ctx(&m, &prompt, 5, None), &honest, &cheat);
        assert_eq!(l, Loser::B, "cheater at step {step} op {op} must lose (honest is A)");
        let (l2, _) = play(ctx(&m, &prompt, 5, None), &cheat, &honest);
        assert_eq!(l2, Loser::A, "same with the sides exchanged");
        assert!(rounds < 200, "{rounds} rounds");
    }
}

#[test]
fn a_wrong_token_on_right_steps_is_judged_on_the_logits() {
    let m = model();
    let prompt = toks(5);
    let honest = prover(&m, &prompt, 5, None, None);
    let truth = honest.claim().unwrap().tokens.clone();
    let mut liar = prover(&m, &prompt, 5, None, None);
    liar.lie_about_token(1, (truth[1] + 1) % VOCAB as u32);
    assert_ne!(liar.root(), honest.root());
    let (l, _) = play(ctx(&m, &prompt, 5, None), &honest, &liar);
    assert_eq!(l, Loser::B);
    let (l, _) = play(ctx(&m, &prompt, 5, None), &liar, &honest);
    assert_eq!(l, Loser::A);
}

#[test]
fn a_claim_that_is_not_the_roots_preimage_is_refused_and_a_third_party_cannot_make_a_group_lose() {
    let m = model();
    let prompt = toks(5);
    let a = prover(&m, &prompt, 4, None, None);
    let b = prover(&m, &prompt, 4, None, Some((1, 9)));
    let mut d = Dispute::new(ctx(&m, &prompt, 4, None), a.root(), b.root()).unwrap();
    // a claim that belongs to the other root, or an invented one, is refused (nobody is made to lose by it)
    assert!(d.mv(Party::A, Move::Gen(b.claim().unwrap().clone())).is_err());
    let mut fake = a.claim().unwrap().clone();
    fake.tokens.push(3);
    assert!(d.mv(Party::A, Move::Gen(fake)).is_err());
    assert!(d.outcome().is_none());
    // the right claims go through, once each
    d.mv(Party::A, Move::Gen(a.claim().unwrap().clone())).unwrap();
    assert!(d.mv(Party::A, Move::Gen(a.claim().unwrap().clone())).is_err());
    d.mv(Party::B, Move::Gen(b.claim().unwrap().clone())).unwrap();
    assert!(matches!(d.phase, Phase::Steps(_)) || matches!(d.phase, Phase::Trace(_)) || matches!(d.phase, Phase::TensorRoots { .. }));
}

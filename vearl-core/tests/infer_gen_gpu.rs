//! A generation whose steps run lean on the card (the trace stays there, the rows of the earlier tokens are the ones the card kept) is the generation of the CPU, and an
//! honest executor of this kind wins every dispute against a cheater and loses to nobody honest. Needs an NVIDIA GPU
//! (`cargo test --release --features gpu --test infer_gen_gpu`).
#![cfg(feature = "gpu")]
use std::sync::Arc;
use vearl_core::infer::*;

#[path = "support/infer_lm.rs"]
mod lm;
use lm::*;

fn ctx(m: &Model, prompt: &[u32], gen: u32) -> Ctx {
    Ctx::for_tokens(m.program.clone(), m.weights_root(), prompt.to_vec()).unwrap().with_gen(gen, None).unwrap()
}

fn play(c: Ctx, pa: &Prover, pb: &Prover) -> Loser {
    let mut d = Dispute::new(c, pa.root(), pb.root()).unwrap();
    for _ in 0..10_000 {
        if let Some(l) = d.outcome() {
            return l;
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
fn a_lean_generation_on_the_card_wins_against_cheaters_and_agrees_with_the_cpu() {
    let cpu = model();
    let mut g = model();
    let on = g.accelerate().unwrap();
    assert!(on.starts_with("GPU"), "{on}");
    let (cpu, gpu) = (Arc::new(cpu), Arc::new(g));
    let w = Arc::new(cpu.weights_tree());
    let prompt = toks(5);
    let before = vearl_core::int16gpu::dev_prefix_runs();
    let honest = Prover::generate(gpu.clone(), w.clone(), prompt.clone(), 5, None, None).unwrap();
    assert!(vearl_core::int16gpu::dev_prefix_runs() > before, "the steps did not use the run the card kept");
    let reference = Prover::generate(cpu.clone(), w.clone(), prompt.clone(), 5, None, None).unwrap();
    assert_eq!(honest.root(), reference.root());
    assert_eq!(honest.claim().unwrap().tokens, reference.claim().unwrap().tokens);
    for (step, op) in [(0usize, 2usize), (1, 9), (2, 13), (3, 17), (4, 18), (2, 0)] {
        let cheat = Prover::generate(cpu.clone(), w.clone(), prompt.clone(), 5, None, Some((step, op))).unwrap();
        assert_ne!(cheat.root(), honest.root(), "step {step} op {op}");
        assert_eq!(play(ctx(&cpu, &prompt, 5), &honest, &cheat), Loser::B, "the cheater at step {step} op {op} loses");
        assert_eq!(play(ctx(&cpu, &prompt, 5), &cheat, &honest), Loser::A, "same with the sides exchanged");
    }
    // a wrong token on right steps
    let truth = honest.claim().unwrap().tokens.clone();
    let mut liar = Prover::generate(cpu.clone(), w.clone(), prompt.clone(), 5, None, None).unwrap();
    liar.lie_about_token(1, (truth[1] + 1) % VOCAB as u32);
    assert_eq!(play(ctx(&cpu, &prompt, 5), &honest, &liar), Loser::B);
}

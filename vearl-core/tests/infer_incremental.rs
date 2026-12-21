//! A generation step may reuse the run of the step before it (the rows of the earlier tokens are the same values): the result must be cell for
//! cell the one of a full run, for every length, and the executors of a generation must keep agreeing with a full recomputation.
use vearl_core::infer::*;

#[path = "support/infer_lm.rs"]
mod lm;
use lm::*;

#[test]
fn an_incremental_step_equals_a_full_run_at_every_length() {
    let m = model();
    let ids = toks(14);
    let mut prev: Option<Vec<Vec<i16>>> = None;
    for t in 1..=ids.len() {
        let full = run_input(&m, &Input::Tokens(ids[..t].to_vec()), &mut |_, _, v| v).unwrap();
        if let Some(p) = &prev {
            let shapes = m.program.shapes_for(t - 1).unwrap();
            let pv = Prev { tensors: p, shapes };
            let inc = run_input_inc(&m, &Input::Tokens(ids[..t].to_vec()), &mut |_, _, v| v, Some(&pv)).unwrap();
            assert_eq!(inc.len(), full.len());
            for (k, (a, b)) in inc.iter().zip(&full).enumerate() {
                assert!(a == b, "length {t}: operation {k} ({:?}) differs", m.program.ops[k]);
            }
        }
        prev = Some(full);
    }
}

#[test]
fn a_wrong_previous_run_is_not_silently_trusted_when_the_shapes_do_not_match() {
    // a previous run of the wrong length (not one token shorter) must not be used: the result stays the full run
    let m = model();
    let ids = toks(9);
    let full = run_input(&m, &Input::Tokens(ids.clone()), &mut |_, _, v| v).unwrap();
    let old = run_input(&m, &Input::Tokens(ids[..5].to_vec()), &mut |_, _, v| v).unwrap();
    let pv = Prev { tensors: &old, shapes: m.program.shapes_for(5).unwrap() };
    let inc = run_input_inc(&m, &Input::Tokens(ids), &mut |_, _, v| v, Some(&pv)).unwrap();
    assert!(inc == full);
}

#[test]
fn the_trace_of_a_step_that_reuses_the_leaves_before_is_the_trace_of_a_full_hashing() {
    // lengths up to 39: the tensors hold two or more chunks of 1,024 values, so some leaves really are reused
    let m = model();
    let ids = toks(39);
    let mut prev: Option<Trace> = None;
    for t in 1..=ids.len() {
        let full = run_input(&m, &Input::Tokens(ids[..t].to_vec()), &mut |_, _, v| v).unwrap();
        let fresh = Trace::new(full.clone());
        if let Some(p) = &prev {
            let inc = Trace::after(full.clone(), p, &m, t, t - 1).unwrap();
            assert_eq!(inc.roots, fresh.roots, "length {t}");
            assert_eq!(inc.root(), fresh.root(), "length {t}");
        }
        prev = Some(fresh);
    }
}

#[test]
fn a_trace_of_the_wrong_program_is_refused_by_the_incremental_hashing() {
    let m = model();
    let ids = toks(5);
    let full = run_input(&m, &Input::Tokens(ids.clone()), &mut |_, _, v| v).unwrap();
    let before = Trace::new(run_input(&m, &Input::Tokens(ids[..4].to_vec()), &mut |_, _, v| v).unwrap());
    let mut cut = full.clone();
    cut.pop();
    assert!(Trace::after(cut, &before, &m, 5, 4).is_err());
}

//! Hostile numbers in the inference requests a node answers (audit: with `overflow-checks` an unchecked `lo + len` is a panic).
//! A worker opens spans of its trace for anybody who asks (`GetInferSpan`): no pair (lo, len) may panic it.
use std::sync::Arc;
use vearl_core::infer::*;

#[path = "support/infer_lm.rs"]
mod lm;
use lm::*;

#[test]
fn opening_a_span_with_hostile_bounds_is_refused_not_a_panic() {
    let m = model();
    let prompt = toks(5);
    let p = Prover::generate(Arc::new(m.clone()), Arc::new(m.weights_tree()), prompt, 2, None, None).unwrap();
    // the honest span works
    assert!(p.open_span(0, 0, 1).is_ok());
    let huge = [usize::MAX, usize::MAX - 1, usize::MAX / 2, 1 << 63, 1 << 40, u32::MAX as usize];
    for op in [0usize, 1, 5, 1 << 20, usize::MAX] {
        for &lo in &huge {
            for &len in &huge {
                assert!(p.open_span(op, lo, len).is_err(), "op {op} lo {lo} len {len}");
            }
        }
        assert!(p.open_span(op, 0, 0).is_err());
        assert!(p.open_span(op, 0, usize::MAX).is_err());
        assert!(p.open_span(op, usize::MAX, 1).is_err());
        assert!(p.open_span(op, usize::MAX, 2).is_err());
    }
}

#[test]
fn random_span_requests_never_panic_and_every_accepted_one_is_inside_the_tensor() {
    use rand::{rngs::StdRng, Rng, SeedableRng};
    let m = model();
    let p = Prover::generate(Arc::new(m.clone()), Arc::new(m.weights_tree()), toks(5), 2, None, None).unwrap();
    let mut rng = StdRng::seed_from_u64(77);
    let mut accepted = 0;
    for _ in 0..20_000 {
        let big = |r: &mut StdRng| match r.gen_range(0..4) {
            0 => r.gen_range(0..16usize),
            1 => r.gen_range(0..5000usize),
            2 => r.gen::<usize>(),
            _ => usize::MAX - r.gen_range(0..4usize),
        };
        let (op, lo, len) = (rng.gen_range(0..40usize), big(&mut rng), big(&mut rng));
        if let Ok(Opening::Tensor { chunks, .. }) = p.open_span(op, lo, len) {
            accepted += 1;
            assert!(!chunks.is_empty());
            assert!(chunks.len() <= len / CHUNK + 2, "a span opens only the chunks that cover it");
        }
    }
    assert!(accepted > 100, "the test must reach valid spans ({accepted})");
}

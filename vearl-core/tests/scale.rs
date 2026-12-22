//! What a block costs a node when the state is large. `cargo test --release --test scale -- --ignored --nocapture` prints the times; the default test checks the values.
use ed25519_dalek::SigningKey;
use std::time::Instant;
use vearl_core::chain::*;
use vearl_core::crypto::*;
use vearl_core::state::*;
use vearl_core::types::*;
use vearl_core::work::*;

fn key(seed: u8) -> SigningKey {
    SigningKey::from_bytes(&[seed; 32])
}
fn chain(accounts: u64) -> Chain {
    let mut alloc = vec![(pubkey(&key(1)), 1_000_000 * COIN)];
    alloc.extend((0..accounts).map(|i| (*blake3::hash(&i.to_le_bytes()).as_bytes(), COIN)));
    Chain::genesis(WorkParams::TESTNET, &alloc, 1_000, u64::MAX / 64)
}
fn step(c: &mut Chain, txs: u64) -> (f64, f64) {
    let from = key(1);
    let n0 = c.state.accounts[&pubkey(&from)].nonce;
    let txs = (0..txs).map(|i| SignedTx::new(Tx { from: pubkey(&from), nonce: n0 + i, fee: 1, kind: TxKind::Transfer { to: [i as u8 + 1; 32], amount: COIN } }, &from)).collect();
    let ts = c.tip_ts() + BLOCK_TIME;
    let t = Instant::now();
    let b = c.mine(&key(2), WorkClass::Native, None, txs, ts).unwrap().block;
    let mined = t.elapsed().as_secs_f64();
    let t = Instant::now();
    c.validate_and_apply(b).unwrap();
    (mined, t.elapsed().as_secs_f64())
}

/// The root of the accounts, however it is computed, is the root of the list written out in full.
#[test]
fn the_accounts_root_is_the_one_of_the_whole_list() {
    let mut c = chain(300);
    for k in 0..12 {
        step(&mut c, k * 3 % 7);
        let live: Vec<_> = c.state.accounts.iter().filter(|(_, a)| a.balance != 0 || a.nonce != 0).collect();
        let mut leaves = vec![account_count_leaf(live.len())];
        leaves.extend(live.iter().enumerate().map(|(i, (pk, a))| account_leaf(i, pk, a.balance, a.nonce)));
        assert_eq!(c.state.accounts_root(), MerkleTree::new(leaves).root(), "block {k}");
    }
}

#[test]
#[ignore]
fn time_of_a_block_by_number_of_accounts() {
    for n in [1_000u64, 100_000, 1_000_000] {
        let mut c = chain(n);
        step(&mut c, 20);
        let r: Vec<(f64, f64)> = (0..3).map(|_| step(&mut c, 20)).collect();
        println!("{n} accounts: validation of a block {:.1} ms", 1000.0 * r.iter().map(|x| x.1).fold(f64::MAX, f64::min));
    }
}

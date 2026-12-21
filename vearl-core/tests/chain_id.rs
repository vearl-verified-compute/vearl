//! A transaction signature names the chain (docs/07, audit S1): a transaction signed for one chain is refused by every other one,
//! including the very same account with the very same nonce (replay between a testnet and the mainnet, or between two testnets).
use ed25519_dalek::SigningKey;
use vearl_core::crypto::*;
use vearl_core::state::*;
use vearl_core::types::*;
use vearl_core::work::WorkParams;

fn key(seed: u8) -> SigningKey {
    SigningKey::from_bytes(&[seed; 32])
}

fn state(chain_id: Hash) -> State {
    let mut s = State::default();
    s.chain_id = chain_id;
    s.accounts.entry(pubkey(&key(1))).or_default().balance = 100 * COIN;
    s
}

fn transfer(nonce: u64) -> Tx {
    Tx { from: pubkey(&key(1)), nonce, fee: 0, kind: TxKind::Transfer { to: pubkey(&key(2)), amount: COIN } }
}

#[test]
fn a_signature_made_for_another_chain_is_refused() {
    let (a, b) = ([1u8; 32], [2u8; 32]);
    let p = WorkParams::TESTNET;
    let miner = pubkey(&key(9));
    let for_a = SignedTx::new_on(&a, transfer(0), &key(1));
    // accepted on its own chain
    assert!(state(a).apply_tx(&for_a, 1, 1, &miner, &p).is_ok());
    // the same bytes on another chain, and on a chain without identifier, are refused
    assert_eq!(state(b).apply_tx(&for_a, 1, 1, &miner, &p), Err("bad signature".into()));
    assert_eq!(state([0u8; 32]).apply_tx(&for_a, 1, 1, &miner, &p), Err("bad signature".into()));
    // and a transaction signed without any chain (the testnet-1 format) is refused by a real chain
    let unbound = SignedTx::new(transfer(0), &key(1));
    assert_eq!(state(a).apply_tx(&unbound, 1, 1, &miner, &p), Err("bad signature".into()));
}

#[test]
fn the_chain_id_of_a_node_is_its_genesis_hash() {
    // two genesis configurations that differ by one allocation give two chains that cannot replay each other's transactions
    use vearl_core::chain::Chain;
    use vearl_core::net::genesis_hash;
    let mk = |extra: u64| {
        let alloc = vec![(pubkey(&key(1)), 100 * COIN), (pubkey(&key(3)), extra)];
        vearl_core::chain::GenesisConfig { params: WorkParams::TESTNET, alloc, ts: 1, target: u64::MAX, timing: Default::default(), retarget: Default::default(), models: vec![] }
    };
    let (g1, g2) = (mk(1), mk(2));
    let (c1, c2) = (Chain::from_config(&g1), Chain::from_config(&g2));
    assert_eq!(c1.state.chain_id, genesis_hash(&g1));
    assert_ne!(c1.state.chain_id, c2.state.chain_id);
}

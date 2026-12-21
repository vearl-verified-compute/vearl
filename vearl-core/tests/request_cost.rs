//! Where the time of a transaction sent to a node goes: a request by itself (new connection, Noise handshake, one small reply) against a request
//! that carries a transaction. Run with `cargo test --release --test request_cost -- --nocapture`.
use ed25519_dalek::SigningKey;
use std::time::Instant;
use vearl_core::chain::*;
use vearl_core::crypto::*;
use vearl_core::net::*;
use vearl_core::state::*;
use vearl_core::types::*;

#[test]
fn a_transaction_costs_the_node_about_as_much_as_a_status_request() {
    // one transaction per sender (a sender may hold only MEMPOOL_PER_SENDER places)
    let keys: Vec<SigningKey> = (0..200u8).map(|i| SigningKey::from_bytes(&[i.wrapping_add(7); 32])).collect();
    let mut g = devnet_genesis();
    g.alloc.extend(keys.iter().map(|k| (pubkey(k), 10 * COIN)));
    let node = spawn_node(NodeConfig { genesis: g, listen: "127.0.0.1:0".into(), peers: vec![], mine_key: None, use_gpu: false, log: false, worker: None, data_dir: None }).unwrap();
    let id = node.shared.node.lock().unwrap().chain.state.chain_id;
    let n = 200;
    let t = Instant::now();
    for _ in 0..n {
        request(&node.addr, &Msg::GetStatus).unwrap();
    }
    let status_ms = t.elapsed().as_secs_f64() * 1000.0 / n as f64;
    let txs: Vec<SignedTx> = keys.iter().map(|k| SignedTx::new_on(&id, Tx { from: pubkey(k), nonce: 0, fee: 0, kind: TxKind::Transfer { to: [9; 32], amount: 1 } }, k)).collect();
    let t = Instant::now();
    for tx in txs {
        let r = request(&node.addr, &Msg::NewTx(tx)).unwrap();
        assert!(matches!(r, Msg::Ack { ok: true, .. }), "{r:?}");
    }
    let tx_ms = t.elapsed().as_secs_f64() * 1000.0 / n as f64;
    println!("a status request: {status_ms:.2} ms, a transaction: {tx_ms:.2} ms (connection, handshake and reply included)");
    assert!(tx_ms < status_ms * 5.0 + 20.0, "a transaction must not cost much more than a bare request");
    node.stop();
}

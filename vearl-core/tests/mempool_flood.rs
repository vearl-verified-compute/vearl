//! Mempool flooding (audit S3): a few dozen funded keys sending transactions with no fee used to fill the 5,000 places of the mempool for good, and
//! every other sender was refused ("mempool full"). A full mempool now makes room for a better transaction, and a block takes one transaction per sender
//! per round.
use ed25519_dalek::SigningKey;
use vearl_core::chain::*;
use vearl_core::crypto::*;
use vearl_core::net::*;
use vearl_core::state::*;
use vearl_core::types::*;

const FLOODERS: u8 = 90; // 90 x 64 = 5,760 places wanted for 5,000
const LEGIT: u8 = 200;
const RICH: u8 = 201;

fn key(s: u8) -> SigningKey {
    SigningKey::from_bytes(&[s; 32])
}

fn send(node: &NodeHandle, k: &SigningKey, nonce: u64, fee: u64) -> Msg {
    let id = node.shared.node.lock().unwrap().chain.state.chain_id;
    let tx = Tx { from: pubkey(k), nonce, fee, kind: TxKind::Transfer { to: [9; 32], amount: 1 } };
    request(&node.addr, &Msg::NewTx(SignedTx::new_on(&id, tx, k))).unwrap()
}

fn ok(m: &Msg) -> bool {
    matches!(m, Msg::Ack { ok: true, .. })
}

fn full_node() -> NodeHandle {
    let mut g = devnet_genesis();
    g.alloc.extend((0..FLOODERS).map(|s| (pubkey(&key(s)), 10 * COIN)));
    g.alloc.extend([(pubkey(&key(LEGIT)), 10 * COIN), (pubkey(&key(RICH)), 10 * COIN)]);
    // no mining: the transactions stay in the mempool
    let node = spawn_node(NodeConfig { genesis: g, listen: "127.0.0.1:0".into(), peers: vec![], mine_key: None, use_gpu: false, log: false, worker: None, data_dir: None }).unwrap();
    let mut accepted = 0;
    'fill: for nonce in 0..MEMPOOL_PER_SENDER as u64 {
        for s in 0..FLOODERS {
            if ok(&send(&node, &key(s), nonce, 0)) {
                accepted += 1;
            }
            if accepted >= MEMPOOL_MAX {
                break 'fill;
            }
        }
    }
    assert_eq!(node.shared.node.lock().unwrap().mempool.len(), MEMPOOL_MAX, "the flood fills the mempool");
    node
}

#[test]
fn a_full_mempool_still_takes_a_sender_who_holds_no_place() {
    let node = full_node();
    // a flooder is refused (it holds as many places as the others, no fee), a newcomer with no pending transaction is not
    let flooder_next = node.shared.node.lock().unwrap().mempool.iter().filter(|t| t.tx.from == pubkey(&key(0))).count() as u64;
    if flooder_next < MEMPOOL_PER_SENDER as u64 {
        assert!(!ok(&send(&node, &key(0), flooder_next, 0)), "a sender that already holds many places does not push the others out");
    }
    assert!(ok(&send(&node, &key(LEGIT), 0, 0)), "a sender with no pending transaction gets a place");
    let n = node.shared.node.lock().unwrap();
    assert_eq!(n.mempool.len(), MEMPOOL_MAX);
    // the victim was the last transaction of the busiest sender: every sender's nonces still follow each other
    let mut last: std::collections::HashMap<PubKey, Vec<u64>> = Default::default();
    for t in &n.mempool {
        last.entry(t.tx.from).or_default().push(t.tx.nonce);
    }
    for (_, mut v) in last {
        v.sort();
        assert!(v.iter().enumerate().all(|(i, x)| *x == i as u64), "a hole in a sender's nonces: {v:?}");
    }
    drop(n);
    node.stop();
}

#[test]
fn a_better_fee_takes_the_place_of_a_free_transaction() {
    let node = full_node();
    assert!(ok(&send(&node, &key(RICH), 0, 1_000)), "a transaction that pays takes a place");
    assert_eq!(node.shared.node.lock().unwrap().mempool.len(), MEMPOOL_MAX);
    node.stop();
}

#[test]
fn a_block_takes_one_transaction_per_sender_per_round() {
    let node = full_node();
    assert!(ok(&send(&node, &key(LEGIT), 0, 0)));
    let n = node.shared.node.lock().unwrap();
    let txs = select_txs(&n, &pubkey(&key(250)), n.chain.tip_ts() + BLOCK_TIME);
    assert!(txs.len() >= 91 && txs.len() <= 200, "{}", txs.len());
    // the first round holds the first transaction of each of the 91 senders, whatever the order of arrival
    let firsts = txs.iter().take(91).filter(|t| t.tx.nonce == 0).count();
    assert_eq!(firsts, 91, "a block starts with every sender's first transaction");
    assert!(txs.iter().any(|t| t.tx.from == pubkey(&key(LEGIT))), "the sender that arrived last is in the block");
    drop(n);
    node.stop();
}

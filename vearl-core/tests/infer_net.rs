//! Large-model jobs between real nodes (docs/24): the workers declare themselves, are drawn, commit, reveal, dispute and settle on their own.
use ed25519_dalek::SigningKey;
use std::time::{Duration, Instant};
use vearl_core::chain::*;
use vearl_core::crypto::*;
use vearl_core::infer::*;
use vearl_core::inferjob::*;
use vearl_core::inferworker::InferWorker;
use vearl_core::net::*;
use vearl_core::state::*;
use vearl_core::types::*;

#[path = "support/infer_model.rs"]
mod support;
use support::*;

fn key(s: u8) -> SigningKey {
    SigningKey::from_bytes(&[s; 32])
}

fn genesis(model: &Model) -> GenesisConfig {
    let mut g = devnet_genesis();
    g.target = u64::MAX / 256;
    g.retarget = Retarget::Fixed;
    g.timing.serve_secs = 6;
    g.timing.challenge_secs = 20;
    g.alloc.extend([110u8, 111, 112].iter().map(|s| (pubkey(&key(*s)), 1000 * COIN)));
    g.models = vec![ModelGenesis { program: model.program.clone(), weights_root: model.weights_root() }];
    g
}

fn spawn(g: &GenesisConfig, peers: Vec<String>, seed: u8, worker: Option<WorkerCfg>) -> NodeHandle {
    // the test chain makes a block per second: let a transaction that a reorganisation invalidated go before the phase windows run out
    std::env::set_var("VEARL_STUCK_SECS", "5");
    spawn_node(NodeConfig { genesis: g.clone(), listen: "127.0.0.1:0".into(), peers, mine_key: Some(key(seed)), use_gpu: false, log: false, worker, data_dir: None }).unwrap()
}

fn wait(what: &str, secs: u64, mut f: impl FnMut() -> bool) {
    let t = Instant::now();
    while t.elapsed() < Duration::from_secs(secs) {
        if f() {
            return;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    panic!("timeout: {what}");
}

fn client_tx(node: &NodeHandle, client: &SigningKey, kind: TxKind) -> Msg {
    let nonce = match request(&node.addr, &Msg::GetAccount(pubkey(client))).unwrap() {
        Msg::Account { next_nonce, .. } => next_nonce,
        m => panic!("{m:?}"),
    };
    request(&node.addr, &Msg::NewTx(SignedTx::new_on(&vearl_core::net::chain_id(&node.addr).unwrap(), Tx { from: pubkey(client), nonce, fee: 0, kind }, client))).unwrap()
}

fn worker_node(g: &GenesisConfig, peers: Vec<String>, seed: u8, model: &Model, cheat_op: Option<usize>) -> NodeHandle {
    let n = spawn(g, peers, seed, Some(WorkerCfg::default()));
    let mut w = InferWorker::default();
    w.bond = 5 * COIN;
    w.cheat_op = cheat_op;
    w.add_model(model.clone());
    set_infer_worker(&n.shared, w);
    n
}

fn status(n: &NodeHandle, id: &JobId) -> Option<String> {
    n.shared.node.lock().unwrap().chain.state.infer.get(id).map(|j| match &j.status {
        InferStatus::Settled { .. } => "settled".to_string(),
        InferStatus::Agreed { .. } => "agreed".to_string(),
        InferStatus::Disputing { .. } => "disputing".to_string(),
        s => format!("{s:?}").split(|c: char| !c.is_alphanumeric()).next().unwrap().to_lowercase(),
    })
}

fn run_job(g: &GenesisConfig, model: &Model, cheat: [Option<usize>; 2]) -> (NodeHandle, NodeHandle, NodeHandle, JobId, Vec<u32>) {
    let seed = worker_node(g, vec![], 110, model, cheat[0]);
    let w2 = worker_node(g, vec![seed.addr.clone()], 111, model, cheat[1]);
    let miner = spawn(g, vec![seed.addr.clone()], 102, None);
    wait("connected", 30, || w2.peer_count() >= 1 && miner.peer_count() >= 1);
    let mid = model.id();
    wait("both workers hold the model", 60, || seed.shared.node.lock().unwrap().chain.state.holders.values().filter(|h| h.models.contains(&mid)).count() == 2);
    // The date of a block may be up to a minute ahead, so a new chain with a fixed difficulty makes its first ~55 blocks in less than a second: the delays of a job would run out there
    // before anybody can answer. From here on it makes one block per second.
    wait("the first burst of blocks is over", 60, || {
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs();
        miner.shared.node.lock().unwrap().chain.tip_ts() >= now + MAX_FUTURE - 8
    });
    let client = key(100);
    let toks = tokens(20, 3);
    let nonce = match request(&miner.addr, &Msg::GetAccount(pubkey(&client))).unwrap() {
        Msg::Account { next_nonce, .. } => next_nonce,
        m => panic!("{m:?}"),
    };
    let id = infer_id(&pubkey(&client), nonce, &mid, &toks, 2);
    let height = miner.height();
    let r = client_tx(&miner, &client, TxKind::Infer(InferTx::Submit { model: mid, tokens: toks.clone(), k: 2, escrow: 3 * COIN, deadline: height + 5000 }));
    assert!(matches!(r, Msg::Ack { ok: true, .. }), "{r:?}");
    (seed, w2, miner, id, toks)
}

#[test]
fn two_honest_nodes_run_a_job_on_their_own_and_are_paid() {
    let model = token_model();
    let g = genesis(&model);
    let (a, b, miner, id, _) = run_job(&g, &model, [None, None]);
    wait("the job is settled", 150, || status(&miner, &id).as_deref() == Some("settled"));
    let n = miner.shared.node.lock().unwrap();
    assert!(n.chain.check_supply_invariant());
    let (pa, pb) = (pubkey(&key(110)), pubkey(&key(111)));
    assert_eq!(n.chain.state.rep.get(&pa).map(|r| r.done), Some(1));
    assert_eq!(n.chain.state.rep.get(&pb).map(|r| r.done), Some(1));
    drop(n);
    a.stop();
    b.stop();
    miner.stop();
}

#[test]
fn a_cheating_node_is_beaten_in_a_dispute_run_by_the_nodes_alone() {
    let model = token_model();
    let g = genesis(&model);
    let (a, b, miner, id, _) = run_job(&g, &model, [None, Some(4)]);
    wait("the job is settled", 200, || status(&miner, &id).as_deref() == Some("settled"));
    let n = miner.shared.node.lock().unwrap();
    assert!(n.chain.check_supply_invariant());
    let (honest, cheater) = (pubkey(&key(110)), pubkey(&key(111)));
    assert_eq!(n.chain.state.rep.get(&honest).map(|r| r.done), Some(1), "the honest node was paid");
    assert_eq!(n.chain.state.rep.get(&cheater).map(|r| r.slashed), Some(1), "the cheater lost its stake");
    assert_eq!(n.chain.state.rep.get(&cheater).map(|r| r.done).unwrap_or(0), 0);
    drop(n);
    a.stop();
    b.stop();
    miner.stop();
}

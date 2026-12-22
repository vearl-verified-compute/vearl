//! Generation jobs between real nodes (docs/24 section 15): the workers run one program per token, commit to the generation root, dispute
//! at the right step on their own, and the client reads the tokens from an executor and checks them against the agreed root.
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

#[path = "support/infer_lm.rs"]
mod lm;
use lm::*;

fn key(s: u8) -> SigningKey {
    SigningKey::from_bytes(&[s; 32])
}

fn v2() -> Model {
    let a = model();
    let p = a.program.fused().unwrap();
    Model::new(p, a.mats, a.tables)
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
    let n = spawn_node(NodeConfig { genesis: g.clone(), listen: "127.0.0.1:0".into(), peers, mine_key: Some(key(seed)), use_gpu: false, log: false, worker, data_dir: None }).unwrap();
    SEEN.lock().unwrap().push((format!("{:?} node {seed} ({:02x})", std::thread::current().name(), pubkey(&key(seed))[0]), n.shared.clone()));
    n
}

fn wait(what: &str, secs: u64, mut f: impl FnMut() -> bool) {
    let t = Instant::now();
    while t.elapsed() < Duration::from_secs(secs) {
        if f() {
            return;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    panic!("timeout: {what}\n{}", SEEN.lock().unwrap().iter().map(|(name, n)| { let n = n.node.lock().unwrap(); format!("{name}: height {} tip {:02x?} peers {} pending {:?} jobs {:?}\n", n.chain.height(), &n.chain.tip_hash()[..4], n.peer_count(),
        n.mempool.iter().map(|t| format!("{:02x}:{} (expected {}) {:.90}", t.tx.from[0], t.tx.nonce, n.chain.state.nonce(&t.tx.from), format!("{:?}", t.tx.kind))).collect::<Vec<_>>(), n.chain.state.infer.values().map(|j| format!("{:.300}", format!("{:?}", j.status))).collect::<Vec<_>>()) }).collect::<String>());
}

/// Everything that was said about large-model jobs on the chain of a node: height, time after the first block, block time, who, what.
fn history(n: &NodeHandle) -> String {
    let n = n.shared.node.lock().unwrap();
    let t0 = n.chain.blocks.head(0).map(|h| h.timestamp).unwrap_or(0);
    n.chain.blocks.iter().flat_map(|b| b.txs.iter().filter(|t| matches!(t.tx.kind, TxKind::Infer(_))).map(|t| format!("h {} +{} s, {:02x}: {:.110}\n", b.header.height, b.header.timestamp.saturating_sub(t0), t.tx.from[0], format!("{:?}", t.tx.kind))).collect::<Vec<_>>()).collect()
}

/// The nodes of the tests, to show their state when one waits for ever.
static SEEN: std::sync::Mutex<Vec<(String, std::sync::Arc<vearl_core::net::Shared>)>> = std::sync::Mutex::new(vec![]);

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

const NEW: u32 = 4;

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
    let prompt = toks(5);
    let nonce = match request(&miner.addr, &Msg::GetAccount(pubkey(&client))).unwrap() {
        Msg::Account { next_nonce, .. } => next_nonce,
        m => panic!("{m:?}"),
    };
    let id = infer_gen_id(&pubkey(&client), nonce, &mid, &prompt, NEW, None, 2);
    let height = miner.height();
    let r = client_tx(&miner, &client, TxKind::Infer(InferTx::SubmitGen { model: mid, tokens: prompt.clone(), new: NEW, eos: None, k: 2, escrow: 3 * COIN, deadline: height + 5000 }));
    assert!(matches!(r, Msg::Ack { ok: true, .. }), "{r:?}");
    (seed, w2, miner, id, prompt)
}

/// What a client does once the job is agreed: ask an executor for the tokens and check that they hash to the agreed root.
fn read_generated(miner: &NodeHandle, executor: &NodeHandle, id: JobId) -> Vec<u32> {
    let Msg::InferInfo { root: Some(root), gen, .. } = request(&miner.addr, &Msg::GetInfer(id)).unwrap() else { panic!("not agreed") };
    assert_eq!(gen, NEW);
    let Msg::InferGen(c) = request(&executor.addr, &Msg::GetInferGen(id)).unwrap() else { panic!("the executor has no result") };
    assert_eq!(gen_root(&c), root, "the tokens do not hash to the agreed root");
    assert_eq!(c.tokens.len(), NEW as usize);
    c.tokens
}

#[test]
fn two_honest_nodes_generate_in_one_job_and_the_client_can_check_the_tokens() {
    honest_nodes(model());
}
#[test]
fn version_2_two_honest_nodes_generate_and_are_paid() {
    honest_nodes(v2());
}
fn honest_nodes(model: Model) {
    let g = genesis(&model);
    let (a, b, miner, id, _) = run_job(&g, &model, [None, None]);
    wait("the job is agreed", 150, || matches!(status(&miner, &id).as_deref(), Some("agreed") | Some("settled")));
    let ta = read_generated(&miner, &a, id);
    let tb = read_generated(&miner, &b, id);
    assert_eq!(ta, tb);
    // a node that did not run the job has nothing to give
    assert!(matches!(request(&miner.addr, &Msg::GetInferGen(id)).unwrap(), Msg::Ack { ok: false, .. }));
    wait("the job is settled", 150, || status(&miner, &id).as_deref() == Some("settled"));
    let n = miner.shared.node.lock().unwrap();
    assert!(n.chain.check_supply_invariant());
    assert_eq!(n.chain.state.rep.get(&pubkey(&key(110))).map(|r| r.done), Some(1));
    assert_eq!(n.chain.state.rep.get(&pubkey(&key(111))).map(|r| r.done), Some(1));
    drop(n);
    a.stop();
    b.stop();
    miner.stop();
}

#[test]
fn a_node_that_cheats_at_a_step_of_the_generation_is_beaten_by_the_nodes_alone() {
    cheated(model());
}
#[test]
fn version_2_a_node_that_cheats_is_beaten_by_the_nodes_alone() {
    cheated(v2());
}
fn cheated(model: Model) {
    let g = genesis(&model);
    let (a, b, miner, id, _) = run_job(&g, &model, [None, Some(4)]);
    let t0 = Instant::now();
    let mut last = String::new();
    wait("the job is settled", 250, || {
        let st = miner.shared.node.lock().unwrap().chain.state.infer.get(&id).map(|j| format!("{:?}", j.status).chars().take(200).collect::<String>()).unwrap_or_default();
        if st != last {
            eprintln!("[{:>4}s h={}] {st}", t0.elapsed().as_secs(), miner.height());
            last = st;
        }
        status(&miner, &id).as_deref() == Some("settled")
    });
    let told = history(&miner);
    let n = miner.shared.node.lock().unwrap();
    assert!(n.chain.check_supply_invariant());
    let (honest, cheater) = (pubkey(&key(110)), pubkey(&key(111)));
    assert_eq!(n.chain.state.rep.get(&honest).map(|r| r.done), Some(1), "the honest node was paid\n{told}");
    assert_eq!(n.chain.state.rep.get(&cheater).map(|r| r.slashed), Some(1), "the cheater lost its stake");
    drop(n);
    // the agreed tokens are the honest ones
    let tokens = read_generated(&miner, &a, id);
    assert_eq!(tokens.len(), NEW as usize);
    a.stop();
    b.stop();
    miner.stop();
}

/// A job with a stop token and/or a sampler between real nodes: the workers settle it themselves (`SettleGen` when it may be shorter than its limit).
fn run_custom(g: &GenesisConfig, model: &Model, eos: Option<u32>, sampling: Option<Sampling>) -> (NodeHandle, NodeHandle, NodeHandle, JobId) {
    let seed = worker_node(g, vec![], 110, model, None);
    let w2 = worker_node(g, vec![seed.addr.clone()], 111, model, None);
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
    let prompt = toks(5);
    let nonce = match request(&miner.addr, &Msg::GetAccount(pubkey(&client))).unwrap() {
        Msg::Account { next_nonce, .. } => next_nonce,
        m => panic!("{m:?}"),
    };
    let greedy = infer_gen_id(&pubkey(&client), nonce, &mid, &prompt, NEW, eos, 2);
    let height = miner.height();
    let (id, tx) = match sampling {
        None => (greedy, InferTx::SubmitGen { model: mid, tokens: prompt, new: NEW, eos, k: 2, escrow: 3 * COIN, deadline: height + 5000 }),
        Some(s) => (infer_sample_id(&greedy, &s), InferTx::SubmitSample { model: mid, tokens: prompt, new: NEW, eos, sampling: s, k: 2, escrow: 3 * COIN, deadline: height + 5000 }),
    };
    let r = client_tx(&miner, &client, TxKind::Infer(tx));
    assert!(matches!(r, Msg::Ack { ok: true, .. }), "{r:?}");
    (seed, w2, miner, id)
}

#[test]
fn a_job_with_a_stop_token_is_settled_by_the_workers_with_its_claim() {
    let model = model();
    let g = genesis(&model);
    // a stop token that the honest generation reaches at its second token
    let honest = Prover::generate(std::sync::Arc::new(model.clone()), std::sync::Arc::new(model.weights_tree()), toks(5), NEW, None, None).unwrap();
    let eos = honest.claim().unwrap().tokens[1];
    let first = honest.claim().unwrap().tokens.iter().position(|t| *t == eos).unwrap();
    let (a, b, miner, id) = run_custom(&g, &model, Some(eos), None);
    wait("the job is settled", 200, || status(&miner, &id).as_deref() == Some("settled"));
    let Msg::InferGen(c) = request(&a.addr, &Msg::GetInferGen(id)).unwrap() else { panic!("no result") };
    assert_eq!(c.tokens.len(), first + 1, "it stopped at the stop token");
    let n = miner.shared.node.lock().unwrap();
    assert!(n.chain.check_supply_invariant());
    assert_eq!(n.chain.state.rep.get(&pubkey(&key(110))).map(|r| r.done), Some(1));
    assert_eq!(n.chain.state.rep.get(&pubkey(&key(111))).map(|r| r.done), Some(1));
    drop(n);
    a.stop();
    b.stop();
    miner.stop();
}

#[test]
fn a_drawn_generation_between_real_nodes_agrees_and_is_paid() {
    drawn(model());
}
#[test]
fn version_2_a_drawn_generation_agrees_and_is_paid() {
    drawn(v2());
}
fn drawn(model: Model) {
    let g = genesis(&model);
    let s = Sampling { top_k: 8, unit: 4000 };
    let (a, b, miner, id) = run_custom(&g, &model, None, Some(s));
    wait("the job is settled", 200, || status(&miner, &id).as_deref() == Some("settled"));
    let Msg::InferInfo { root: Some(root), .. } = request(&miner.addr, &Msg::GetInfer(id)).unwrap() else { panic!("not agreed") };
    let (Msg::InferGen(ca), Msg::InferGen(cb)) = (request(&a.addr, &Msg::GetInferGen(id)).unwrap(), request(&b.addr, &Msg::GetInferGen(id)).unwrap()) else { panic!("no result") };
    assert_eq!(ca, cb);
    assert_eq!(gen_root(&ca), root);
    // the tokens are the ones that the sampler draws from the program's logits with the job id as seed
    let mut seq = toks(5);
    for (step, t) in ca.tokens.iter().enumerate() {
        let run = run_input(&model, &Input::Tokens(seq.clone()), &mut |_, _, v| v).unwrap();
        assert_eq!(pick(run.last().unwrap(), Some(&s), &id, step), *t, "step {step}");
        seq.push(*t);
    }
    a.stop();
    b.stop();
    miner.stop();
}

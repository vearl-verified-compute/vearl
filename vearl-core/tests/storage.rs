//! The block file, the state file and the index: what a node finds at its next start is what it had, whatever was cut, damaged or missing.
use ed25519_dalek::SigningKey;
use std::path::PathBuf;
use vearl_core::blocks::Checkpoint;
use vearl_core::chain::*;
use vearl_core::crypto::*;
use vearl_core::net::open_store;
use vearl_core::state::*;
use vearl_core::types::*;
use vearl_core::work::*;

const WHOLE: usize = 20;
const N: u64 = 4 * SNAP_EVERY + 17;

fn key(seed: u8) -> SigningKey {
    SigningKey::from_bytes(&[seed; 32])
}
fn new_chain() -> Chain {
    let alloc: Vec<(PubKey, u64)> = (1..4u8).map(|s| (pubkey(&key(s)), 1_000_000 * COIN)).collect();
    Chain::genesis(WorkParams::TESTNET, &alloc, 1_000, u64::MAX / 64)
}
fn mine(c: &mut Chain, who: u8, dt: u64) -> Block {
    let from = key(1);
    let nonce = c.state.accounts[&pubkey(&from)].nonce;
    let tx = SignedTx::new(Tx { from: pubkey(&from), nonce, fee: 5, kind: TxKind::Transfer { to: pubkey(&key(2)), amount: 1 + c.height() } }, &from);
    let t = c.tip_ts() + dt;
    let b = c.mine(&key(who), WorkClass::Native, None, vec![tx], t).unwrap().block;
    c.validate_and_apply(b.clone()).unwrap();
    b
}
fn dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("vearl-storage-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}
fn open(d: &PathBuf, full: bool) -> Chain {
    let mut c = new_chain();
    open_store(&mut c, d, full, WHOLE).unwrap();
    c
}
fn bytes(c: &Chain) -> Vec<u8> {
    bincode::serialize(&c.state).unwrap()
}
/// Same blocks (with their proofs), same state, same target.
fn same(a: &Chain, b: &Chain) {
    assert_eq!((a.height(), a.tip_hash(), a.target, a.total_work()), (b.height(), b.tip_hash(), b.target, b.total_work()));
    assert_eq!(bytes(a), bytes(b));
    let (mut ca, mut cb) = (Default::default(), Default::default());
    for h in (0..a.height() as usize).step_by(7) {
        let (x, y) = (a.blocks.get(h).unwrap(), b.blocks.get(h).unwrap());
        assert_eq!(bincode::serialize(&*a.full_block(&x, &mut ca)).unwrap(), bincode::serialize(&*b.full_block(&y, &mut cb)).unwrap(), "block {h}");
    }
}
/// A node that mined N blocks, wrote them as it went, and its state file.
fn grown(name: &str) -> (PathBuf, Chain) {
    let d = dir(name);
    let mut c = open(&d, false);
    for i in 0..N {
        mine(&mut c, 1 + (i % 3) as u8, BLOCK_TIME);
        if i % 5 == 0 {
            c.blocks.persist();
            assert!(c.blocks.whole_in_memory() <= WHOLE, "old blocks leave the memory");
        }
    }
    c.blocks.persist();
    let (k, index) = c.checkpoint().expect("old enough");
    k.save(&d, &index).unwrap();
    (d, c)
}

#[test]
fn a_restart_finds_the_same_chain_with_or_without_the_state_file() {
    let (d, c) = grown("restart");
    let mut reference = new_chain(); // never touched a disk
    for b in c.blocks.iter() {
        reference.validate_and_apply(c.full_block(&b, &mut Default::default()).into_owned()).unwrap();
    }
    same(&c, &reference);
    let (fast, full) = (open(&d, false), open(&d, true));
    same(&fast, &reference);
    same(&full, &reference);
    // both go on the same way
    let (mut fast, mut reference) = (fast, reference);
    for _ in 0..SNAP_EVERY {
        let b = mine(&mut fast, 2, BLOCK_TIME + 3);
        reference.validate_and_apply(b).unwrap();
    }
    fast.blocks.persist();
    same(&open(&d, false), &reference);
    // 95 % of a block is its proof, which is not written
    let (stored, size) = fast.blocks.stored();
    assert_eq!(stored as u64, fast.height());
    assert!(size / (stored as u64) < 1500, "{} bytes per block", size / stored as u64);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_write_cut_anywhere_loses_only_the_block_it_cut() {
    let (d, c) = grown("cut");
    let path = d.join("chain.bin");
    let whole = std::fs::read(&path).unwrap();
    for cut in [1usize, 3, 4, 5, 200, 300] {
        std::fs::write(&path, &whole[..whole.len() - cut]).unwrap();
        let mut again = open(&d, false);
        assert_eq!(again.height(), c.height() - 1, "{cut} bytes missing");
        assert_eq!(again.tip_hash(), c.blocks.heads()[c.height() as usize - 2].hash);
        // the missing block comes back from a peer
        let last = c.blocks.last().unwrap();
        again.validate_and_apply(c.full_block(last, &mut Default::default()).into_owned()).unwrap();
        again.blocks.persist();
        assert_eq!(std::fs::read(&path).unwrap(), whole, "the file is whole again");
    }
    // garbage after the last block is set aside, not lost and not read
    let mut more = whole.clone();
    more.extend([7u8; 300]);
    std::fs::write(&path, &more).unwrap();
    same(&open(&d, false), &c);
    assert_eq!(std::fs::read(&path).unwrap(), whole);
    let side: Vec<_> = std::fs::read_dir(&d).unwrap().filter_map(|e| e.ok()).filter(|e| e.file_name().to_string_lossy().contains("rejected")).collect();
    assert!(side.iter().any(|e| std::fs::read(e.path()).unwrap() == [7u8; 300]));
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_damaged_state_file_or_index_is_never_believed() {
    let (d, c) = grown("damaged");
    let genesis = c.state.chain_id;
    for (file, at) in [("state.bin", 3usize), ("state.bin", 20), ("state.bin", 500), ("chain.idx", 10), ("chain.idx", 89 * 30 + 41)] {
        let p = d.join(file);
        let good = std::fs::read(&p).unwrap();
        let mut bad = good.clone();
        bad[at] ^= 1;
        std::fs::write(&p, &bad).unwrap();
        assert!(Checkpoint::load(&d, &genesis).is_err(), "{file} at {at}");
        same(&open(&d, false), &c);
        std::fs::write(&p, &good[..good.len() / 2]).unwrap();
        assert!(Checkpoint::load(&d, &genesis).is_err(), "half of {file}");
        same(&open(&d, false), &c);
        std::fs::write(&p, &good).unwrap();
        assert!(Checkpoint::load(&d, &genesis).unwrap().is_some());
    }
    assert!(Checkpoint::load(&d, &[9u8; 32]).is_err(), "another network");
    // a crash between the two files: the index is already the next one
    let mut longer = std::fs::read(d.join("chain.idx")).unwrap();
    longer.extend([1u8; 89 * 3]);
    std::fs::write(d.join("chain.idx"), &longer).unwrap();
    assert!(Checkpoint::load(&d, &genesis).unwrap().is_some());
    same(&open(&d, false), &c);
    // the block file was replaced by a shorter one: the state file says nothing about it
    let blocks = std::fs::read(d.join("chain.bin")).unwrap();
    std::fs::write(d.join("chain.bin"), &blocks[..5000]).unwrap();
    let short = open(&d, false);
    assert!(short.height() > 0 && short.height() < 20);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_reorganisation_deeper_than_the_memory_reads_the_file_and_rewrites_its_end() {
    let (d, mut c) = grown("reorg");
    let fork = N - WHOLE as u64 - 30; // these blocks are only in the file
    let mut other = new_chain();
    for b in c.blocks.iter().take(fork as usize) {
        other.validate_and_apply(c.full_block(&b, &mut Default::default()).into_owned()).unwrap();
    }
    let mut cand = vec![];
    while other.total_work() <= c.total_work() {
        cand.push(mine(&mut other, 3, BLOCK_TIME));
    }
    // a candidate with a bad block at its end is refused and everything is as before
    let mut bad = cand.clone();
    bad.last_mut().unwrap().header.jackpot[0] ^= 1;
    let (before, file) = (bytes(&c), std::fs::read(d.join("chain.bin")).unwrap());
    let tip = c.tip_hash();
    assert!(c.try_reorg(fork, bad, u64::MAX / 2, false).is_err());
    assert_eq!((c.tip_hash(), bytes(&c)), (tip, before));
    c.blocks.persist();
    assert_eq!(std::fs::read(d.join("chain.bin")).unwrap(), file, "nothing to write");
    // the good one replaces the end
    let old = c.try_reorg(fork, cand, u64::MAX / 2, false).unwrap();
    assert_eq!(old.len() as u64, N - fork);
    same(&c, &other);
    c.blocks.persist();
    assert!(c.blocks.whole_in_memory() <= WHOLE);
    same(&c, &other);
    same(&open(&d, false), &other);
    same(&open(&d, true), &other);
    let _ = std::fs::remove_dir_all(&d);
}

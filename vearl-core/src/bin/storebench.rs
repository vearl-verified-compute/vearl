//! How the block list behaves with a long chain: `vearl-storebench DIR BLOCKS [TXS_PER_BLOCK]`. The blocks are SYNTHETIC (right format, chained, signed transfers, but no
//! work and no validation): this measures memory, disk and access times of the storage, not a real chain. Prints one JSON line.
use std::time::Instant;
use vearl_core::blocks::*;
use vearl_core::crypto::*;
use vearl_core::types::*;
use vearl_core::work::TileProof;

fn rss_mb() -> f64 {
    let s = std::fs::read_to_string("/proc/self/statm").unwrap_or_default();
    s.split(' ').nth(1).and_then(|x| x.parse::<f64>().ok()).unwrap_or(0.0) * 4096.0 / 1e6
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (dir, n) = (std::path::PathBuf::from(&a[1]), a[2].parse::<u64>().expect("blocks"));
    let per: usize = a.get(3).map_or(2, |x| x.parse().expect("transactions"));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("chain.bin");
    assert!(!path.exists(), "{} exists: give an empty directory", path.display());
    let sk = ed25519_dalek::SigningKey::from_bytes(&[7; 32]);
    let txs: Vec<SignedTx> = (0..per as u64).map(|i| SignedTx::new(Tx { from: pubkey(&sk), nonce: i, fee: 1, kind: TxKind::Transfer { to: [9; 32], amount: i } }, &sk)).collect();
    let mut b = Blocks::default();
    b.attach(&path, vec![], 0, KEEP_WHOLE).unwrap();
    let base = rss_mb();
    let t = Instant::now();
    let mut prev = [0u8; 32];
    for h in 0..n {
        let mut miner = [0u8; 32];
        miner[..8].copy_from_slice(&(h % 5000).to_le_bytes()); // 5,000 miners
        let header = Header { version: 2, height: h, prev, timestamp: 1_800_000_000 + 10 * h, miner, class: WorkClass::Native, extra_nonce: h, ti: 1, tj: 2, jackpot: [1; 32], tx_root: [2; 32], target: u64::MAX / 1000, a_root: [3; 32], b_root: [4; 32], accounts_root: [5; 32] };
        prev = header.hash();
        b.push(Block { header, proof: TileProof::evicted(1, 2), txs: txs.clone() });
        if h % 2000 == 1999 {
            b.persist();
        }
    }
    b.persist();
    let write_s = t.elapsed().as_secs_f64();
    let (held, size) = b.stored();
    assert_eq!(held as u64, n);
    let mem = rss_mb() - base;
    let ix = b.index_bytes(n as usize).unwrap();
    std::fs::write(dir.join("chain.idx"), &ix).unwrap();
    let work = b.work_from(0);
    drop((b, ix));
    // a start from the index, then blocks read here and there
    let t = Instant::now();
    let bytes = std::fs::read(dir.join("chain.idx")).unwrap();
    let digest = blake3::hash(&bytes);
    let (mut b, at) = Blocks::from_index(&bytes).unwrap();
    drop(bytes);
    b.attach(&path, at, size, KEEP_WHOLE).unwrap();
    let open_s = t.elapsed().as_secs_f64();
    assert_eq!((b.len() as u64, b.work_from(0)), (n, work));
    let mut x = 88172645463325252u64;
    let mut us: Vec<f64> = (0..2000)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let h = (x % n) as usize;
            let t = Instant::now();
            assert_eq!(b.get(h).expect("readable").header.height, h as u64);
            t.elapsed().as_secs_f64() * 1e6
        })
        .collect();
    us.sort_by(f64::total_cmp);
    println!(
        "{{\"synthetic\":true,\"blocks\":{n},\"txs_per_block\":{per},\"file_mb\":{:.1},\"index_mb\":{:.1},\"memory_mb\":{mem:.1},\"memory_bytes_per_block\":{:.0},\"written_per_s\":{:.0},\"open_s\":{open_s:.2},\"read_us_p50\":{:.1},\"read_us_p99\":{:.1},\"index_hash\":\"{}\"}}",
        size as f64 / 1e6, n as f64 * 89.0 / 1e6, mem * 1e6 / n as f64, n as f64 / write_s, us[1000], us[1980], &digest.to_hex()[..12]
    );
}

//! The blocks of the chain: a small record of each one in memory (`Head`), the whole block in memory for the last ones and in the block file for the others.
//!
//! Without a file (tests, tools) every block stays in memory. With one, a block leaves the memory only when the file holds it (`persist`), so nothing depends on a
//! write that may have failed. The tile proof of a native block is 95 % of it and is rebuilt, byte for byte, from the matrices of its epoch (`Chain::full_block`):
//! it is not written. Files written with the proofs by earlier versions are read as they are.
//!
//! `chain.bin`: for each block, its length (u32 LE) and its bincode. `chain.idx`: what `Head` holds, so that a start does not read the blocks (`IndexRec`); it is only
//! believed when the state file commits to it (`Checkpoint`), otherwise it is made again from the blocks.

use crate::chain::block_work;
use crate::crypto::*;
use crate::types::*;
use std::borrow::Cow;
use std::collections::{HashMap, VecDeque};
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Blocks kept whole in memory when there is a file.
pub const KEEP_WHOLE: usize = 1024;
const MAX_FRAME: usize = 64 << 20;

#[derive(Clone, Copy, Debug)]
pub struct Head {
    pub hash: Hash,
    pub timestamp: u64,
    pub target: u64,
    /// work of the chain up to this block, included
    pub work: u128,
    miner: u32,
    /// carried paid work
    pub useful: bool,
}

impl Head {
    /// The record of a block alone (its work only): for the difficulty rules, which read the times and the targets.
    pub fn of(b: &Block) -> Head {
        let h = &b.header;
        Head { hash: h.hash(), timestamp: h.timestamp, target: h.target, work: block_work(h.target), miner: 0, useful: !matches!(h.class, WorkClass::Native) }
    }
}

struct BlockFile {
    path: PathBuf,
    read: Mutex<File>,
    /// position of the blocks 0.. in the file: the first `same` are those of the chain, the others are of a branch that was left (they stay there until `persist`)
    at: Vec<(u64, Hash)>,
    same: usize,
    end: u64,
}

#[derive(Default)]
pub struct Blocks {
    heads: Vec<Head>,
    miners: Vec<PubKey>,
    miner_ids: HashMap<PubKey, u32>,
    /// the last blocks, whole: heights `heads.len() - ram.len()` and up
    ram: VecDeque<Block>,
    file: Option<BlockFile>,
    keep: usize,
}

fn corrupt(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, what.to_string())
}

/// One block at the current place of the file: `None` at the end or if what is there is not a whole block.
fn read_frame(f: &mut impl Read) -> Option<(Block, u64)> {
    let mut l = [0u8; 4];
    f.read_exact(&mut l).ok()?;
    let len = u32::from_le_bytes(l) as usize;
    if len > MAX_FRAME {
        return None;
    }
    let mut buf = vec![0u8; len];
    f.read_exact(&mut buf).ok()?;
    Some((bincode::deserialize(&buf).ok()?, 4 + len as u64))
}

impl Blocks {
    pub fn len(&self) -> usize {
        self.heads.len()
    }
    pub fn is_empty(&self) -> bool {
        self.heads.is_empty()
    }
    pub fn heads(&self) -> &[Head] {
        &self.heads
    }
    pub fn head(&self, h: usize) -> Option<&Head> {
        self.heads.get(h)
    }
    pub fn miner(&self, h: &Head) -> PubKey {
        self.miners[h.miner as usize]
    }
    /// The last block.
    pub fn last(&self) -> Option<&Block> {
        self.ram.back()
    }
    /// Blocks held whole in memory.
    pub fn whole_in_memory(&self) -> usize {
        self.ram.len()
    }

    /// The height of a block of the chain.
    pub fn find(&self, hash: &Hash) -> Option<usize> {
        self.heads.iter().rposition(|h| h.hash == *hash)
    }

    /// The block at height `h`; an old one comes from the file. An unreadable file is reported and gives `None`: never a block that is not the one of the chain.
    pub fn get(&self, h: usize) -> Option<Cow<'_, Block>> {
        let first = self.heads.len() - self.ram.len();
        if h >= first {
            return self.ram.get(h - first).map(Cow::Borrowed);
        }
        let head = self.heads.get(h)?;
        match self.load(h) {
            Ok(b) if b.header.hash() == head.hash => Some(Cow::Owned(b)),
            Ok(_) => {
                eprintln!("[store] ERROR: block {h} of the block file is not the one of the chain");
                None
            }
            Err(e) => {
                eprintln!("[store] ERROR: block {h} cannot be read: {e}");
                None
            }
        }
    }

    fn load(&self, h: usize) -> io::Result<Block> {
        let f = self.file.as_ref().ok_or_else(|| corrupt("there is no block file"))?;
        let at = f.at.get(h).ok_or_else(|| corrupt("the block was not written"))?.0;
        let mut r = f.read.lock().unwrap_or_else(|e| e.into_inner());
        r.seek(SeekFrom::Start(at))?;
        read_frame(&mut *r).map(|x| x.0).ok_or_else(|| corrupt("damaged"))
    }

    /// The blocks from height `from`, in order. Stops at a block that cannot be read.
    pub fn iter_from(&self, from: usize) -> impl Iterator<Item = Cow<'_, Block>> {
        (from..self.len()).map_while(|h| self.get(h))
    }
    pub fn iter(&self) -> impl Iterator<Item = Cow<'_, Block>> {
        self.iter_from(0)
    }
    /// The last `n` blocks, the newest first.
    pub fn newest(&self, n: usize) -> impl Iterator<Item = Cow<'_, Block>> {
        (self.len().saturating_sub(n)..self.len()).rev().map_while(|h| self.get(h))
    }

    /// Work of the blocks from height `from`.
    pub fn work_from(&self, from: usize) -> u128 {
        let below = from.checked_sub(1).and_then(|h| self.heads.get(h)).map_or(0, |h| h.work);
        self.heads.last().map_or(0, |h| h.work).saturating_sub(below)
    }

    fn push_head(&mut self, hash: Hash, timestamp: u64, target: u64, miner: PubKey, useful: bool) {
        let work = self.heads.last().map_or(0, |h| h.work) + block_work(target);
        let next = self.miners.len() as u32;
        let id = *self.miner_ids.entry(miner).or_insert(next);
        if id == next {
            self.miners.push(miner);
        }
        self.heads.push(Head { hash, timestamp, target, work, miner: id, useful });
    }

    pub fn push(&mut self, b: Block) {
        let (h, i) = (b.header.hash(), self.heads.len());
        self.push_head(h, b.header.timestamp, b.header.target, b.header.miner, !matches!(b.header.class, WorkClass::Native));
        self.ram.push_back(b);
        if let Some(f) = self.file.as_mut() {
            if f.same == i && f.at.get(i).is_some_and(|x| x.1 == h) {
                f.same += 1; // the block was already there: a branch that was refused and put back
            }
        }
        self.trim();
    }

    /// A block in memory, for `Chain::evict_buried_proof`.
    pub fn in_memory_mut(&mut self, h: usize) -> Option<&mut Block> {
        let first = self.heads.len() - self.ram.len();
        self.ram.get_mut(h.checked_sub(first)?)
    }

    fn trim(&mut self) {
        let Some(f) = self.file.as_ref() else { return };
        while self.ram.len() > self.keep.max(1) && self.heads.len() - self.ram.len() < f.same {
            self.ram.pop_front();
        }
    }

    /// Removes the blocks from height `h` and returns them.
    pub fn split_off(&mut self, h: usize) -> Result<Vec<Block>, String> {
        let first = self.heads.len() - self.ram.len();
        let mut out = vec![];
        for i in h..first {
            out.push(self.get(i).ok_or_else(|| format!("block {i} cannot be read from the block file"))?.into_owned());
        }
        out.extend(self.ram.split_off(h.saturating_sub(first)));
        self.heads.truncate(h);
        if let Some(f) = self.file.as_mut() {
            f.same = f.same.min(h);
        }
        Ok(out)
    }

    // ------------------------------------------------------------------ the file

    /// Uses `path` for the blocks. `whole`: how many stay in memory. The blocks that are already in the file are given by `read_file`.
    pub fn attach(&mut self, path: &Path, at: Vec<(u64, Hash)>, end: u64, whole: usize) -> io::Result<()> {
        let f = OpenOptions::new().read(true).write(true).create(true).truncate(false).open(path)?;
        let same = at.iter().zip(&self.heads).take_while(|(a, h)| a.1 == h.hash).count();
        self.file = Some(BlockFile { path: path.into(), read: Mutex::new(f), at, same, end });
        self.keep = whole;
        self.trim();
        Ok(())
    }

    /// Writes the new blocks. After a reorganisation only the end of the file is touched. A failure leaves the file at the last whole block and is retried at the next call.
    pub fn persist(&mut self) {
        let n = self.heads.len();
        let Some(f) = self.file.as_mut() else { return };
        if f.same == n && f.at.len() == n {
            return;
        }
        let start = f.at.get(f.same).map_or(f.end, |x| x.0);
        let first = n - self.ram.len(); // everything from `same` on is in memory (`trim`)
        let mut added = vec![];
        let res = (|| -> io::Result<u64> {
            let mut w = OpenOptions::new().write(true).open(&f.path)?;
            w.set_len(start)?;
            w.seek(SeekFrom::Start(start))?;
            let mut w = io::BufWriter::new(w);
            let mut end = start;
            for h in f.same..n {
                let b = &self.ram[h - first];
                let light;
                let b = if matches!(b.header.class, WorkClass::Native) && !b.proof.is_evicted() {
                    light = Block { header: b.header.clone(), proof: crate::work::TileProof::evicted(b.proof.ti, b.proof.tj), txs: b.txs.clone() };
                    &light
                } else {
                    b
                };
                let bytes = bincode::serialize(b).map_err(|e| corrupt(&e.to_string()))?;
                w.write_all(&(bytes.len() as u32).to_le_bytes())?;
                w.write_all(&bytes)?;
                added.push((end, self.heads[h].hash));
                end += 4 + bytes.len() as u64;
            }
            w.flush()?;
            w.get_ref().sync_data()?;
            Ok(end)
        })();
        f.at.truncate(f.same);
        match res {
            Ok(end) => {
                f.at.extend(added);
                (f.end, f.same) = (end, n);
                self.trim();
            }
            Err(e) => {
                // a block cut short must never stay in the file: whatever is written after it would be lost at the next start
                if let Ok(w) = OpenOptions::new().write(true).open(&f.path) {
                    let _ = w.set_len(start);
                }
                f.end = start;
                eprintln!("[store] write failed: {e} (the block file stops at block {}; it is completed when there is room again)", f.same);
            }
        }
    }

    /// The last block pushed was just read from the file, at `at`.
    pub fn note_stored(&mut self, at: u64) {
        let (n, hash) = (self.heads.len(), self.heads[self.heads.len() - 1].hash);
        if let Some(f) = self.file.as_mut() {
            f.at.push((at, hash));
            f.same = n;
        }
        self.trim();
    }
    pub fn set_end(&mut self, end: u64) {
        if let Some(f) = self.file.as_mut() {
            f.end = end;
        }
    }

    /// Number of blocks that the file holds, and its length.
    pub fn stored(&self) -> (usize, u64) {
        self.file.as_ref().map_or((0, 0), |f| (f.same, f.end))
    }

    // ------------------------------------------------------------------ the index of the file

    /// The records of the first `n` blocks (`chain.idx`), for a fast start.
    pub fn index_bytes(&self, n: usize) -> Option<Vec<u8>> {
        let f = self.file.as_ref()?;
        if n > f.same {
            return None;
        }
        let mut out = Vec::with_capacity(n * IndexRec::SIZE);
        for (h, at) in self.heads[..n].iter().zip(&f.at) {
            IndexRec { at: at.0, hash: h.hash, timestamp: h.timestamp, target: h.target, miner: self.miner(h), useful: h.useful }.write(&mut out);
        }
        Some(out)
    }

    /// The list made from an index that `Checkpoint` vouches for: heads only, the blocks stay in the file. Returns the places of the blocks.
    pub fn from_index(bytes: &[u8]) -> io::Result<(Blocks, Vec<(u64, Hash)>)> {
        if bytes.len() % IndexRec::SIZE != 0 {
            return Err(corrupt("the index has a partial record"));
        }
        let (mut out, mut at) = (Blocks::default(), vec![]);
        for r in bytes.chunks_exact(IndexRec::SIZE) {
            let r = IndexRec::read(r);
            out.push_head(r.hash, r.timestamp, r.target, r.miner, r.useful);
            at.push((r.at, r.hash));
        }
        Ok((out, at))
    }
}

struct IndexRec {
    at: u64,
    hash: Hash,
    timestamp: u64,
    target: u64,
    miner: PubKey,
    useful: bool,
}

impl IndexRec {
    const SIZE: usize = 8 + 32 + 8 + 8 + 32 + 1;
    fn write(&self, o: &mut Vec<u8>) {
        o.extend(self.at.to_le_bytes());
        o.extend(self.hash);
        o.extend(self.timestamp.to_le_bytes());
        o.extend(self.target.to_le_bytes());
        o.extend(self.miner);
        o.push(self.useful as u8);
    }
    fn read(b: &[u8]) -> IndexRec {
        let u = |i: usize| u64::from_le_bytes(b[i..i + 8].try_into().expect("8 bytes"));
        let a = |i: usize| -> [u8; 32] { b[i..i + 32].try_into().expect("32 bytes") };
        IndexRec { at: u(0), hash: a(8), timestamp: u(40), target: u(48), miner: a(56), useful: b[88] != 0 }
    }
}

/// Reads the blocks of a file from the place `from` one by one; `each` returns false to stop (the block does not replay). Returns the place after the last good block.
pub fn read_file(path: &Path, from: u64, mut each: impl FnMut(Block, u64) -> bool) -> io::Result<u64> {
    let mut f = io::BufReader::with_capacity(1 << 20, File::open(path)?);
    f.seek(SeekFrom::Start(from))?;
    let mut at = from;
    while let Some((b, len)) = read_frame(&mut f) {
        if !each(b, at) {
            break;
        }
        at += len;
    }
    Ok(at)
}

// ------------------------------------------------------------------ the state file

/// The state of the chain after some block, written by this node for its own next start: the blocks up to there are not validated again. It is a cache of what this node
/// verified itself, believed because it is on its own disk like the program; it never comes from the network. `--full-replay` ignores it.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Checkpoint {
    /// the rules that made it: another version of the program makes its own
    pub rules: String,
    pub genesis: Hash,
    pub height: u64,
    pub tip: Hash,
    pub target: u64,
    /// blake3 of the first `height` records of the index
    pub index: Hash,
    pub state: crate::state::State,
}

pub fn rules_id() -> String {
    format!("{}/{}", env!("CARGO_PKG_VERSION"), option_env!("VEARL_BUILD_ID").unwrap_or("-"))
}

const MAGIC: &[u8; 8] = b"VSTATE01";

/// Writes `bytes` next to `path` and puts it in place in one step.
fn write_whole(path: &Path, parts: &[&[u8]]) -> io::Result<()> {
    let tmp = path.with_extension("tmp");
    let mut f = File::create(&tmp)?;
    for p in parts {
        f.write_all(p)?;
    }
    f.sync_all()?;
    std::fs::rename(&tmp, path)
}

impl Checkpoint {
    /// `index` = the records of the first `height` blocks.
    pub fn save(mut self, dir: &Path, index: &[u8]) -> io::Result<()> {
        self.index = *blake3::hash(index).as_bytes();
        let body = bincode::serialize(&self).map_err(|e| corrupt(&e.to_string()))?;
        write_whole(&dir.join("chain.idx"), &[index])?; // (first: see `load`)
        write_whole(&dir.join("state.bin"), &[MAGIC, blake3::hash(&body).as_bytes(), &body])
    }

    /// The checkpoint of this directory with its index, if it is whole and made by these rules for this genesis.
    pub fn load(dir: &Path, genesis: &Hash) -> Result<Option<(Checkpoint, Vec<u8>)>, String> {
        let Ok(b) = std::fs::read(dir.join("state.bin")) else { return Ok(None) };
        if b.len() < 40 || &b[..8] != MAGIC || blake3::hash(&b[40..]).as_bytes() != &b[8..40] {
            return Err("the state file is damaged".into());
        }
        let c: Checkpoint = bincode::deserialize(&b[40..]).map_err(|_| "the state file is of another version".to_string())?;
        if c.rules != rules_id() || c.genesis != *genesis {
            return Err("the state file is of another version or another network".into());
        }
        let mut ix = std::fs::read(dir.join("chain.idx")).map_err(|e| format!("chain.idx: {e}"))?;
        // the index is written first: after a crash between the two files it is longer than what the state file covers
        ix.truncate(c.height as usize * IndexRec::SIZE);
        if ix.len() as u64 != c.height * IndexRec::SIZE as u64 || *blake3::hash(&ix).as_bytes() != c.index {
            return Err("the index does not belong to the state file".into());
        }
        Ok(Some((c, ix)))
    }
}

//! The engine behind an inference service: a small HTTP server on the local machine that runs a model of version 2 for several clients at once. It speaks token ids; names, keys,
//! limits and texts belong to the gateway in front of it (`gateway/vearl_api.py`). NEVER expose it: it has no authentication.
//!
//!   GET  /health     the model and what is running
//!   POST /generate   {"tokens":[..],"max_new":N,"stop":[ids],"sampling":{"top_k","unit","seed"},"scope":"text"}  -> one JSON object per line: {"t":id} for each token, then
//!                    {"done":true,"finish":"stop|length","receipt":{..}}, or {"error":".."}
//!   POST /verify     {"tokens":[..],"generated":[..],"sampling":..,"root":"hex"} -> computes everything again in one pass: {"ok":bool,"why":"..","receipt":{..}}
//!
//!   POST /embed      {"tokens":[..]} -> {"embedding":[..],"state":[..],"receipt":{..}}: an engine started with `--finish` serves an embedding model and only answers this one. The
//!                    receipt commits to the integer computation up to `state`; `embedding` is the public last step (`Finish`), which anybody computes again from `state`.
//!
//! The receipt holds what a job of the chain would commit to: the same request submitted there gives the same `root` (docs/28). Alone, it is the statement of ONE executor:
//! anybody with the model can check it, nobody has yet.

use crate::crypto::*;
use crate::httpmini::{read_request, write_response, Request, Response};
use crate::infer::*;
use crate::relock::Relock;
use crate::stream::{BatchEngine, CpuBatch};
use serde_json::{json, Value};
use std::io::Write;
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

pub struct Config {
    /// sequences computed at the same time; more requests wait
    pub active: usize,
    /// requests that may wait; more are refused at once (503)
    pub waiting: usize,
    /// longest wait for a place
    pub patience: Duration,
    /// prompt and generated tokens of one request
    pub max_tokens: usize,
    /// the public last step of an embedding model
    pub finish: Option<Finish>,
}

/// The public tail of an embedding model, in floating point, from the verified integer state. File: "VFIN0001", d (u32 LE), out_scale (f64), eps (f64), norm[d] (f32),
/// rot[d*d] (f32, row-major). For a row z = state * out_scale: out = (z / sqrt(mean(z^2) + eps)) @ rot^T * norm.
pub struct Finish {
    pub d: usize,
    out_scale: f64,
    eps: f64,
    norm: Vec<f32>,
    rot: Vec<f32>,
}

impl Finish {
    pub fn parse(b: &[u8]) -> Result<Finish, String> {
        if b.len() < 28 || &b[..8] != b"VFIN0001" {
            return Err("not a VFIN0001 file".into());
        }
        let d = u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize;
        if d == 0 || d > 1 << 16 || b.len() != 28 + 4 * d + 4 * d * d {
            return Err("wrong file size".into());
        }
        let f64_at = |i: usize| f64::from_le_bytes(b[i..i + 8].try_into().unwrap());
        let f32s = |b: &[u8]| -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() };
        Ok(Finish { d, out_scale: f64_at(12), eps: f64_at(20), norm: f32s(&b[28..28 + 4 * d]), rot: f32s(&b[28 + 4 * d..]) })
    }

    /// One row of `d` values.
    pub fn row(&self, state: &[i16]) -> Vec<f64> {
        let d = self.d;
        assert_eq!(state.len(), d);
        let z: Vec<f64> = state.iter().map(|&v| v as f64 * self.out_scale).collect();
        let inv = 1.0 / (z.iter().map(|v| v * v).sum::<f64>() / d as f64 + self.eps).sqrt();
        let zn: Vec<f64> = z.iter().map(|v| v * inv).collect();
        (0..d).map(|i| zn.iter().zip(&self.rot[i * d..(i + 1) * d]).map(|(z, r)| z * *r as f64).sum::<f64>() * self.norm[i] as f64).collect()
    }
}

impl Default for Config {
    fn default() -> Config {
        Config { active: 16, waiting: 64, patience: Duration::from_secs(30), max_tokens: 8192, finish: None }
    }
}

#[derive(Default)]
struct Counters {
    requests: AtomicU64,
    refused: AtomicU64,
    failed: AtomicU64,
    tokens_in: AtomicU64,
    tokens_out: AtomicU64,
}

struct Engine {
    model: Model,
    id: Hash,
    cfg: Config,
    on_card: bool,
    /// (running, waiting)
    places: Mutex<(usize, usize)>,
    freed: Condvar,
    count: Counters,
}

struct Place<'a>(&'a Engine);
impl Drop for Place<'_> {
    fn drop(&mut self) {
        self.0.places.relock().0 -= 1;
        self.0.freed.notify_one();
    }
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}
fn unhex32(s: &str) -> Option<Hash> {
    let b: Option<Vec<u8>> = (0..s.len() / 2).map(|i| s.get(2 * i..2 * i + 2).and_then(|x| u8::from_str_radix(x, 16).ok())).collect();
    b?.try_into().ok()
}
fn ids(v: &Value) -> Option<Vec<u32>> {
    v.as_array()?.iter().map(|x| x.as_u64().and_then(|x| u32::try_from(x).ok())).collect()
}

/// A request that was read and is within the limits.
struct Ask {
    prompt: Vec<u32>,
    sampler: Option<(Sampling, Hash)>,
}

impl Engine {
    fn ask(&self, v: &Value, new: usize) -> Result<Ask, String> {
        let prompt = ids(&v["tokens"]).filter(|t| !t.is_empty()).ok_or("'tokens': a list of token ids")?;
        if new == 0 || prompt.len() + new > self.cfg.max_tokens {
            return Err(format!("the prompt and the answer are limited to {} tokens together ({} + {new})", self.cfg.max_tokens, prompt.len()));
        }
        if prompt.iter().any(|t| *t as usize >= self.model.program.vocab()) {
            return Err("a token is not in the vocabulary of the model".into());
        }
        let sampler = match &v["sampling"] {
            Value::Null => None,
            s => {
                let u = |k: &str| s[k].as_u64().and_then(|x| u16::try_from(x).ok());
                let how = Sampling { top_k: u("top_k").ok_or("'sampling.top_k'")?, unit: u("unit").ok_or("'sampling.unit'")? };
                if !how.is_valid() {
                    return Err("'sampling' is out of range".into());
                }
                Some((how, s["seed"].as_str().and_then(unhex32).ok_or("'sampling.seed': 64 hexadecimal digits")?))
            }
        };
        Ok(Ask { prompt, sampler })
    }

    fn place(&self) -> Option<Place<'_>> {
        let mut p = self.places.relock();
        if p.0 >= self.cfg.active {
            if p.1 >= self.cfg.waiting {
                return None;
            }
            p.1 += 1;
            let (mut q, late) = self.freed.wait_timeout_while(p, self.cfg.patience, |p| p.0 >= self.cfg.active).unwrap_or_else(|e| e.into_inner());
            q.1 -= 1;
            if late.timed_out() && q.0 >= self.cfg.active {
                return None;
            }
            p = q;
        }
        p.0 += 1;
        Some(Place(self))
    }

    fn batch(&self) -> Box<dyn BatchEngine + '_> {
        self.model.accel_batch().unwrap_or_else(|| Box::new(CpuBatch::new(&self.model)))
    }

    fn receipt(&self, prompt: &[u32], claim: &GenClaim, seconds: f64) -> Value {
        json!({ "model": hex(&self.id), "program_version": 2, "prompt_commitment": hex(&tokens_commit(prompt)), "prompt_tokens": prompt.len(), "generated_tokens": claim.tokens.len(),
                "steps_root": hex(&claim.steps_root), "root": hex(&gen_root(claim)), "seconds": seconds, "executions": 1 })
    }

    /// Generates; `each` is told every token and says whether the client is still there.
    fn generate(&self, a: &Ask, new: usize, stop: &[u32], scope: Option<Hash>, mut each: impl FnMut(u32) -> bool) -> Result<(GenClaim, &'static str), String> {
        let (first, n) = (a.prompt.len() - 1, self.model.program.ops.len());
        let mut b = self.batch();
        let id = b.open(first, a.prompt.len() + new - 1, &vec![false; n])?;
        if let Some(s) = scope {
            b.share(id, s);
        }
        let vocab = self.model.program.vocab();
        let mut tokens = vec![];
        let mut next = a.prompt.clone();
        let finish = loop {
            let row = b.step(&[(id, &next)])?.pop().filter(|r| r.len() == vocab).ok_or("the program does not end with one row of logits")?;
            let tok = match &a.sampler {
                Some((s, seed)) => pick(&row, Some(s), seed, tokens.len()),
                None => argmax(&row),
            };
            tokens.push(tok);
            if !each(tok) {
                b.close(id);
                return Err("the client left".into());
            }
            if stop.contains(&tok) {
                break "stop";
            }
            if tokens.len() == new {
                break "length";
            }
            next = vec![tok];
        };
        let roots = b.finish(id)?.roots;
        let steps_root = Trace::from_roots(vec![vec![]; roots.len()], roots).root();
        Ok((GenClaim { tokens, steps_root }, finish))
    }

    /// Computes a given answer again, in blocks: far less than what it cost to find it token by token.
    fn verify(&self, a: &Ask, generated: &[u32]) -> Result<(GenClaim, Option<usize>), String> {
        let (first, n) = (a.prompt.len() - 1, self.model.program.ops.len());
        let mut all = a.prompt.clone();
        all.extend(&generated[..generated.len() - 1]);
        let mut b = self.batch();
        let id = b.open(first, all.len(), &vec![false; n])?;
        let vocab = self.model.program.vocab();
        let (mut at, mut end, mut row, mut wrong) = (0, a.prompt.len(), 0, None);
        while at < all.len() {
            let out = b.step(&[(id, &all[at..end])])?.pop().unwrap_or_default();
            for r in out.chunks_exact(vocab) {
                let tok = match &a.sampler {
                    Some((s, seed)) => pick(r, Some(s), seed, row),
                    None => argmax(r),
                };
                if tok != generated[row] && wrong.is_none() {
                    wrong = Some(row);
                }
                row += 1;
            }
            (at, end) = (end, (end + 64).min(all.len())); // (64 rows of logits at a time)
        }
        let roots = b.finish(id)?.roots;
        Ok((GenClaim { tokens: generated.to_vec(), steps_root: Trace::from_roots(vec![vec![]; roots.len()], roots).root() }, wrong))
    }

    /// One pass over a text: the state of its last token and the roots, as a job of the chain without generation.
    fn embed(&self, tokens: &[u32], f: &Finish) -> Result<Value, String> {
        let t = Instant::now();
        let mut b = self.batch();
        let id = b.open(tokens.len() - 1, tokens.len(), &vec![false; self.model.program.ops.len()])?;
        let rows = b.step(&[(id, tokens)])?.pop().unwrap_or_default(); // the state of the last token only, or of every token
        if rows.is_empty() || rows.len() % f.d != 0 {
            return Err("the states of the program do not have the size of the last step".into());
        }
        let state = rows[rows.len() - f.d..].to_vec();
        let roots = b.finish(id)?.roots;
        let root = Trace::from_roots(vec![vec![]; roots.len()], roots).root();
        let v = f.row(&state);
        let len = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(f64::MIN_POSITIVE);
        let embedding: Vec<f32> = v.iter().map(|x| (x / len) as f32).collect();
        Ok(json!({ "embedding": embedding, "state": state, "receipt": { "model": hex(&self.id), "program_version": 2, "prompt_commitment": hex(&tokens_commit(tokens)),
            "prompt_tokens": tokens.len(), "generated_tokens": 0, "root": hex(&root), "seconds": t.elapsed().as_secs_f64(), "executions": 1 } }))
    }

    fn health(&self) -> Response {
        let (running, waiting) = *self.places.relock();
        let c = &self.count;
        let get = |x: &AtomicU64| x.load(Ordering::Relaxed);
        Response::json(200, &json!({ "model": hex(&self.id), "program_version": self.model.program.version(), "vocabulary": self.model.program.vocab(), "on_card": self.on_card, "kind": if self.cfg.finish.is_some() { "embedding" } else { "generation" },
            "max_tokens": self.cfg.max_tokens, "active": running, "waiting": waiting, "places": self.cfg.active,
            "since_start": { "requests": get(&c.requests), "refused": get(&c.refused), "failed": get(&c.failed), "tokens_in": get(&c.tokens_in), "tokens_out": get(&c.tokens_out) } }))
    }

    fn handle(&self, s: &mut TcpStream, r: &Request) -> std::io::Result<()> {
        let bad = |s: &mut TcpStream, e: String| write_response(s, &Response::error(400, &e));
        match (r.method.as_str(), r.path.as_str()) {
            ("GET", "/health") => write_response(s, &self.health()),
            ("POST", "/embed") => {
                self.count.requests.fetch_add(1, Ordering::Relaxed);
                let Some(f) = &self.cfg.finish else { return bad(s, "this engine generates text: an embedding model is served with --finish".into()) };
                let Ok(v) = serde_json::from_slice::<Value>(&r.body) else { return bad(s, "a JSON object is expected".into()) };
                let ask = match self.ask(&v, 1) {
                    Ok(a) => a,
                    Err(e) => return bad(s, e),
                };
                let Some(_place) = self.place() else {
                    self.count.refused.fetch_add(1, Ordering::Relaxed);
                    return write_response(s, &Response::error(503, "every place is taken: try again in a moment"));
                };
                self.count.tokens_in.fetch_add(ask.prompt.len() as u64, Ordering::Relaxed);
                match self.embed(&ask.prompt, f) {
                    Ok(v) => write_response(s, &Response::json(200, &v)),
                    Err(e) => {
                        self.count.failed.fetch_add(1, Ordering::Relaxed);
                        write_response(s, &Response::error(500, &e))
                    }
                }
            }
            ("POST", "/generate") | ("POST", "/verify") if self.cfg.finish.is_some() => bad(s, "this engine serves an embedding model: POST /embed".into()),
            ("POST", "/generate") | ("POST", "/verify") => {
                self.count.requests.fetch_add(1, Ordering::Relaxed);
                let Ok(v) = serde_json::from_slice::<Value>(&r.body) else { return bad(s, "a JSON object is expected".into()) };
                let generated = ids(&v["generated"]).unwrap_or_default();
                let check = r.path == "/verify";
                let new = if check { generated.len() } else { v["max_new"].as_u64().unwrap_or(0).min(u32::MAX as u64) as usize };
                let ask = match self.ask(&v, new) {
                    Ok(a) => a,
                    Err(e) => return bad(s, e),
                };
                if check && generated.iter().any(|t| *t as usize >= self.model.program.vocab()) {
                    return bad(s, "a token is not in the vocabulary of the model".into());
                }
                let Some(_place) = self.place() else {
                    self.count.refused.fetch_add(1, Ordering::Relaxed);
                    return write_response(s, &Response::error(503, "every place is taken: try again in a moment"));
                };
                self.count.tokens_in.fetch_add(ask.prompt.len() as u64, Ordering::Relaxed);
                let t = Instant::now();
                if check {
                    let want = v["root"].as_str().unwrap_or_default().to_ascii_lowercase();
                    return match self.verify(&ask, &generated) {
                        Ok((claim, wrong)) => {
                            let same = hex(&gen_root(&claim)) == want;
                            let why = match wrong {
                                Some(i) => format!("token {i} is not the one the model gives"),
                                None if !same => "the tokens are right, the root is not".into(),
                                None => String::new(),
                            };
                            write_response(s, &Response::json(200, &json!({ "ok": wrong.is_none() && same, "why": why, "receipt": self.receipt(&ask.prompt, &claim, t.elapsed().as_secs_f64()) })))
                        }
                        Err(e) => {
                            self.count.failed.fetch_add(1, Ordering::Relaxed);
                            write_response(s, &Response::error(500, &e))
                        }
                    };
                }
                let stop = ids(&v["stop"]).unwrap_or_default();
                let scope = v["scope"].as_str().map(|x| *blake3::Hasher::new_derive_key("vearl/engine/scope/v1").update(x.as_bytes()).finalize().as_bytes());
                s.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n")?;
                let mut line = |v: Value| s.write_all(format!("{v}\n").as_bytes()).and_then(|_| s.flush());
                let mut first = None;
                match self.generate(&ask, new, &stop, scope, |tok| {
                    first.get_or_insert_with(|| t.elapsed().as_secs_f64());
                    self.count.tokens_out.fetch_add(1, Ordering::Relaxed);
                    line(json!({ "t": tok })).is_ok()
                }) {
                    Ok((claim, finish)) => line(json!({ "done": true, "finish": finish, "first_token_s": first, "receipt": self.receipt(&ask.prompt, &claim, t.elapsed().as_secs_f64()) })),
                    Err(e) => {
                        self.count.failed.fetch_add(1, Ordering::Relaxed);
                        line(json!({ "error": e }))
                    }
                }
            }
            _ => write_response(s, &Response::error(404, "GET /health, POST /generate, POST /verify, POST /embed")),
        }
    }
}

/// Serves `model` on `addr` (a loopback address) from background threads; returns the address.
pub fn serve(model: Model, addr: &str, cfg: Config) -> Result<String, String> {
    if model.program.version() != 2 {
        return Err("the engine serves programs of version 2 (`vearl-infermodel fuse`)".into());
    }
    let l = TcpListener::bind(addr).map_err(|e| format!("{addr}: {e}"))?;
    let at = l.local_addr().map_err(|e| e.to_string())?;
    if !at.ip().is_loopback() {
        return Err("the engine has no authentication: it only listens on a loopback address".into());
    }
    model.check()?;
    let (id, on_card) = (model.id(), model.accel_batch().is_some());
    let most = cfg.active + cfg.waiting + 16;
    let e = Arc::new(Engine { model, id, cfg, on_card, places: Mutex::new((0, 0)), freed: Condvar::new(), count: Counters::default() });
    let open = Arc::new(AtomicUsize::new(0));
    std::thread::spawn(move || {
        for s in l.incoming() {
            let Ok(mut s) = s else { continue };
            if open.fetch_add(1, Ordering::SeqCst) >= most {
                open.fetch_sub(1, Ordering::SeqCst);
                let _ = write_response(&mut s, &Response::error(503, "too many connections"));
                continue;
            }
            let (e, open) = (e.clone(), open.clone());
            std::thread::spawn(move || {
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _ = s.set_read_timeout(Some(Duration::from_secs(10)));
                    let _ = s.set_write_timeout(Some(Duration::from_secs(20)));
                    let _ = s.set_nodelay(true);
                    if let Ok(r) = read_request(&mut s) {
                        let _ = e.handle(&mut s, &r);
                    }
                }));
                open.fetch_sub(1, Ordering::SeqCst);
            });
        }
    });
    Ok(at.to_string())
}

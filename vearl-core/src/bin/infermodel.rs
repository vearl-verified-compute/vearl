//! Large-model files for verified inference jobs (docs/24).
//!   vearl-infermodel build EXPORT_DIR OUT.vmodel        builds the model file from the export of tools/export_qwen3_model.py
//!   vearl-infermodel info MODEL.vmodel                  program size, model id, weights root
//!   vearl-infermodel run MODEL.vmodel TOKEN,TOKEN,...   reference execution: prints the last row of the last tensor and the trace root
//!   vearl-infermodel dispute MODEL.vmodel TOKENS OP CELL   plays a whole dispute between an honest executor and one that changes one cell, locally; prints the sizes and times
use std::path::Path;
use std::time::Instant;
use vearl_core::infer::*;
use vearl_core::infermodel::*;

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// Loads a model file and, in a GPU build, puts its matrix products on the GPU (`VEARL_INFER_GPU=off` keeps the CPU).
fn load(path: &str) -> Model {
    let mut m = Model::load(Path::new(path)).unwrap_or_else(|e| panic!("{e}"));
    if cfg!(feature = "gpu") {
        match m.accelerate() {
            Ok(on) => eprintln!("matrix products on {on}"),
            Err(e) => eprintln!("computed on the CPU ({e})"),
        }
    }
    m
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let t = Instant::now();
    match a.get(1).map(String::as_str) {
        Some("build") => {
            let m = from_export(Path::new(&a[2])).unwrap_or_else(|e| panic!("{e}"));
            eprintln!("built in {:.1} s", t.elapsed().as_secs_f64());
            m.save(Path::new(&a[3])).unwrap_or_else(|e| panic!("{e}"));
            info(&m);
        }
        Some("info") => {
            let m = Model::load(Path::new(&a[2])).unwrap_or_else(|e| panic!("{e}"));
            eprintln!("loaded in {:.1} s", t.elapsed().as_secs_f64());
            info(&m);
        }
        Some("run") => {
            let m = load(&a[2]);
            let toks: Vec<u32> = a[3].split(',').map(|x| x.trim().parse().expect("token id")).collect();
            eprintln!("loaded in {:.1} s", t.elapsed().as_secs_f64());
            let t1 = Instant::now();
            let tensors = run_honest(&m, &Input::Tokens(toks.clone())).unwrap_or_else(|e| panic!("{e}"));
            let run_s = t1.elapsed().as_secs_f64();
            let t2 = Instant::now();
            let trace = Trace::new(tensors);
            let hash_s = t2.elapsed().as_secs_f64();
            let last = trace.tensors.last().unwrap();
            let d = m.program.shapes_for(toks.len()).unwrap().last().unwrap().1;
            println!("{{\"tokens\":{},\"last_row\":{:?},\"trace_root\":\"{}\",\"seconds_run\":{run_s:.2},\"seconds_hash\":{hash_s:.2}}}", toks.len(), &last[last.len() - d..], hex(&trace.root()));
        }
        Some("lean-evidence") => {
            // lean-evidence MODEL TOKENS: a worker that kept only the output of a job; what a dispute costs it (the trace computed again and compared with its roots)
            let mut m = load(&a[2]);
            let n: usize = a[3].parse().expect("number of tokens");
            let vocab = m.program.vocab();
            let toks: Vec<u32> = (0..n).map(|i| ((i * 7919 + 13) % vocab.min(150000)) as u32).collect();
            m.check().unwrap_or_else(|e| panic!("{e}"));
            let (m, w) = (std::sync::Arc::new(m), None::<()>);
            let _ = w;
            let weights = std::sync::Arc::new(m.weights_tree());
            let t0 = Instant::now();
            let (tensors, roots, held) = vearl_core::infer::run_lean_traced(&m, &toks, false).unwrap_or_else(|e| panic!("{e}")).expect("the card takes a lean run");
            let run_s = t0.elapsed().as_secs_f64();
            let p = Prover::shared_lean(m.clone(), weights, tensors, roots, held, toks);
            let last = m.program.ops.len() - 1;
            let sh = m.program.shapes_for(n).unwrap();
            let (mut times, mut ok) = (vec![], true);
            for (i, op) in [last, last / 2, 3, last].into_iter().enumerate() {
                let t1 = Instant::now();
                ok &= p.evidence(op, (op * 131 + 17) % (sh[op].0 * sh[op].1)).is_ok();
                times.push(format!("{:.3}", t1.elapsed().as_secs_f64()));
                let _ = i;
            }
            println!("{{\"tokens\":{n},\"lean_run_s\":{run_s:.3},\"evidence_s\":[{}],\"all_ok\":{ok},\"trace_root\":\"{}\"}}", times.join(","), hex(&p.root()));
        }
        Some("bench") => {
            // bench MODEL TOKENS ITERS: ITERS honest runs of TOKENS tokens (the model is checked once, outside the timing), then the commitment of each trace.
            // One JSON line: timings of the program and of the hashing (min / P50 / P95 / max), the trace root (must be the same for every run), the size.
            let m = load(&a[2]);
            let n: usize = a[3].parse().expect("number of tokens");
            let iters: usize = a[4].parse().expect("number of runs");
            let vocab = m.program.vocab();
            let toks: Vec<u32> = (0..n).map(|i| ((i * 7919 + 13) % vocab.min(150000)) as u32).collect();
            m.check().unwrap_or_else(|e| panic!("{e}"));
            if m.program.version() == 2 {
                // the path of a worker: the rows go through the engine of version 2, which hashes them on the way
                let mut keep = vec![false; m.program.ops.len()];
                *keep.last_mut().unwrap() = true;
                let mut times = vec![];
                let mut root = String::new();
                for i in 0..iters + 1 {
                    let t1 = Instant::now();
                    let out = vearl_core::stream::run_keep(&m, &toks, 1, &keep, None).unwrap_or_else(|e| panic!("{e}"));
                    let r = hex(&Trace::from_roots(out.kept, out.roots).root());
                    assert!(root.is_empty() || root == r, "the trace root changed between two runs of the same input");
                    root = r;
                    if i > 0 {
                        times.push(t1.elapsed().as_secs_f64());
                    }
                }
                times.sort_by(|a, b| a.partial_cmp(b).unwrap());
                println!("{{\"tokens\":{n},\"runs\":{iters},\"program_version\":2,\"run_and_hash_s\":{{\"min\":{:.4},\"p50\":{:.4},\"max\":{:.4}}},\"trace_root\":\"{root}\"}}", times[0], times[times.len() / 2], times[times.len() - 1]);
                return;
            }
            let epoch = || std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs_f64();
            eprintln!("BENCH_START {:.3}", epoch());
            let (mut run_t, mut hash_t) = (vec![], vec![]);
            let (mut root, mut values) = (String::new(), 0usize);
            for i in 0..iters + 1 {
                let t1 = Instant::now();
                // VEARL_BENCH_LEAN=1: the run of a worker that keeps the trace on the card (only the output comes back; the rest is computed again if a dispute asks)
                let lean = std::env::var("VEARL_BENCH_LEAN").is_ok_and(|v| v == "1").then(|| vearl_core::infer::run_lean_traced(&m, &toks, false).unwrap_or_else(|e| panic!("{e}"))).flatten();
                let (tensors, roots) = match lean {
                    Some((t, r, _)) => (t, Some(r)),
                    None => run_honest_traced(&m, &Input::Tokens(toks.clone())).unwrap_or_else(|e| panic!("{e}")),
                };
                let r = t1.elapsed().as_secs_f64();
                values = tensors.iter().map(|t| t.len()).sum();
                let t2 = Instant::now();
                // the roots come from the card when it hashed the tensors (the trace tree is built here), otherwise the CPU hashes everything
                let tr = match roots {
                    Some(r) => Trace::from_roots(tensors, r),
                    None => Trace::new(tensors),
                };
                let h = t2.elapsed().as_secs_f64();
                let rt = hex(&tr.root());
                if !root.is_empty() && root != rt {
                    panic!("the trace root changed between two runs of the same input");
                }
                root = rt;
                if i > 0 {
                    run_t.push(r); // the first run also pays for the one-time costs (pinned memory, first launches): not counted
                    hash_t.push(h);
                }
            }
            eprintln!("BENCH_END {:.3}", epoch());
            let st = |v: &mut Vec<f64>| {
                v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let q = |p: f64| v[((p * v.len() as f64) as usize).min(v.len() - 1)];
                format!("{{\"min\":{:.4},\"p50\":{:.4},\"p95\":{:.4},\"max\":{:.4}}}", v[0], q(0.5), q(0.95), v[v.len() - 1])
            };
            println!("{{\"tokens\":{n},\"runs\":{iters},\"values\":{values},\"run_s\":{},\"hash_s\":{},\"trace_root\":\"{root}\"}}", st(&mut run_t), st(&mut hash_t));
        }
        Some("fuse") => {
            // fuse IN.vmodel OUT.vmodel [POSITIONS THETA]: the model as a program of version 2 (docs/28), with Rope tables for POSITIONS positions
            let m = Model::load(Path::new(&a[2])).unwrap_or_else(|e| panic!("{e}"));
            let (positions, theta) = (a.get(4).map_or(0, |x| x.parse().expect("positions")), a.get(5).map_or(1e6, |x| x.parse().expect("theta")));
            let f = fuse(&m, positions, theta).unwrap_or_else(|e| panic!("{e}"));
            f.save(Path::new(&a[3])).unwrap_or_else(|e| panic!("{e}"));
            info(&f);
        }
        Some("bench-stream") => bench_stream(&a),
        Some("nll") => {
            // nll MODEL TOKENS.u32 LEN OUT_SCALE [FROM]: mean -log p of every next token of each window of LEN tokens of the file, from position FROM; the logits are the integers of the
            // verified program times OUT_SCALE (a measure of quality, in floating point: not part of any proof)
            let m = load(&a[2]);
            let raw: Vec<u32> = std::fs::read(&a[3]).unwrap().chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
            let (len, scale): (usize, f64) = (a[4].parse().unwrap(), a[5].parse().unwrap());
            let from: usize = a.get(6).map_or(0, |x| x.parse().unwrap());
            let (vocab, none) = (m.program.vocab(), vec![false; m.program.ops.len()]);
            let mut e = m.accel_batch().expect("a model of version 2 on a card");
            let (mut sum, mut n) = (0f64, 0usize);
            for w in raw.chunks_exact(len) {
                let id = e.open(from, len, &none).unwrap_or_else(|x| panic!("{x}"));
                let (mut at, mut row) = (0, from);
                while at < len {
                    let end = (at + 256).min(len);
                    let out = e.step(&[(id, &w[at..end])]).unwrap_or_else(|x| panic!("{x}")).pop().unwrap();
                    at = end;
                    for r in out.chunks_exact(vocab) {
                        if row + 1 < len {
                            let top = *r.iter().max().unwrap() as f64;
                            let z: f64 = r.iter().map(|v| ((*v as f64 - top) * scale).exp()).sum();
                            sum += z.ln() - (r[w[row + 1] as usize] as f64 - top) * scale;
                            n += 1;
                        }
                        row += 1;
                    }
                }
                e.close(id);
            }
            println!("{{\"len\":{len},\"from\":{from},\"predictions\":{n},\"nll\":{:.5},\"perplexity\":{:.4}}}", sum / n as f64, (sum / n as f64).exp());
        }
        Some("finish") => finish(&a),
        Some("generate") => {
            // greedy generation as ONE job (docs/24 section 15): one program run per token; prints the tokens and the generation root an executor reveals
            let m = load(&a[2]);
            let prompt: Vec<u32> = a[3].split(',').map(|x| x.trim().parse().expect("token id")).collect();
            let n: u32 = a[4].parse().expect("number of tokens");
            let eos: Option<u32> = a.get(5).map(|x| x.parse().expect("eos id"));
            let t1 = Instant::now();
            let w = std::sync::Arc::new(m.weights_tree());
            // with VEARL_INC_DEBUG the generation prints BENCH_START / BENCH_END around its steps (the check of the model excluded): benchmarks sample the card between them
            let p = Prover::generate(std::sync::Arc::new(m), w, prompt, n, eos, None).unwrap_or_else(|e| panic!("{e}"));
            let c = p.claim().unwrap();
            println!("{{\"generated\":{:?},\"steps\":{},\"steps_root\":\"{}\",\"root\":\"{}\",\"seconds\":{:.1}}}", c.tokens, c.tokens.len(), hex(&c.steps_root), hex(&p.root()), t1.elapsed().as_secs_f64());
        }
        Some("generate-par") => {
            // generate-par MODEL TOKENS N JOBS : JOBS generations at the same time in this process, one thread each, sharing the model (and its copy on the card) as a node does
            let m = load(&a[2]);
            let prompt: Vec<u32> = a[3].split(',').map(|x| x.trim().parse().expect("token id")).collect();
            let n: u32 = a[4].parse().expect("number of tokens");
            let jobs: usize = a[5].parse().expect("number of jobs");
            let (model, w) = (std::sync::Arc::new(m.clone()), std::sync::Arc::new(m.weights_tree()));
            // one warm-up job, alone, so that the weights are on the card and the tuner has run
            Prover::generate_checked(model.clone(), w.clone(), prompt.clone(), 3, None, None, None).unwrap_or_else(|e| panic!("{e}"));
            let epoch = || std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs_f64();
            let gate = std::sync::Arc::new(std::sync::Barrier::new(jobs));
            eprintln!("BENCH_START {:.3}", epoch());
            let t = Instant::now();
            let hs: Vec<_> = (0..jobs)
                .map(|_| {
                    let (model, w, prompt, gate) = (model.clone(), w.clone(), prompt.clone(), gate.clone());
                    std::thread::spawn(move || {
                        gate.wait();
                        let t = Instant::now();
                        let p = Prover::generate_checked(model, w, prompt, n, None, None, None).unwrap_or_else(|e| panic!("{e}"));
                        (hex(&p.root()), t.elapsed().as_secs_f64())
                    })
                })
                .collect();
            let res: Vec<(String, f64)> = hs.into_iter().map(|h| h.join().unwrap()).collect();
            let wall = t.elapsed().as_secs_f64();
            eprintln!("BENCH_END {:.3}", epoch());
            let same = res.iter().all(|r| r.0 == res[0].0);
            let slowest = res.iter().map(|r| r.1).fold(0.0, f64::max);
            println!("{{\"jobs\":{jobs},\"steps_each\":{n},\"wall_s\":{wall:.3},\"slowest_job_s\":{slowest:.3},\"tokens_per_s_total\":{:.1},\"roots_equal\":{same},\"root\":\"{}\"}}", (jobs as f64 * n as f64) / wall, res[0].0);
        }
        Some("gen-dispute") => {
            // gen-dispute MODEL TOKENS N STEP OP : an honest executor against one that puts a wrong value in operation OP at step STEP of the generation; plays the whole dispute locally
            let m = load(&a[2]);
            let prompt: Vec<u32> = a[3].split(',').map(|x| x.trim().parse().expect("token id")).collect();
            let lie = a[6] == "lie"; // `gen-dispute MODEL TOKENS N STEP lie`: right steps, one wrong token
            let (n, step, op): (u32, usize, usize) = (a[4].parse().unwrap(), a[5].parse().unwrap(), if lie { 0 } else { a[6].parse().unwrap() });
            let (model, w) = (std::sync::Arc::new(m.clone()), std::sync::Arc::new(m.weights_tree()));
            let t1 = Instant::now();
            let good = Prover::generate(model.clone(), w.clone(), prompt.clone(), n, None, None).unwrap_or_else(|e| panic!("{e}"));
            let mut bad = Prover::generate(model, w, prompt.clone(), n, None, if lie { None } else { Some((step, op)) }).unwrap_or_else(|e| panic!("{e}"));
            if lie {
                let t = bad.claim().unwrap().tokens[step];
                bad.lie_about_token(step, (t + 1) % 151_936);
            }
            println!("two generations of {n} tokens computed in {:.1} s; roots {} / {}", t1.elapsed().as_secs_f64(), hex(&good.root()[..6]), hex(&bad.root()[..6]));
            let ctx = Ctx::for_tokens(m.program.clone(), m.weights_root(), prompt).and_then(|c| c.with_gen(n, None)).unwrap_or_else(|e| panic!("{e}"));
            let mut d = Dispute::new(ctx, good.root(), bad.root()).unwrap_or_else(|e| panic!("{e}"));
            let (mut moves, mut bytes) = (0usize, 0usize);
            let (mut each, mut judge) = ([(0f64, 0f64); 2], 0f64); // seconds of each party (total, longest move), longest check by the chain
            let t2 = Instant::now();
            while d.outcome().is_none() {
                let mut moved = false;
                for party in d.waiting_for() {
                    let pr = if party == Party::A { &good } else { &bad };
                    let t3 = Instant::now();
                    let mv = pr.next_move(&d, party);
                    let spent = t3.elapsed().as_secs_f64();
                    let (sum, max) = &mut each[(party == Party::B) as usize];
                    (*sum, *max) = (*sum + spent, max.max(spent));
                    if let Some(mv) = mv {
                        bytes += bincode::serialize(&mv).map(|b| b.len()).unwrap_or(0);
                        let t4 = Instant::now();
                        d.mv(party, mv).unwrap_or_else(|e| panic!("{e}"));
                        judge = judge.max(t4.elapsed().as_secs_f64());
                        moves += 1;
                        moved = true;
                        break;
                    }
                }
                assert!(moved, "nobody can move");
            }
            println!("dispute over after {moves} moves, {bytes} bytes of moves, {:.1} s: {:?} (honest is A, the cheater is B)", t2.elapsed().as_secs_f64(), d.outcome().unwrap());
            println!("honest party: {:.2} s in all, longest move {:.2} s; cheater (on the CPU): {:.2} s; longest check of a move by the chain {:.4} s", each[0].0, each[0].1, each[1].0, judge);
        }
        Some("dispute") => dispute(&a),
        Some("genesis-entry") => {
            let m = Model::load(Path::new(&a[2])).unwrap_or_else(|e| panic!("{e}"));
            let e = vearl_core::genesis::model_entry(&vearl_core::inferjob::ModelGenesis { program: m.program.clone(), weights_root: m.weights_root() });
            std::fs::write(&a[3], serde_json::to_string(&e).unwrap()).unwrap_or_else(|e| panic!("{e}"));
            println!("genesis entry of model {} written to {} ({} bytes)", hex(&m.id()), a[3], e.program.len() / 2);
        }
        _ => eprintln!("usage: vearl-infermodel build EXPORT_DIR OUT | info MODEL | run MODEL TOKENS | finish FIN.bin STATE.i16 [--mean] | generate MODEL TOKENS N [EOS] | gen-dispute MODEL TOKENS N STEP OP | dispute MODEL TOKENS OP CELL | genesis-entry MODEL OUT.json"),
    }
}

/// bench-stream MODEL PROMPTS GEN [SEQS]: for each prompt length of the list (`32,512,...`), SEQS sequences (1) generate GEN tokens together with the engine of
/// version 2, commitments included. One JSON line per length: time to the first token, time per step (one token for every sequence), root.
fn bench_stream(a: &[String]) {
    use vearl_core::stream::{BatchEngine, CpuBatch};
    let m = load(&a[2]);
    m.check().unwrap_or_else(|e| panic!("{e}"));
    let gen: usize = a[4].parse().expect("tokens to generate");
    // VEARL_BENCH_TOKENS=FILE.u32: a real text; without it the tokens are arbitrary numbers, on which the attention spreads differently
    let text: Option<Vec<u32>> = std::env::var("VEARL_BENCH_TOKENS").ok().map(|f| std::fs::read(&f).expect("token file").chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect());
    let seqs: usize = a.get(5).map_or(1, |x| x.parse().expect("sequences"));
    let vocab = m.program.vocab();
    let none = vec![false; m.program.ops.len()];
    let (mut e, card): (Box<dyn BatchEngine + '_>, bool) = match m.accel_batch() {
        Some(b) => (b, true),
        None => (Box::new(CpuBatch::new(&m)), false),
    };
    let argmax = |row: &[i16]| row.iter().enumerate().fold((0usize, i16::MIN), |b, (i, v)| if *v > b.1 { (i, *v) } else { b }).0 as u32;
    let mut first = true;
    for n in a[3].split(',').map(|x| x.trim().parse::<usize>().expect("prompt length")) {
        let mut once = |gen: usize| {
            let prompts: Vec<Vec<u32>> = (0..seqs)
                .map(|s| match &text {
                    Some(t) => (0..n).map(|i| t[(s * 997 + i) % t.len()] % vocab as u32).collect(),
                    None => (0..n).map(|i| (((i + s * 101) * 7919 + 13) % vocab.min(150000)) as u32).collect(),
                })
                .collect();
            let ids: Vec<usize> = prompts.iter().map(|_| e.open(n - 1, n + gen, &none).unwrap_or_else(|x| panic!("{x}"))).collect();
            let t = Instant::now();
            let feeds: Vec<(usize, &[u32])> = ids.iter().zip(&prompts).map(|(i, p)| (*i, &p[..])).collect();
            let mut rows = e.step(&feeds).unwrap_or_else(|x| panic!("{x}"));
            let ttft = t.elapsed().as_secs_f64();
            let mut steps = vec![];
            for _ in 1..gen {
                let t = Instant::now();
                let next: Vec<[u32; 1]> = rows.iter().map(|r| [argmax(&r[r.len() - vocab..])]).collect();
                let feeds: Vec<(usize, &[u32])> = ids.iter().zip(&next).map(|(i, x)| (*i, &x[..])).collect();
                rows = e.step(&feeds).unwrap_or_else(|x| panic!("{x}"));
                steps.push(t.elapsed().as_secs_f64());
            }
            let t = Instant::now();
            let roots: Vec<_> = ids.iter()
                .map(|i| {
                    let r = e.finish(*i).unwrap_or_else(|x| panic!("{x}")).roots;
                    Trace::from_roots(vec![vec![]; r.len()], r).root()
                })
                .collect();
            (ttft, steps, t.elapsed().as_secs_f64(), hex(&roots[0]))
        };
        if std::mem::take(&mut first) {
            once(4); // the tuner and the first allocations
        }
        let (ttft, mut steps, end, root) = once(gen);
        steps.sort_by(f64::total_cmp);
        let q = |p: f64| steps.get(((p * steps.len() as f64) as usize).min(steps.len().max(1) - 1)).copied().unwrap_or(0.0) * 1000.0;
        let total: f64 = steps.iter().sum();
        println!(
            "{{\"prompt\":{n},\"gen\":{gen},\"sequences\":{seqs},\"card\":{card},\"ttft_s\":{ttft:.4},\"step_ms\":{{\"p50\":{:.2},\"p95\":{:.2},\"p99\":{:.2}}},\"tokens_per_s\":{:.1},\"finish_s\":{end:.4},\"root\":\"{root}\"}}",
            q(0.5), q(0.95), q(0.99), if total > 0.0 { (seqs * steps.len()) as f64 / total } else { 0.0 }
        );
    }
}

/// The public tail of an embedding model, in floating point, from the verified integer state: `finish FIN.bin STATE.i16 [--mean]`.
/// FIN.bin: see `engine::Finish`. Prints JSON (rows, or the mean of the rows).
fn finish(a: &[String]) {
    let fin = std::fs::read(&a[2]).unwrap_or_else(|e| panic!("{}: {e}", a[2]));
    let fin = vearl_core::engine::Finish::parse(&fin).unwrap_or_else(|e| panic!("{}: {e}", a[2]));
    let d = fin.d;
    let raw = std::fs::read(&a[3]).unwrap_or_else(|e| panic!("{}: {e}", a[3]));
    let state: Vec<i16> = raw.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
    assert!(!state.is_empty() && state.len() % d == 0, "the state is not a whole number of rows of {d}");
    let rows: Vec<Vec<f64>> = state.chunks(d).map(|r| fin.row(r)).collect();
    if a.iter().any(|x| x == "--mean") {
        let mean: Vec<f64> = (0..d).map(|i| rows.iter().map(|r| r[i]).sum::<f64>() / rows.len() as f64).collect();
        println!("{}", serde_json::to_string(&mean).unwrap());
    } else {
        println!("{}", serde_json::to_string(&rows).unwrap());
    }
}

fn info(m: &Model) {
    let t = std::time::Instant::now();
    let root = m.weights_root();
    println!("operations {}", m.program.ops.len());
    println!("matrices {} ({} rows)", m.program.mats.len(), m.program.total_rows());
    println!("tables {}", m.program.tables.len());
    println!("weights root {}", hex(&root));
    println!("model id {}", hex(&m.id()));
    eprintln!("weights root computed in {:.1} s", t.elapsed().as_secs_f64());
}

fn dispute(a: &[String]) {
    use std::sync::Arc;
    let m = Arc::new(Model::load(Path::new(&a[2])).unwrap_or_else(|e| panic!("{e}")));
    let toks: Vec<u32> = a[3].split(',').map(|x| x.trim().parse().expect("token id")).collect();
    let (op, cell): (usize, usize) = (a[4].parse().expect("operation"), a[5].parse().expect("cell"));
    let t = Instant::now();
    let weights = Arc::new(m.weights_tree());
    println!("weights tree {:.1} s", t.elapsed().as_secs_f64());
    let honest = run_input(&m, &Input::Tokens(toks.clone()), &mut |_, _, v| v).unwrap();
    let t = Instant::now();
    let cheat = run_input(&m, &Input::Tokens(toks.clone()), &mut |k, c, v| if k == op && c == cell { if v >= 32766 { v - 1 } else { v + 1 } } else { v }).unwrap();
    println!("cheating run {:.1} s", t.elapsed().as_secs_f64());
    let t = Instant::now();
    let (h, c) = (Prover::shared(m.clone(), weights.clone(), honest, toks.clone()), Prover::shared(m.clone(), weights.clone(), cheat, toks.clone()));
    println!("traces committed {:.1} s; roots {} / {}", t.elapsed().as_secs_f64(), hex(&h.trace.root()[..6]), hex(&c.trace.root()[..6]));
    let ctx = Ctx::for_tokens(m.program.clone(), m.weights_root(), toks).unwrap();
    let mut d = Dispute::new(ctx, h.trace.root(), c.trace.root()).unwrap();
    let (mut rounds, mut bytes, mut biggest) = (0, 0usize, 0usize);
    let t = Instant::now();
    let loser = loop {
        if let Some(l) = d.outcome() {
            break l;
        }
        rounds += 1;
        assert!(rounds < 500, "no end");
        for (p, pr) in [(Party::A, &h), (Party::B, &c)] {
            if let Some(mv) = pr.next_move(&d, p) {
                let n = bincode::serialize(&mv).unwrap().len();
                bytes += n;
                biggest = biggest.max(n);
                d.mv(p, mv).unwrap_or_else(|e| panic!("{e}"));
            }
        }
    };
    println!("loser {loser:?} after {rounds} rounds, {bytes} bytes of moves (largest {biggest}), {:.1} s", t.elapsed().as_secs_f64());
}

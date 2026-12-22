//! The engine of a service: same answers and same roots as a job of the chain, checks of the answers of others, limits.
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::time::Duration;
use vearl_core::engine::*;
use vearl_core::infer::*;

#[path = "support/infer_lm.rs"]
mod lm;
use lm::*;

fn v2() -> Model {
    let a = model();
    let p = a.program.fused().unwrap();
    Model::new(p, a.mats, a.tables)
}
fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}
fn call(at: &str, path: &str, v: &Value) -> (u16, Vec<Value>) {
    let b = v.to_string();
    let mut s = TcpStream::connect(at).unwrap();
    s.write_all(format!("POST {path} HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{b}", b.len()).as_bytes()).unwrap();
    let mut out = String::new();
    s.read_to_string(&mut out).unwrap();
    let (h, body) = out.split_once("\r\n\r\n").unwrap();
    (h.split(' ').nth(1).unwrap().parse().unwrap(), body.lines().filter_map(|l| serde_json::from_str(l).ok()).collect())
}
fn tokens(l: &[Value]) -> Vec<u32> {
    l.iter().filter_map(|x| x["t"].as_u64()).map(|x| x as u32).collect()
}

#[test]
fn an_answer_has_the_root_of_the_job_of_the_chain_and_can_be_checked() {
    let m = v2();
    let at = serve(m.clone(), "127.0.0.1:0", Config::default()).unwrap();
    let (m, w) = (Arc::new(m.clone()), Arc::new(m.weights_tree()));
    let seed = [7u8; 32];
    for sampling in [None, Some(Sampling { top_k: 8, unit: 40 })] {
        let p = Prover::generate_sampled(m.clone(), w.clone(), toks(9), 12, None, None, sampling.map(|s| (s, seed))).unwrap();
        let c = p.claim().unwrap();
        let mut q = json!({ "tokens": toks(9), "max_new": 12 });
        if let Some(s) = sampling {
            q["sampling"] = json!({ "top_k": s.top_k, "unit": s.unit, "seed": hex(&seed) });
        }
        let (st, l) = call(&at, "/generate", &q);
        assert_eq!(st, 200);
        assert_eq!(tokens(&l), c.tokens);
        let last = l.last().unwrap();
        assert_eq!((last["finish"].as_str(), last["receipt"]["root"].as_str()), (Some("length"), Some(hex(&p.root()).as_str())));
        assert_eq!(last["receipt"]["model"], hex(&m.id()));
        // checked by an engine that did not make it
        q["generated"] = json!(c.tokens);
        q["root"] = json!(hex(&p.root()));
        assert_eq!(call(&at, "/verify", &q).1[0]["ok"], true);
        let mut lie = c.tokens.clone();
        lie[5] = (lie[5] + 1) % VOCAB as u32;
        q["generated"] = json!(lie);
        let r = &call(&at, "/verify", &q).1[0];
        assert_eq!(r["ok"], false);
        assert!(r["why"].as_str().unwrap().contains("token 5"), "{r}");
        q["generated"] = json!(c.tokens);
        q["root"] = json!(hex(&[1u8; 32]));
        assert_eq!(call(&at, "/verify", &q).1[0]["ok"], false);
    }
    // a stop token ends the answer; the root is the one of the shorter answer
    let c = Prover::generate(m.clone(), w.clone(), toks(9), 12, None, None).unwrap().claim().unwrap().tokens.clone();
    let k = c.iter().position(|t| *t == c[3]).unwrap();
    let (_, l) = call(&at, "/generate", &json!({ "tokens": toks(9), "max_new": 12, "stop": [c[3]] }));
    assert_eq!((tokens(&l), l.last().unwrap()["finish"].as_str()), (c[..=k].to_vec(), Some("stop")));
    let short = Prover::generate(m, w, toks(9), 12, Some(c[3]), None).unwrap();
    assert_eq!(l.last().unwrap()["receipt"]["root"], hex(&short.root()));
}

#[test]
fn bad_requests_and_crowds_are_refused() {
    let at = serve(v2(), "127.0.0.1:0", Config { active: 1, waiting: 1, patience: Duration::from_millis(1), max_tokens: 40, finish: None }).unwrap();
    for q in [json!({}), json!({ "tokens": [], "max_new": 3 }), json!({ "tokens": [1], "max_new": 0 }), json!({ "tokens": [1, 99999], "max_new": 2 }), json!({ "tokens": [1, -2], "max_new": 2 }), json!({ "tokens": toks(30), "max_new": 20 }), json!({ "tokens": [1], "max_new": 2, "sampling": { "top_k": 1, "unit": 1, "seed": "00" } }), json!([1, 2])] {
        let (st, l) = call(&at, "/generate", &q);
        assert_eq!(st, 400, "{q} -> {l:?}");
    }
    assert_eq!(call(&at, "/nothing", &json!({})).0, 404);
    let hs: Vec<_> = (0..12).map(|_| { let at = at.clone(); std::thread::spawn(move || call(&at, "/generate", &json!({ "tokens": toks(9), "max_new": 30 })).0) }).collect();
    let st: Vec<u16> = hs.into_iter().map(|h| h.join().unwrap()).collect();
    assert!(st.iter().all(|s| *s == 200 || *s == 503) && st.contains(&200) && st.contains(&503), "{st:?}");
    // the places come back
    std::thread::sleep(Duration::from_millis(200));
    assert_eq!(call(&at, "/generate", &json!({ "tokens": toks(9), "max_new": 2 })).0, 200);
    assert!(serve(v2(), "0.0.0.0:0", Config::default()).is_err(), "never on a public address");
    assert!(serve(model(), "127.0.0.1:0", Config::default()).is_err(), "version 1");
}

/// The last step in floating point for states of `d` values: scale 0.5, no rotation, a factor of 2 on the first value.
fn last_step(d: usize) -> Vec<u8> {
    let mut b = b"VFIN0001".to_vec();
    b.extend((d as u32).to_le_bytes());
    b.extend(0.5f64.to_le_bytes());
    b.extend(0f64.to_le_bytes());
    (0..d).for_each(|i| b.extend((if i == 0 { 2f32 } else { 1.0 }).to_le_bytes()));
    (0..d * d).for_each(|i| b.extend((if i / d == i % d { 1f32 } else { 0.0 }).to_le_bytes()));
    b
}

#[test]
fn an_embedding_has_the_root_of_the_job_of_the_chain() {
    let m = v2();
    let f = last_step(VOCAB); // (the small model ends with VOCAB values: as good a state as another)
    assert!(Finish::parse(&f[..f.len() - 1]).is_err() && Finish::parse(b"VFIN0001").is_err());
    let at = serve(m.clone(), "127.0.0.1:0", Config { finish: Some(Finish::parse(&f).unwrap()), ..Config::default() }).unwrap();
    let (m, w) = (Arc::new(m.clone()), Arc::new(m.weights_tree()));
    for n in [1usize, 23, 39] {
        let p = Prover::stream_pass(m.clone(), w.clone(), toks(n), 1, None).unwrap();
        let (st, l) = call(&at, "/embed", &json!({ "tokens": toks(n) }));
        assert_eq!((st, l[0]["receipt"]["root"].as_str()), (200, Some(hex(&p.root()).as_str())));
        let get = |k: &str| -> Vec<f64> { l[0][k].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect() };
        let (state, e) = (get("state"), get("embedding"));
        let size = state.iter().enumerate().map(|(i, x)| x * x * if i == 0 { 4.0 } else { 1.0 }).sum::<f64>().sqrt();
        for i in 0..VOCAB {
            assert!((e[i] - state[i] * if i == 0 { 2.0 } else { 1.0 } / size).abs() < 1e-6, "value {i}");
        }
    }
    assert_eq!(call(&at, "/generate", &json!({ "tokens": [1], "max_new": 2 })).0, 400);
    assert_eq!(call(&at, "/embed", &json!({ "tokens": [99999] })).0, 400);
    let text = serve(v2(), "127.0.0.1:0", Config::default()).unwrap();
    assert_eq!(call(&text, "/embed", &json!({ "tokens": [1] })).0, 400);
}

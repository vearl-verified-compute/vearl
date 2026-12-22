//! Hardening of the network layer (audit 2026-12): replies a client does not read, job data from strangers, lists of operations, learned addresses.
use std::time::{Duration, Instant};
use vearl_core::chain::*;
use vearl_core::net::*;

fn plain_node() -> NodeHandle {
    spawn_node(NodeConfig { genesis: devnet_genesis(), listen: "127.0.0.1:0".into(), peers: vec![], mine_key: None, use_gpu: false, log: false, worker: None, data_dir: None }).unwrap()
}

#[test]
fn a_client_that_never_reads_cannot_make_the_node_hold_its_replies() {
    let node = plain_node();
    let mut c = Conn::connect(&node.addr).unwrap();
    // 60 link tests of 8 MiB (480 MiB of replies) without reading a byte
    for _ in 0..60 {
        if c.send(&Msg::GetProbe { bytes: PROBE_MAX, nonce: 1 }).is_err() {
            break;
        }
    }
    std::thread::sleep(Duration::from_millis(1500));
    // the replies queued for it are bounded (per connection and for the node), the connection was cut, the node still answers
    assert!(out_queued_bytes() <= 192 << 20, "queued {} bytes", out_queued_bytes());
    let t = Instant::now();
    assert!(matches!(request(&node.addr, &Msg::GetStatus).unwrap(), Msg::Status { .. }));
    assert!(t.elapsed() < Duration::from_secs(5));
    drop(c);
    // once the connection is gone nothing stays counted
    let end = Instant::now() + Duration::from_secs(15);
    while out_queued_bytes() > 0 && Instant::now() < end {
        std::thread::sleep(Duration::from_millis(100));
    }
    assert_eq!(out_queued_bytes(), 0, "the queue counter must come back to zero");
    node.stop();
}

#[test]
fn a_node_that_is_not_a_worker_refuses_job_data() {
    use std::net::IpAddr;
    let stranger: Option<IpAddr> = Some("203.0.113.7".parse().unwrap());
    let local: Option<IpAddr> = Some("127.0.0.1".parse().unwrap());
    assert!(!put_allowed(false, stranger), "a plain node takes no job data from a stranger");
    assert!(!put_allowed(false, None));
    assert!(put_allowed(false, local), "a user's own client gives its job to its own node");
    assert!(put_allowed(false, Some("::1".parse().unwrap())));
    assert!(put_allowed(true, stranger), "a worker takes the data of its clients");
    // and a node really answers a local client
    let node = plain_node();
    let r = request(&node.addr, &Msg::PutJob { a: vec![0; 4], b: vec![0; 4] }).unwrap();
    assert!(matches!(r, Msg::Ack { .. }), "{r:?}");
    node.stop();
}

#[test]
fn a_list_of_operations_is_short_and_without_repetition() {
    assert!(ops_list_ok(&[0, 1, 2], 3));
    assert!(!ops_list_ok(&[], 3));
    assert!(!ops_list_ok(&[0, 0], 3), "the same operation twice");
    assert!(!ops_list_ok(&[3], 3), "an operation that does not exist");
    let many: Vec<u8> = (0..=255u8).collect();
    assert!(ops_list_ok(&many, 256));
    assert!(!ops_list_ok(&vec![0u8; 1_000_000], 256), "a million copies of one operation");
}

#[test]
fn only_literal_public_looking_addresses_are_learned() {
    assert!(learned_addr_ok("203.0.113.7:9000"));
    assert!(learned_addr_ok("[2001:db8::1]:9000"));
    assert!(!learned_addr_ok("seed.example.org:9000"), "a name would make the node resolve whatever a stranger says");
    assert!(!learned_addr_ok("169.254.169.254:80"), "cloud metadata address");
    assert!(!learned_addr_ok("0.0.0.0:9000"));
    assert!(!learned_addr_ok("224.0.0.1:9000"));
    assert!(!learned_addr_ok("203.0.113.7:0"));
    assert!(!learned_addr_ok("203.0.113.7"));
}

use std::io::{Read, Write};
use vearl_core::api::route;
use vearl_core::httpmini::{serve, Request, Response};

fn get(path: &str, peer: &str) -> Request {
    Request { method: "GET".into(), path: path.into(), query: String::new(), body: vec![], peer: peer.into() }
}

#[test]
fn the_public_api_limits_each_visitor_and_the_heavy_routes_together() {
    let node = plain_node();
    // a visitor that hammers a cheap route is told to wait, the machine itself is never limited
    let stranger = (0..120).filter(|_| route(&node.shared, get("/api/status", "203.0.113.9")).status == 429).count();
    assert!(stranger >= 40, "only {stranger} refused out of 120");
    assert!((0..120).all(|_| route(&node.shared, get("/api/status", "127.0.0.1")).status == 200));
    // lookups that walk the chain are limited for every visitor together
    let id = "ab".repeat(32);
    let heavy = (0..40).filter(|i| route(&node.shared, get(&format!("/api/tx/{id}"), &format!("198.51.100.{}", i + 1))).status == 429).count();
    assert!(heavy >= 25, "only {heavy} heavy requests refused out of 40");
    node.stop();
}

#[test]
fn an_http_handler_that_panics_does_not_use_up_the_places() {
    let addr = serve("127.0.0.1:0", |req| if req.path == "/boom" { panic!("handler bug") } else { Response::error(404, "x") }).unwrap();
    let ask = |path: &str| -> String {
        let mut s = std::net::TcpStream::connect(&addr).unwrap();
        s.write_all(format!("GET {path} HTTP/1.1\r\nHost: x\r\n\r\n").as_bytes()).unwrap();
        let mut out = String::new();
        let _ = s.read_to_string(&mut out);
        out
    };
    for _ in 0..70 {
        let _ = ask("/boom"); // more than the 64 places
    }
    std::thread::sleep(Duration::from_millis(300));
    assert!(ask("/other").starts_with("HTTP/1.1 404"), "the server must still answer after 70 panicking requests");
}

/// The position of a message in `Msg` is its number on the wire: a message added in the middle would change the meaning of the next ones for the nodes of an earlier release.
#[test]
fn the_numbers_of_the_messages_do_not_move() {
    let n = |m: &Msg| u32::from_le_bytes(bincode::serialize(m).unwrap()[..4].try_into().unwrap());
    let h = [0u8; 32];
    // released (rc27)
    for (m, want) in [(Msg::GetStatus, 7), (Msg::RelayResponse { resp: vec![] }, RELAY), (Msg::OpsBoxZ(vec![]), RELAY + 2), (Msg::GetProbe { bytes: 0, nonce: 0 }, RELAY + 3), (Msg::Probe(vec![]), RELAY + 4)] {
        assert_eq!(n(&m), want, "{m:?}");
    }
    // since
    for (m, want) in [(Msg::GetBlock(h), RELAY + 6), (Msg::GetInferQuote { model: h, prompt: 0, new: 0, k: 2 }, RELAY + 7), (Msg::InferQuote { floor: 0, most: 0 }, RELAY + 8)] {
        assert_eq!(n(&m), want, "{m:?}");
    }
}
const RELAY: u32 = 68;

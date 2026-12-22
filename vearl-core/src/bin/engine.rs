//! vearl-engine MODEL.vmodel [--listen 127.0.0.1:8700] [--active 16] [--waiting 64] [--max-tokens 8192] [--finish finish.bin] : the local engine of an inference service (src/engine.rs).
use vearl_core::engine::*;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (mut path, mut listen, mut cfg) = (None, "127.0.0.1:8700".to_string(), Config::default());
    let mut it = a.iter();
    while let Some(x) = it.next() {
        let mut val = || it.next().unwrap_or_else(|| panic!("{x}: a value is missing")).clone();
        match x.as_str() {
            "--listen" => listen = val(),
            "--active" => cfg.active = val().parse().expect("--active N"),
            "--waiting" => cfg.waiting = val().parse().expect("--waiting N"),
            "--max-tokens" => cfg.max_tokens = val().parse().expect("--max-tokens N"),
            "--finish" => {
                let f = val();
                let b = std::fs::read(&f).unwrap_or_else(|e| panic!("{f}: {e}"));
                cfg.finish = Some(Finish::parse(&b).unwrap_or_else(|e| panic!("{f}: {e}")));
            }
            _ if !x.starts_with('-') && path.is_none() => path = Some(x.clone()),
            _ => panic!("unknown argument {x}"),
        }
    }
    let path = path.expect("usage: vearl-engine MODEL.vmodel [--listen ADDR] [--active N] [--waiting N] [--max-tokens N] [--finish FILE]");
    let mut m = vearl_core::infer::Model::load(std::path::Path::new(&path)).unwrap_or_else(|e| panic!("{e}"));
    match m.accelerate() {
        Ok(on) => eprintln!("[engine] {path} on {on}"),
        Err(e) => eprintln!("[engine] {path} on the CPU, slowly ({e})"),
    }
    let at = serve(m, &listen, cfg).unwrap_or_else(|e| panic!("{e}"));
    eprintln!("[engine] ready on http://{at}");
    loop {
        std::thread::park();
    }
}

//! The flags that make a worker cheat are for tests only: the node refuses them unless VEARL_TEST_FLAGS=1 (audit 2026-12-21, B6).
use std::process::Command;

fn run(flag: &str, env: Option<&str>) -> std::process::Output {
    let mut c = Command::new(env!("CARGO_BIN_EXE_node"));
    c.args(["--listen", "127.0.0.1:0", "--worker", flag]).env_remove("VEARL_TEST_FLAGS");
    if let Some(v) = env {
        c.env("VEARL_TEST_FLAGS", v);
    }
    c.output().unwrap()
}

#[test]
fn a_node_refuses_the_cheating_flags_unless_it_is_told_it_is_a_test() {
    for flag in ["--cheat", "--cheat-act", "--no-serve", "--cheat-garbage", "--cheat-sum", "--cheat-elem", "--cheat-col", "--cheat-l2"] {
        let o = run(flag, None);
        assert_eq!(o.status.code(), Some(2), "{flag} must be refused");
        assert!(String::from_utf8_lossy(&o.stderr).contains("VEARL_TEST_FLAGS"), "{flag}: the message says how to allow it");
        let o = run(flag, Some("0"));
        assert_eq!(o.status.code(), Some(2), "{flag} with VEARL_TEST_FLAGS=0");
    }
}

#[test]
fn the_check_comes_from_the_flag_and_not_from_something_else() {
    // with the variable set, the refusal is gone: the node goes on and stops later for another reason (a worker needs a wallet), never with the test-flag message
    let o = run("--cheat", Some("1"));
    assert!(!String::from_utf8_lossy(&o.stderr).contains("refused: --cheat"), "{}", String::from_utf8_lossy(&o.stderr));
}

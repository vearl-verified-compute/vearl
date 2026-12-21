//! Memory given back to the system.
//!
//! On Linux (glibc) every thread allocates from its own arena and a freed block goes back to its arena, not to the system: a node that runs for days with
//! tens of threads (peers, API, relay) keeps growing in RSS even though the data it holds does not (2026-11: 1 GB after the start, 9.8 GB after six days on the
//! official pool, for a chain that needs 0.8 GB). `malloc_trim(0)` hands the free pages of every arena back to the kernel. A thread does it once a minute.
//! `VEARL_NO_TRIM=1` turns it off, `VEARL_HEAP_LOG=1` prints the figures of the allocator (what the program holds, what the arenas keep free) on every trim.

use std::time::Duration;

#[cfg(all(target_os = "linux", target_env = "gnu"))]
mod imp {
    #[repr(C)]
    struct Mallinfo2 {
        arena: usize,
        ordblks: usize,
        smblks: usize,
        hblks: usize,
        hblkhd: usize,
        usmblks: usize,
        fsmblks: usize,
        uordblks: usize,
        fordblks: usize,
        keepcost: usize,
    }
    extern "C" {
        fn malloc_trim(pad: usize) -> i32;
        fn mallinfo2() -> Mallinfo2;
    }

    pub fn trim() {
        // SAFETY: `malloc_trim` takes the arena locks itself and is safe to call from any thread
        unsafe {
            malloc_trim(0);
        }
    }

    /// (bytes in use by the program, bytes free but kept by the arenas, bytes in big mapped blocks)
    pub fn stats() -> Option<(usize, usize, usize)> {
        // SAFETY: plain read of the allocator counters (glibc 2.33 and later, like the rest of the Linux builds)
        let m = unsafe { mallinfo2() };
        Some((m.uordblks, m.fordblks, m.hblkhd))
    }
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
mod imp {
    pub fn trim() {}
    pub fn stats() -> Option<(usize, usize, usize)> {
        None
    }
}

pub use imp::{stats, trim};

/// Resident memory of this process, in MB (Linux), 0 elsewhere.
pub fn rss_mb() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("VmRSS:")).and_then(|l| l.split_whitespace().nth(1).and_then(|v| v.parse::<u64>().ok())))
        .map_or(0, |kb| kb / 1024)
}

/// "heap: in use X MB, free in arenas Y MB, mapped Z MB, resident R MB" (None where the allocator cannot say).
pub fn report() -> Option<String> {
    let (used, free, mapped) = stats()?;
    Some(format!("heap: in use {} MB, free in arenas {} MB, mapped {} MB, resident {} MB", used >> 20, free >> 20, mapped >> 20, rss_mb()))
}

/// Starts the thread that gives the free memory back once a minute (see the top of this file).
pub fn spawn_trimmer() {
    static ONCE: std::sync::Once = std::sync::Once::new(); // a process may start several nodes (tests): one thread is enough
    ONCE.call_once(|| {
        if std::env::var_os("VEARL_NO_TRIM").is_some() || stats().is_none() {
            return;
        }
        let log = std::env::var_os("VEARL_HEAP_LOG").is_some();
        std::thread::spawn(move || loop {
            std::thread::sleep(Duration::from_secs(60));
            let before = rss_mb();
            let t = std::time::Instant::now();
            trim();
            if log {
                eprintln!("[heap] trim took {} ms, resident {} -> {} MB; {}", t.elapsed().as_millis(), before, rss_mb(), report().unwrap_or_default());
            }
        });
    });
}

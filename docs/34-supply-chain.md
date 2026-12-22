# 34 — From the source to the program people run

| | state |
|---|---|
| Dependencies fixed (`Cargo.lock`, `--locked` in CI), all from crates.io with a checksum | Implemented |
| List of components (SBOM, CycloneDX), `deploy/release/make_sbom.py [--check]`: 372 crates and the Python packages, same bytes at each run | Implemented |
| Known advisories (`cargo audit`), in CI | Implemented, run on every push. 2026-12-22: one advisory, RUSTSEC-2026-0620 (`curve25519-dalek`), only for code that a stable compiler never builds; `vearl-core/build.rs` refuses any other compiler. `bincode` 1.3.3 is no longer maintained |
| Checksums of the packages (`SHA256SUMS.txt`) | Implemented |
| Updates signed with Ed25519, public key built into the miner (docs/22) | Implemented |
| Same source, same program: `node` and `vearl-wallet` built three times on one Linux machine, in two folders: identical SHA-256. With `--remap-path-prefix`, no path of the builder is left in them | **Tested locally**, one machine, one compiler (rustc 1.93.1), CPU build |
| The same on another machine; builds with the card (nvcc) and Windows builds | Not tested |
| Attestation of the build by a third party (Sigstore, GitHub attestations) | Planned: needs the release to be built by CI, today it is built by the team |
| Windows signature (Authenticode) | **None.** See below |
| Weights of the models: the Merkle root is in the genesis; a file with other weights has another model id | Implemented. Where each model comes from, its licence and the revision converted must be published with it: to do for the four models |

## Independent check of a release (Linux, CPU programs)
Same rustc version, then `RUSTFLAGS="--remap-path-prefix=$PWD=/src --remap-path-prefix=$HOME/.cargo=/cargo" cargo build --release --locked --bin node`, and compare the SHA-256 with the published one. For this to work the release must be built with the same flags and publish its rustc version. *To do at the next release.*

## Signing the Windows programs
Windows shows a warning for unsigned programs. A certificate is issued to a legal entity whose identity is verified; the key must be held in a hardware token or a signing service. Steps: (1) legal entity; (2) certificate from a recognised authority, or a cloud signing service; (3) signing in the release script with a time stamp; (4) publication of the name of the signer. Until then the documents say that the programs are not signed, and how to check the SHA-256. **No self-signed certificate: it protects nobody and trains users to accept warnings.**

## Keys

| key | where | if lost | if stolen |
|---|---|---|---|
| release key (updates) | offline, never on a server | miners go on but no longer update by themselves: new download | publish a warning and a release with a new key; the miners that hold the old one accept the thief's updates until they are replaced |
| site and server access | the team | reset by the host | see below |
| faucet, API wallet | the server, limited funds | refund | bounded by the balance: keep it small |

A second release key built into the miner in advance (used only to announce the replacement of the first) would close the "stolen" line. *Planned.*

## When something goes wrong
1. **Stop the spread**: remove the file or the update announcement (the previous one stays valid). 2. **Say it** within the day on the site, GitHub and Discord: what, since when, which versions, what to do. 3. **Keep the evidence** before cleaning: copies of the logs, of the files, dates. 4. **Replace** the keys that the machine held, all of them. 5. **Fix**, with a test that fails without the fix. 6. **Tell** what happened, once users are safe.
A flaw of the consensus on a testnet: publish the version that fixes it with the height from which it applies; never change the genesis of a running network.

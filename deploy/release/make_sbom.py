#!/usr/bin/env python3
"""List of the components of a release (CycloneDX 1.5, JSON), from the lock files: `make_sbom.py OUT.json [VERSION]`. Standard library only (Python 3.11+: tomllib). Same input, same bytes: no date, no random
number, so that anybody can make it again and compare. `make_sbom.py --check` fails if a crate comes from elsewhere than crates.io, or has no checksum."""
import hashlib
import json
import os
import re
import sys
import tomllib

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OWN = ("vearl-core", "vearl-wallet-gui")


def crates():
    seen, bad = {}, []
    for d in OWN:
        with open(os.path.join(ROOT, d, "Cargo.lock"), "rb") as f:
            for p in tomllib.load(f)["package"]:
                if p["name"] in OWN:
                    continue
                if p.get("source") != "registry+https://github.com/rust-lang/crates.io-index" or not re.fullmatch("[0-9a-f]{64}", p.get("checksum", "")):
                    bad.append(f"{p['name']} {p['version']}: {p.get('source', 'no source')}")
                seen.setdefault((p["name"], p["version"]), {"sum": p.get("checksum"), "in": []})["in"].append(d)
    return seen, bad


def main():
    seen, bad = crates()
    if bad:
        sys.exit("not from crates.io, or without a checksum:\n  " + "\n  ".join(bad))
    if sys.argv[1] == "--check":
        return print(f"{len(seen)} crates, all from crates.io with a checksum")
    parts = [{"type": "library", "bom-ref": f"pkg:cargo/{n}@{v}", "name": n, "version": v, "purl": f"pkg:cargo/{n}@{v}", "hashes": [{"alg": "SHA-256", "content": x["sum"]}],
              "properties": [{"name": "vearl:used-by", "value": ",".join(sorted(set(x["in"])))}]} for (n, v), x in sorted(seen.items())]
    with open(os.path.join(ROOT, "gateway", "requirements.txt"), encoding="utf-8") as f:
        parts += [{"type": "library", "bom-ref": f"pkg:pypi/{n}", "name": n, "purl": f"pkg:pypi/{n}", "properties": [{"name": "vearl:used-by", "value": "gateway"}, {"name": "vearl:range", "value": r}]} for n, r in re.findall(r"^([\w-]+)(\S*)", f.read(), re.M)]
    doc = {"bomFormat": "CycloneDX", "specVersion": "1.5", "version": 1, "metadata": {"component": {"type": "application", "name": "vearl", "version": sys.argv[2] if len(sys.argv) > 2 else "unreleased"}}, "components": parts}
    raw = (json.dumps(doc, indent=1) + "\n").encode()
    with open(sys.argv[1], "wb") as f:
        f.write(raw)
    print(f"{len(parts)} components, sha256 {hashlib.sha256(raw).hexdigest()}")


if __name__ == "__main__":
    main()

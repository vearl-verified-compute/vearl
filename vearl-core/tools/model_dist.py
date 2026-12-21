#!/usr/bin/env python3
"""Distribution of the verified-inference model files (`.vmodel`, docs/24) to the miners.

The files are 4-6 GB: they are cut in parts of at most 1.5 GiB (a GitHub release asset is limited to 2 GiB), each part has a SHA-256, and a
manifest lists the parts of every model. The download is NOT trusted: whatever the source, the node recomputes the model id from the file
(`vearl-infermodel info`, hash of the program and of the Merkle root of the weights) and only a model whose id is listed in the genesis
is ever served, so a swapped or corrupted file is useless, never dangerous.

    model_dist.py make OUT_DIR BASE_URL NAME=FILE.vmodel[,FINISH.bin] [...]       -> OUT_DIR/models-infer.json + parts + SHA256SUMS
                                                                                    (FINISH.bin: the client's float tail of an embedding model, shipped next to the weights)
    model_dist.py fetch MANIFEST_URL_OR_FILE DEST_DIR [NAME ...]                  -> DEST_DIR/NAME.vmodel (resumable, skips what is there)
    model_dist.py verify MANIFEST DEST_DIR                                        -> checks the SHA-256 of the joined files

`fetch` uses `curl -C -` (resume) so that a cut connection continues where it stopped.
"""
import hashlib, json, os, shutil, subprocess, sys, urllib.request

PART = 3 << 29  # 1.5 GiB


def sha256_file(path, block=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(block)
            if not b:
                return h.hexdigest()
            h.update(b)


def make(out, base, specs):
    os.makedirs(out, exist_ok=True)
    manifest = {"version": 1, "models": {}}
    sums = []
    for spec in specs:
        name, path = spec.split("=", 1)
        path, _, finish = path.partition(",")
        size, whole = os.path.getsize(path), hashlib.sha256()
        parts = []
        with open(path, "rb") as f:
            for i in range((size + PART - 1) // PART):
                fn = f"{name}.vmodel.part{i:02d}"
                h, left = hashlib.sha256(), min(PART, size - i * PART)
                with open(os.path.join(out, fn), "wb") as g:
                    while left:
                        b = f.read(min(left, 1 << 24))
                        g.write(b)
                        h.update(b)
                        whole.update(b)
                        left -= len(b)
                parts.append({"file": fn, "bytes": os.path.getsize(os.path.join(out, fn)), "sha256": h.hexdigest()})
                sums.append(f"{h.hexdigest()}  {fn}")
        manifest["models"][name] = {"bytes": size, "sha256": whole.hexdigest(), "parts": parts, "base": base.rstrip("/")}
        if finish:
            fn = f"{name}.finish.bin"
            shutil.copyfile(finish, os.path.join(out, fn))
            fh = sha256_file(os.path.join(out, fn))
            manifest["models"][name]["finish"] = {"file": fn, "bytes": os.path.getsize(finish), "sha256": fh}
            sums.append(f"{fh}  {fn}")
        print(f"{name}: {size} bytes in {len(parts)} parts")
    json.dump(manifest, open(os.path.join(out, "models-infer.json"), "w"), indent=1)
    open(os.path.join(out, "SHA256SUMS"), "w").write("\n".join(sums) + "\n")


def load_manifest(src):
    if src.startswith("http"):
        return json.load(urllib.request.urlopen(src, timeout=60))
    return json.load(open(src))


def fetch(src, dest, names):
    man = load_manifest(src)
    os.makedirs(dest, exist_ok=True)
    for name, m in man["models"].items():
        if names and name not in names:
            continue
        final = os.path.join(dest, name + ".vmodel")
        fin = m.get("finish")
        if fin:
            fpath = os.path.join(dest, fin["file"])
            if not (os.path.exists(fpath) and os.path.getsize(fpath) == fin["bytes"] and sha256_file(fpath) == fin["sha256"]):
                url = m["base"] + "/" + fin["file"] if m["base"].startswith("http") else "file://" + os.path.abspath(os.path.join(m["base"], fin["file"]))
                r = subprocess.run(["curl", "-L", "--fail", "-C", "-", "-o", fpath, url])
                if r.returncode != 0 or sha256_file(fpath) != fin["sha256"]:
                    sys.exit(f"{fin['file']}: download failed or hash mismatch (delete it and retry)")
                print(f"{name}: finish file ready")
        if os.path.exists(final) and os.path.getsize(final) == m["bytes"]:
            print(f"{name}: already there")
            continue
        for p in m["parts"]:
            part = os.path.join(dest, p["file"])
            if os.path.exists(part) and os.path.getsize(part) == p["bytes"] and sha256_file(part) == p["sha256"]:
                continue
            url = m["base"] + "/" + p["file"] if m["base"].startswith("http") else "file://" + os.path.abspath(os.path.join(m["base"], p["file"]))
            print(f"{name}: downloading {p['file']} ({p['bytes'] >> 20} MiB)", flush=True)
            r = subprocess.run(["curl", "-L", "--fail", "-C", "-", "-o", part, url])
            if r.returncode != 0 or sha256_file(part) != p["sha256"]:
                sys.exit(f"{p['file']}: download failed or hash mismatch (delete it and retry)")
        whole = hashlib.sha256()
        with open(final + ".tmp", "wb") as g:
            for p in m["parts"]:
                with open(os.path.join(dest, p["file"]), "rb") as f:
                    while True:
                        b = f.read(1 << 24)
                        if not b:
                            break
                        g.write(b)
                        whole.update(b)
        if whole.hexdigest() != m["sha256"]:
            os.remove(final + ".tmp")
            sys.exit(f"{name}: the joined file does not match the manifest")
        os.replace(final + ".tmp", final)
        for p in m["parts"]:
            os.remove(os.path.join(dest, p["file"]))
        print(f"{name}: ready ({m['bytes'] >> 20} MiB); the node checks the model id when it loads it")


def verify(src, dest):
    man, ok = load_manifest(src), True
    for name, m in man["models"].items():
        f = os.path.join(dest, name + ".vmodel")
        good = os.path.exists(f) and os.path.getsize(f) == m["bytes"] and sha256_file(f) == m["sha256"]
        print(f"{name}: {'OK' if good else 'MISSING or WRONG'}")
        ok &= good
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) >= 4 and a[0] == "make":
        make(a[1], a[2], a[3:])
    elif len(a) >= 3 and a[0] == "fetch":
        fetch(a[1], a[2], a[3:])
    elif len(a) == 3 and a[0] == "verify":
        verify(a[1], a[2])
    else:
        sys.exit(__doc__)

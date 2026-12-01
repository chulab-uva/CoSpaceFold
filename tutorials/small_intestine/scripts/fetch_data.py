"""Download, verify and unpack the data of the small-intestine tutorial (Python standard library only; no GitHub account needed).

    python tutorials/small_intestine/scripts/fetch_data.py                      # download the release asset, check its sha256, unpack, check the files
    python tutorials/small_intestine/scripts/fetch_data.py --archive <file>     # use an archive you downloaded yourself
    python tutorials/small_intestine/scripts/fetch_data.py --check              # only check an unpacked copy

The asset (name, URL, sha256) is described in tutorials/small_intestine/DATA_ASSET.json. The archive unpacks into tutorials/small_intestine/ as inputs/, runs/,
results/, source_data/ and official_spacefold/, plus DATA_NOTICE.md (already in git; skipped if identical). Nothing is overwritten: if one of these folders already
exists, the script stops. An archive whose sha256 differs from DATA_ASSET.json, or whose members would land outside these folders, is refused.
Works on Linux and macOS (and Windows under WSL); needs only the Python standard library. After unpacking, the input files are checked against the sha256 values
recorded in inputs/INPUT_LOCK.json. The saved fit, the SpaceFold figures and the zone reference are checked again by the notebook when it loads them."""
import argparse, hashlib, json, os, sys, tarfile, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]          # tutorials/small_intestine
ASSET = json.loads((HERE / "DATA_ASSET.json").read_text(encoding="utf-8"))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""): h.update(block)
    return h.hexdigest()


def download(url, dest):
    """Download to <dest>.part, then rename; prints progress."""
    part = Path(str(dest) + ".part")
    with urllib.request.urlopen(url) as r, open(part, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0); done = 0
        for block in iter(lambda: r.read(1 << 20), b""):
            f.write(block); done += len(block)
            if total: print(f"\r  {done / 1e6:.0f} / {total / 1e6:.0f} MB", end="", flush=True)
    print(); os.replace(part, dest)


def safe_members(tar):
    """Members to unpack. Refused unless every member is a regular file or folder inside one of the expected top-level folders, or one of the
    expected top-level files (e.g. DATA_NOTICE.md). A top-level file that already exists (the copy kept in git) is skipped when it is identical
    and refused when it differs, so nothing is overwritten."""
    tops = set(ASSET["top_level_folders"]); files = set(ASSET.get("top_level_files", [])); out = []
    for m in tar.getmembers():
        p = Path(m.name)
        if p.is_absolute() or ".." in p.parts: raise ValueError(f"unsafe path in the archive: {m.name}")
        if not (m.isfile() or m.isdir()): raise ValueError(f"the archive holds a link or special file: {m.name}")
        if len(p.parts) == 1 and m.isfile():
            if m.name not in files: raise ValueError(f"unexpected top-level file in the archive: {m.name}")
            if (HERE / m.name).exists():
                if (HERE / m.name).read_bytes() != tar.extractfile(m).read(): raise ValueError(f"{m.name} in the archive differs from {HERE / m.name}; refusing to overwrite it")
                continue
        elif p.parts[0] not in tops: raise ValueError(f"unexpected top-level entry in the archive: {m.name}")
        out.append(m)
    return out


def check(root):
    """Required files present; input files equal to the sha256 recorded in inputs/INPUT_LOCK.json. Returns the number of files checked."""
    missing = [f for f in ASSET["required_files"] if not (root / f).is_file()]
    if missing: raise FileNotFoundError(f"{len(missing)} required file(s) missing under {root}, e.g. {missing[:3]}")
    lock = json.loads((root / "inputs" / "INPUT_LOCK.json").read_text())["outputs"]
    bad = [f for f, h in lock.items() if sha256(root / "inputs" / f) != h]
    if bad: raise ValueError(f"input files differ from inputs/INPUT_LOCK.json: {bad}")
    return len(lock)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--archive", type=Path, help="an already downloaded copy of the asset")
    ap.add_argument("--check", action="store_true", help="only check an unpacked copy")
    a = ap.parse_args()
    if not a.check:
        if not ASSET.get("sha256"): sys.exit("DATA_ASSET.json has no sha256 for this asset yet; refusing to unpack an unverified archive")
        present = [d for d in ASSET["top_level_folders"] if (HERE / d).exists()]
        if present: sys.exit(f"{present} already exist in {HERE}; move them aside first (nothing is overwritten), or run with --check")
        archive = a.archive or HERE / ASSET["asset"]
        if not archive.exists():
            print("downloading", ASSET["url"]); download(ASSET["url"], archive)
        got = sha256(archive)
        if got != ASSET["sha256"]: sys.exit(f"{archive}: sha256 {got} differs from {ASSET['sha256']} in DATA_ASSET.json; the file is incomplete or not this asset")
        print("sha256 OK; unpacking into", HERE)
        with tarfile.open(archive, "r:gz") as tar:
            members = safe_members(tar)
            if hasattr(tarfile, "data_filter"): tar.extractall(HERE, members=members, filter="data")
            else: tar.extractall(HERE, members=members)
    n = check(HERE)
    print(f"OK: {len(ASSET['required_files'])} required files present; {n} input files match inputs/INPUT_LOCK.json")


if __name__ == "__main__": main()

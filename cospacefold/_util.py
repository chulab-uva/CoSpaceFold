"""Shared helpers of cospacefold: hashing, atomic JSON, timestamps, library versions, the rank map, structure names, process identity.
Definitions follow the benchmark scripts (benchmark_10000_exclude_b134_20261005/scripts/bx_common.py) so that hashes recorded by the package are comparable with the benchmark records."""
import os, re, json, hashlib, datetime
import numpy as np

PACKAGE_VERSION = "0.2.3"          # 0.2.3: usability (spatial map, explicit figure axis, Z barcode fix, short tutorial); 0.2.2: tutorial / docs; 0.2.1: optional output orientation; training procedure unchanged since 0.2.0, hence the same ALGORITHM_VERSION
# the procedure this package implements: 10000-update rough axes (seeds 0-2), MI 150 / 0.10 / 0.95, the exact reference-free spectral alignment (no iteration, no reference
# cell type, loading-sign convention), 3000 warm-up + 6000 joint updates, 30 seeds, final axis oriented to the run's own anchor. A new identifier isolates every cache and fit
# record from those of 0.1 ("cospacefold-S1-2026-10-05": ALS 400 iterations + reference-cell-type orientation).
ALGORITHM_VERSION = "cospacefold-S1-reference-free-2026-10-17"
LEGACY_ALGORITHM_VERSIONS = ("cospacefold-S1-2026-10-05",)


class CoSpaceFoldError(Exception):
    """Base class of the package's own errors."""


class LegacyOrientationWarning(UserWarning):
    """A file or a result written by cospacefold 0.1 carries reference-cell-type orientation metadata (ref_celltype / ref_high / orient_ref). Version 0.2 keeps it as
    provenance only and never uses it to orient, align or select anything; results of 0.1 are read as stored."""


class AlignmentWarning(UserWarning):
    """A diagnostic of the reference-free alignment: a near-repeated leading singular value (the shared axis is weakly identified) or a unit that is (nearly) flat on it."""


class OrientationWarning(UserWarning):
    """run.orient_output could not determine a direction (a constant reference, a constant axis, or a zero / undefined correlation); the output is returned unreversed and flagged."""


class CacheMismatchError(CoSpaceFoldError):
    """The work directory holds results of other inputs, another unit order or another configuration; they are never overwritten."""


class FitError(CoSpaceFoldError):
    """A fit process failed, exited with an unknown status or left a record that does not verify; the record is kept for inspection."""


def now_utc(): return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
def now_local(): return datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


def _hash_file(p, h):
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""): h.update(ch)
    return h.hexdigest()


def sha256_file(p): return _hash_file(p, hashlib.sha256())
def md5_file(p): return _hash_file(p, hashlib.md5())
def md5_bytes(b): return hashlib.md5(b).hexdigest()


def _hashable(a):
    a = np.asarray(a); return np.ascontiguousarray(a.astype(str) if a.dtype == object else a)


def md5_array(a):
    """md5 of the raw bytes of an array (object arrays are hashed as strings); the definition of the benchmark records."""
    return hashlib.md5(_hashable(a).tobytes()).hexdigest()


def md5_state(sd):
    """md5 of a torch state dict: parameter names and raw tensor bytes in state-dict order."""
    return md5_bytes(b"".join(k.encode() + v.detach().cpu().contiguous().numpy().tobytes() for k, v in sd.items()))


def _jd(o):
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.bool_): return bool(o)
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, (set, tuple)): return list(o)
    return str(o)


def jload(p):
    with open(p, encoding="utf-8") as f: return json.load(f)


def jdump(o, p):
    """Atomic JSON write (temporary file + rename)."""
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True); t = p + ".tmp"
    with open(t, "w", encoding="utf-8") as f: json.dump(o, f, indent=1, ensure_ascii=False, default=_jd)
    os.replace(t, p)


def canon(o): return json.dumps(o, sort_keys=True, default=_jd)
def fingerprint(o): return hashlib.md5(canon(o).encode()).hexdigest()


def versions():
    import platform, numpy, scipy, sklearn, pandas, torch
    return dict(python=platform.python_version(), numpy=numpy.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__, pandas=pandas.__version__, torch=torch.__version__, cuda=torch.version.cuda,
                cospacefold=PACKAGE_VERSION, algorithm=ALGORITHM_VERSION)


def uni(v):
    """Average-rank map to [0, 1]: (rank - 1) / (N - 1) with scipy's average ranks (ties get equal values). The input dtype is kept (skindepth.select._uni): a float32 rough axis
    gives float32 ranks, which the MI selection then sees exactly as the benchmark did; a float64 input gives float64 ranks."""
    from scipy.stats import rankdata
    v = np.asarray(v); return (rankdata(v) - 1) / (len(v) - 1)


def zc(x):
    x = np.asarray(x, float); return (x - x.mean(0)) / (x.std(0) + 1e-8)


def natural_key(s): return [(0, int(t)) if t.isdigit() else (1, t) for t in re.split(r"(\d+)", str(s))]
def natural_sorted(labels): return sorted(set(str(x) for x in labels), key=natural_key)
def as_str(a): return np.asarray([str(x) for x in np.asarray(a).ravel()])
def sname(h): return "lin" if len(h) == 0 else "-".join(str(int(x)) for x in h)
def sparse(s): return [] if s == "lin" else [int(x) for x in s.split("-")]


def proc_identity(pid=None):
    """pid + the process start time (clock ticks since boot, from /proc) + the boot id. Fields the OS does not provide are None (reported as a degraded comparison, never invented)."""
    pid = os.getpid() if pid is None else int(pid)
    try:
        with open(f"/proc/{pid}/stat") as f: start = int(f.read().rsplit(")", 1)[1].split()[19])
    except Exception: start = None
    try: boot = open("/proc/sys/kernel/random/boot_id").read().strip()
    except Exception: boot = None
    return dict(pid=pid, starttime=start, boot_id=boot, source=("/proc" if start is not None else "pid only (no /proc on this OS)"))


def pid_alive(pid):
    try: os.kill(int(pid), 0); return True
    except Exception: return False

"""Stage 2 - per-unit rough axis -> lateral coordinate -> symmetric permutation-MI feature selection (adapted from skindepth/select.py and the benchmark's upstream_lib.py; algorithm unchanged).

Per unit, a GASTON-style network maps (x, y) -> a rough 1-D axis z on the reduced shared-basis input (first n gene PCs + first n cell-type PCs; see rough.py).
The lateral coordinate w is perpendicular to grad z (the exact gradient of the network output, integrated over the kNN graph), so w varies ALONG the contours of z.
Then, symmetrically over ALL K gene PCs and K cell-type fractions, a feature is kept iff MI(feature, z) exceeds MI(feature, w) beyond a permutation null on
>= floor(vote_frac * n_units) units and its median advantage over the units is >= dfloor. MI (not correlation) because layers can be non-monotone along depth.

cospacefold 0.2: z enters the MI test as the plain rank of the raw rough axis, uni(z_raw), with NO per-unit flip by a reference cell type (0.1 used 1 - uni(z_raw) where the
reference fraction correlated the wrong way). Mathematical MI is invariant to the reversal, but the estimator (mutual_info_regression adds tiny random noise and breaks distance
ties) is not exactly, so the numerical selection may differ from 0.1 in rare cases; the thresholds are unchanged."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr
from sklearn.feature_selection import mutual_info_regression
from ._util import uni


def _mi(c, f): return mutual_info_regression(c.reshape(-1, 1), f, random_state=0)[0]


def lateral_w(xy_u, grad, k=6):
    """Integrate the field perpendicular to grad z over the kNN graph -> global lateral coordinate w (rank-uniform)."""
    g = grad / (np.linalg.norm(grad, axis=1, keepdims=True) + 1e-9)
    t = np.column_stack([-g[:, 1], g[:, 0]])
    tree = cKDTree(xy_u); r = []; c = []; v = []; rhs = []; e = 0
    for i in range(len(xy_u)):
        for j in tree.query(xy_u[i], k + 1)[1][1:]:
            if j <= i: continue
            r += [e, e]; c += [i, j]; v += [-1.0, 1.0]
            rhs.append(0.5 * ((t[i] + t[j]) * (xy_u[j] - xy_u[i])).sum()); e += 1
    A = coo_matrix((v, (r, c)), shape=(e, len(xy_u)))
    return uni(lsqr(A, np.array(rhs))[0])


def rank_axis(z_raw):
    """The rank of a raw rough axis in [0, 1] (no orientation: cospacefold 0.2 removed the per-unit reference-cell-type flip). z_raw keeps its dtype (float32 from the rough
    fit), so the ranks are float32 exactly as the MI selection of 0.1 saw them for units that were not flipped."""
    return uni(np.asarray(z_raw))


def best_seed(rows, seeds):
    """Minimum final-weight criterion over the eligible seeds of a pool; exact ties -> lowest seed. rows: dicts with seed, criterion, eligible. Returns (seed, criterion, n_tied)."""
    c = [r for r in rows if r["seed"] in seeds and r["eligible"]]
    if not c: raise ValueError("no eligible rough-axis candidate (all seeds non-finite or constant)")
    mn = min(r["criterion"] for r in c); return min(r["seed"] for r in c if r["criterion"] == mn), mn, sum(1 for r in c if r["criterion"] == mn)


def mi_unit(args):
    """MI tables of one unit (independent and deterministic: RandomState(1000 + feature index), mutual_info_regression(random_state=0))."""
    z, w, fv, perm = args; nf = fv.shape[1]; MIz = np.zeros(nf); MIl = np.zeros(nf); VALID = np.zeros(nf, bool)
    for fi in range(nf):
        f = fv[:, fi].astype(float); mz = _mi(z, f); ml = _mi(w, f); MIz[fi] = mz; MIl[fi] = ml
        if mz - ml <= 0: continue
        rs = np.random.RandomState(1000 + fi)
        dn = np.array([_mi(z, f[rs.permutation(len(f))]) - _mi(w, f[rs.permutation(len(f))]) for _ in range(perm)])
        if mz - ml > np.percentile(dn, 95): VALID[fi] = True
    return MIz, MIl, VALID


def mi_select(featvals, fnames, unit, units, Z, W, perm=150, dfloor=0.10, vote_frac=0.95, procs=6):
    """Z / W: {unit: rank z, lateral w} on the unit's rows of featvals. Returns the MI tables and the selected feature names (selPC / selCT)."""
    jobs = [(Z[u], W[u], featvals[unit == u], int(perm)) for u in units]
    if procs > 1 and len(units) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(int(procs), len(units))) as ex: res = list(ex.map(mi_unit, jobs))
    else: res = [mi_unit(j) for j in jobs]
    MIz = np.vstack([r[0] for r in res]); MIl = np.vstack([r[1] for r in res]); VALID = np.vstack([r[2] for r in res]); thr = int(np.floor(vote_frac * len(units))); nvalid = VALID.sum(0); med = np.median(MIz - MIl, 0)
    sel = [i for i in range(len(fnames)) if nvalid[i] >= thr and med[i] >= dfloor]; selPC = [fnames[i] for i in sel if fnames[i].startswith("PC")]; selCT = [fnames[i] for i in sel if not fnames[i].startswith("PC")]
    return dict(fnames=np.array(fnames), MIz=MIz, MIl=MIl, VALID=VALID, nvalid=nvalid, med=med, selPC=np.array(selPC), selCT=np.array(selCT), units=np.array(units), thr=np.int64(thr), perm=np.int64(perm), dfloor=np.float64(dfloor), vote_frac=np.float64(vote_frac))


def universe(genePC, ctfrac, ctn):
    """The selection universe: all K gene PCs + all K standardised cell-type fractions (standardised over all rows). Feature names PC0.. and the cell-type names."""
    K = ctfrac.shape[1]
    if genePC.shape[1] != K or len(ctn) != K: raise ValueError(f"universe: the selection universe is symmetric - genePC must have K = {K} columns (number of cell types); got {genePC.shape[1]} gene PCs and {len(ctn)} cell-type names")
    return np.column_stack([genePC, (ctfrac - ctfrac.mean(0)) / (ctfrac.std(0) + 1e-8)]), [f"PC{i}" for i in range(K)] + list(ctn)


def zc(x): return (x - x.mean(0)) / (x.std(0) + 1e-8)


def build_targets(genePC, ctfrac, ctn, selPC, selCT):
    """Model target A (float32: selected gene PCs + standardised selected fractions) and the standardised float64 matrix F for the alignment; feature names."""
    pc = [int(str(p)[2:]) for p in selPC]; ct = [str(c) for c in selCT]; ci = [list(ctn).index(c) for c in ct]
    target = np.column_stack([genePC[:, pc], zc(ctfrac[:, ci])]).astype(np.float32); Fm = np.column_stack([genePC[:, pc], ctfrac[:, ci]]).astype(float); Fm = (Fm - Fm.mean(0)) / (Fm.std(0) + 1e-8)
    return target, Fm, [f"genePC{p}" for p in pc] + [f"ctfrac::{c}" for c in ct]


def unit_standardise(Z, unit, units):
    """Per-unit standardisation of the rank axes into one N-vector (the alignment input)."""
    z = np.zeros(len(unit))
    for u in units:
        m = unit == u; zu = np.asarray(Z[u]).astype(float)
        if len(zu) != int(m.sum()): raise ValueError(f"unit_standardise: {u}: {len(zu)} values for {int(m.sum())} spots")
        z[m] = (zu - zu.mean()) / (zu.std() + 1e-8)
    return z

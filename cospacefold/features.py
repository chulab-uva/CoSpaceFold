"""Stage 1 - features (adapted from skindepth/features.py; the algorithm is unchanged, the result is returned as a PreparedFeatures).

  per-unit rigid-invariant spatial gene test (SPARK-X style)  ->  UNION of the spatially variable genes across units  ->
  pooled analytic Pearson residuals of the RAW counts on the union genes  ->  PCA(K) gene PCs,
  and PCA(K) of the K standardised cell-type fractions  ->  cell-type PCs   (K = number of cell types).

The spatial test is rigid-invariant by construction: the coordinate representation is built only from rigid-invariant quantities (isotropic-scaled centred coordinates,
low-degree polynomials, Gaussian RBF to farthest-point landmarks). Each unit is its own spatial domain, so the test is per unit and the gene sets are unioned.
Ranking uses a projection F-test / R^2 proxy combined across kernels by ACAT, then BH-FDR (q < 0.05). ONE shared basis over all units of the data: when the modelled
unit set changes, the features must be recomputed (never reuse a basis from another unit set)."""
import numpy as np, pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from .inputs import PreparedFeatures


def _zc(x): return (x - x.mean(0)) / (x.std(0) + 1e-8)


def build_kernels_inv(xy, n_land=12, poly_deg=3):
    c = xy - xy.mean(0); rms = np.sqrt((c ** 2).sum(1).mean()) + 1e-9; cs = c / rms
    K = {"linear": cs}
    K["poly"] = np.column_stack([(cs[:, 0] ** i) * (cs[:, 1] ** (t - i)) for t in range(2, poly_deg + 1) for i in range(t + 1)])
    D = cdist(c, c); idx = [int(np.argmax((c ** 2).sum(1)))]
    for _ in range(n_land - 1): idx.append(int(np.argmax(D[:, idx].min(1))))   # farthest-point sampling (invariant)
    K["rbf"] = np.column_stack([np.exp(-(D[:, idx] ** 2) / (2 * (h * rms) ** 2)) for h in [0.5, 1.0]])
    return K


def kernel_pvals(Y, S):
    """Per-gene projection F-test p-value: R^2 of centred expression Y (n x G) on the centred kernel basis S."""
    n, m = S.shape
    PY = S @ (np.linalg.pinv(S.T @ S) @ (S.T @ Y))
    num = np.einsum("ij,ij->j", PY, Y); den = np.einsum("ij,ij->j", Y, Y) + 1e-12
    R2 = np.clip(num / den, 0, 1 - 1e-9); df2 = n - m - 1
    F = (R2 / m) / ((1 - R2) / df2)
    return stats.f.sf(F, m, df2)


def acat(pmat):
    pmat = np.clip(pmat, 1e-15, 1 - 1e-15)
    return 0.5 - np.arctan(np.tan((0.5 - pmat) * np.pi).mean(1)) / np.pi


def bh(p):
    p = np.asarray(p); n = len(p); order = np.argsort(p)
    q = np.empty(n); ranked = p[order] * n / (np.arange(n) + 1)
    q[order] = np.clip(np.minimum.accumulate(ranked[::-1])[::-1], 0, 1); return q


def spark_unit(counts_u, xy_u, names, min_spots=10, q_thresh=0.05):
    """Rigid-invariant spatial gene test on ONE unit -> (set of spatially variable genes, n_tested, n_significant)."""
    lib = counts_u.sum(1, keepdims=True); lib[lib == 0] = 1; Y = np.log1p(counts_u / lib * 1e4)
    nz = (counts_u > 0).sum(0)
    keep = (nz >= min_spots) & ~pd.Series(names).str.match(r"^(mt-|Rpl|Rps|Mt-)", case=False).values
    gi = np.where(keep)[0]; Yc = Y[:, gi] - Y[:, gi].mean(0, keepdims=True)
    Kd = {k: v - v.mean(0, keepdims=True) for k, v in build_kernels_inv(xy_u).items()}
    pmat = np.column_stack([kernel_pvals(Yc, S) for S in Kd.values()])
    q = bh(acat(pmat))
    return set(names[gi][q < q_thresh]), len(gi), int((q < q_thresh).sum())


def spark_union(data, units=None, verbose=True, **kw):
    """Per-unit spatial gene test across all units -> sorted UNION gene list (units tested in `units` order; default natural order)."""
    union = set(); per_unit = {}
    for un in (units or data.units):
        m = data.unit == un
        sel, nt, ns = spark_unit(data.counts[m], data.xy[m], data.genes, **kw); union |= sel; per_unit[un] = dict(n_spots=int(m.sum()), n_tested=int(nt), n_svg=int(ns))
        if verbose: print(f"  spatial gene test {un}: {ns} SVG / {nt} tested (n={m.sum()})", flush=True)
    return sorted(union), per_unit


def pearson_residuals(counts_sub, theta_bg=100.0):
    """Analytic Pearson residuals of raw counts (mu = lib_i * gene_j / total handles the per-spot library); NB overdispersion theta_bg; clipped at +-sqrt(N); no log1p."""
    X = counts_sub.astype(float); N = X.shape[0]
    mu = X.sum(1, keepdims=True) @ X.sum(0, keepdims=True) / X.sum()
    return np.clip((X - mu) / np.sqrt(mu + mu ** 2 / theta_bg), -np.sqrt(N), np.sqrt(N))


def compute_features(data, union=None, n_pc=None, units=None, verbose=True, **spark_kw):
    """Full stage 1 on a SpatialData -> PreparedFeatures (genePC N x K, cellPC N x K, ctfrac N x K). ONE shared basis over all units of `data`."""
    per_unit = None
    if union is None:
        if verbose: print("per-unit rigid-invariant spatial gene test -> union:", flush=True)
        union, per_unit = spark_union(data, units=units, verbose=verbose, **spark_kw)
    union = [str(g) for g in union]; ctfrac = data.theta.values.astype(float); K = n_pc or ctfrac.shape[1]
    gpos = {g: i for i, g in enumerate(data.genes)}; miss = [g for g in union if g not in gpos]
    if miss: raise ValueError(f"compute_features: union genes not in the data: {miss[:5]}")
    uidx = [gpos[g] for g in union]
    resid = pearson_residuals(data.counts[:, uidx])
    pcaG = PCA(K, random_state=0); genePC = _zc(pcaG.fit_transform(resid))
    pcaC = PCA(K, random_state=0); cellPC = _zc(pcaC.fit_transform(_zc(ctfrac)))
    if verbose: print(f"UNION {len(union)} genes -> {K} gene PCs + {K} cell-type PCs", flush=True)
    return PreparedFeatures(genePC=genePC, cellPC=cellPC, ctfrac=ctfrac, ctnames=list(data.celltypes), xy=data.xy, unit=data.unit, bc=data.barcode, slide=data.slide, union=np.array(union),
                            varG=pcaG.explained_variance_ratio_, varC=pcaC.explained_variance_ratio_,
                            provenance=dict(kind="computed from raw counts by cospacefold.features.compute_features", n_union_genes=len(union), K=int(K), per_unit=per_unit, spark_kw=dict(spark_kw), data_md5=data.md5s()))

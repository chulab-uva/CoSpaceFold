"""Benchmark metrics of a small-intestine coordinate against the frozen zone reference (inputs/benchmark/reference.npz). numpy, scipy and pandas only.

    import si_benchmark
    res = si_benchmark.evaluate(out.to_frame(), "inputs/benchmark/reference.npz")    # out = run.orient_output(...)
    print(si_benchmark.report(res))
    roc = si_benchmark.adjacent_roc(out.to_frame(), "inputs/benchmark/reference.npz")    # the four adjacent-zone ROC curves
    fig = si_benchmark.plot_adjacent_roc(roc, res["metrics"], "si_adjacent_zone_roc")    # also writes .png, .pdf and .csv (curve points)

    python scripts/si_benchmark.py results/si_auto_isodepth_oriented.csv [--reference inputs/benchmark/reference.npz] [--json out.json] [--roc <output stem>]

The input needs the columns barcode, slide, unit and isodepth (the oriented whole-cohort rank in [0, 1]). It must hold exactly the reference's 4,269 spots,
each with the reference's slide and unit. The isodepth is used as given: it is never flipped or re-ranked. Metrics:
  - spearman_pooled     Spearman correlation of isodepth with the continuous zone zc over all spots;
  - spearman_unit_mean  mean of the signed within-unit Spearman correlations, each of the 12 units weighted equally; a unit counts only with >= 10 finite pairs
                        and both values non-constant;
  - AUC1v2 .. AUC4v5    directed AUROC between adjacent zone labels (higher zone = positive class; P(higher zone above) + 0.5 P(tie), average-rank
                        Mann-Whitney), only with >= 10 spots in each class;
  - mean4               mean of the four AUROCs, only if all four are defined;
  - w1_mean             mean of scipy.stats.wasserstein_distance between the isodepth distributions of the 66 unit pairs (no reference used; lower = units
                        spread more alike).
The correlation, AUROC and W1 kernels are those of the project's benchmark (eval_common.corr_pair / evaluate and common_si.auroc_mw / auroc_directed),
copied here; see inputs/benchmark/REFERENCE_PROVENANCE.json."""
import hashlib, itertools, json, os
import numpy as np, pandas as pd

REFERENCE_SHA256 = "6920bddcb77d287e6ab084aff46c7a670c29f57c93394c5110694f9d42c7c283"
UNITS = [f"C1_{i}" for i in range(1, 7)] + [f"D1_{i}" for i in range(1, 7)]
BOUNDARIES = [(1, 2), (2, 3), (3, 4), (4, 5)]
MIN_N = 10
METRICS = ["spearman_pooled", "spearman_unit_mean", "AUC1v2", "AUC2v3", "AUC3v4", "AUC4v5", "mean4", "w1_mean"]


def load_reference(path):
    """The frozen reference (sha256 checked): barcode, slide, unit, zc (continuous zone), zlab (zone label 1-5)."""
    with open(path, "rb") as f: sha = hashlib.sha256(f.read()).hexdigest()
    if sha != REFERENCE_SHA256: raise ValueError(f"{path}: sha256 {sha} is not the frozen reference {REFERENCE_SHA256}")
    r = np.load(path, allow_pickle=False)
    ref = pd.DataFrame(dict(barcode=r["bc"].astype(str), slide=r["slide"].astype(str), unit=r["unit"].astype(str), zc=np.asarray(r["zc"], float), zlab=np.asarray(r["zlab"], int)))
    if not (bool(r["valid"].all()) and ref.barcode.is_unique and sorted(ref.unit.unique()) == sorted(UNITS) and set(ref.zlab) == {1, 2, 3, 4, 5}): raise ValueError(f"{path}: unexpected reference content")
    return ref


# ---------------------------------------------------------------- kernels (as in the benchmark)
def corr_pair(x, y, min_n=MIN_N):
    """Spearman of x and y; NA with a reason (never 0) with < min_n finite pairs or a constant vector (eval_common.corr_pair)."""
    from scipy.stats import spearmanr
    x = np.asarray(x, float); y = np.asarray(y, float); fin = np.isfinite(x) & np.isfinite(y); x = x[fin]; y = y[fin]; n = int(len(x))
    if n < min_n: return dict(n=n, valid=False, spearman=np.nan, reason=f"only {n} finite spots (< {min_n})")
    if np.ptp(x) == 0: return dict(n=n, valid=False, spearman=np.nan, reason="the coordinate is constant")
    if np.ptp(y) == 0: return dict(n=n, valid=False, spearman=np.nan, reason="the reference is constant")
    return dict(n=n, valid=True, spearman=float(spearmanr(x, y).statistic), reason="")


def auroc_mw(s_low, s_high):
    """P(s_high > s_low) + 0.5 P(tie) as the Mann-Whitney U with average ranks (common_si.auroc_mw)."""
    from scipy.stats import rankdata
    s_low = np.asarray(s_low, float); s_high = np.asarray(s_high, float); n0, n1 = len(s_low), len(s_high)
    r = rankdata(np.r_[s_low, s_high]); return float((r[n0:].sum() - n1 * (n1 + 1) / 2.0) / (n0 * n1))


def auroc_directed(ax, zlab, lo, hi, min_n=MIN_N):
    """Directed AUROC of zone hi (positive) against zone lo; NA if a class has < min_n spots (common_si.auroc_directed, pooled slice)."""
    a = zlab == lo; b = zlab == hi; out = dict(auroc=np.nan, n_low=int(a.sum()), n_high=int(b.sum()), valid=bool(a.sum() >= min_n and b.sum() >= min_n))
    if out["valid"]: out["auroc"] = auroc_mw(ax[a], ax[b])
    return out


# ---------------------------------------------------------------- evaluation
def aligned(frame, reference="inputs/benchmark/reference.npz"):
    """The reference table and the isodepth in reference row order, after the spot checks (the same barcodes, no duplicates, the same slide and
    unit for every barcode, finite values in [0, 1]); the values are not changed."""
    ref = load_reference(reference) if isinstance(reference, (str, os.PathLike)) else reference
    need = {"barcode", "slide", "unit", "isodepth"}
    if not need <= set(frame.columns): raise ValueError(f"the table needs the columns {sorted(need)}; it has {list(frame.columns)}")
    d = frame[list(need)].copy(); d["barcode"] = d.barcode.astype(str)
    dup = d.barcode[d.barcode.duplicated()].unique()
    if len(dup): raise ValueError(f"{len(dup)} duplicated barcodes, e.g. {list(dup[:3])}")
    missing = sorted(set(ref.barcode) - set(d.barcode)); extra = sorted(set(d.barcode) - set(ref.barcode))
    if missing or extra: raise ValueError(f"spots differ from the reference: {len(missing)} missing (e.g. {missing[:3]}), {len(extra)} extra (e.g. {extra[:3]})")
    d = d.set_index("barcode").loc[ref.barcode]                              # reference row order; values unchanged
    for c in ("slide", "unit"):
        bad = int((d[c].astype(str).to_numpy() != ref[c].to_numpy()).sum())
        if bad: raise ValueError(f"{bad} spots have another {c} label than in the reference")
    x = d.isodepth.to_numpy(float)
    if not np.isfinite(x).all(): raise ValueError("isodepth has non-finite values")
    if x.min() < 0 or x.max() > 1: raise ValueError(f"isodepth must be the whole-cohort rank in [0, 1]; range is [{x.min()}, {x.max()}]")
    return ref, x


def evaluate(frame, reference="inputs/benchmark/reference.npz"):
    """The eight metrics and their coverage for one coordinate table (see the module docstring). Raises on any spot mismatch."""
    from scipy.stats import wasserstein_distance
    ref, x = aligned(frame, reference)
    zc = ref.zc.to_numpy(); zlab = ref.zlab.to_numpy(); unit = ref.unit.to_numpy()
    pooled = corr_pair(x, zc); per = {u: corr_pair(x[unit == u], zc[unit == u]) for u in UNITS}; ok = [u for u in UNITS if per[u]["valid"]]
    auc = {f"{lo}v{hi}": auroc_directed(x, zlab, lo, hi) for lo, hi in BOUNDARIES}
    w1 = [float(wasserstein_distance(x[unit == a], x[unit == b])) for a, b in itertools.combinations(UNITS, 2)] if np.ptp(x) > 0 else []
    m = dict(spearman_pooled=pooled["spearman"], spearman_unit_mean=(float(np.mean([per[u]["spearman"] for u in ok])) if ok else np.nan),
             **{f"AUC{k}": v["auroc"] for k, v in auc.items()}, mean4=(float(np.mean([v["auroc"] for v in auc.values()])) if all(v["valid"] for v in auc.values()) else np.nan),
             w1_mean=(float(np.mean(w1)) if len(w1) == 66 else np.nan))
    cov = dict(n_spots=len(x), n_units=len(UNITS), units_valid_spearman=len(ok), invalid_units={u: per[u]["reason"] for u in UNITS if u not in ok},
               auroc_class_sizes={k: [v["n_low"], v["n_high"]] for k, v in auc.items()}, auroc_boundaries_valid=sum(v["valid"] for v in auc.values()), w1_pairs=len(w1))
    return dict(metrics=m, coverage=cov, unit_spearman={u: per[u]["spearman"] for u in UNITS})


def adjacent_roc(frame, reference="inputs/benchmark/reference.npz"):
    """Empirical ROC curves of the four adjacent zone pairs (1v2 .. 4v5; higher zone = positive class; score = isodepth as given). Spots with tied
    scores enter together, so a tie group is one straight segment; the curve runs from (0, 0) to (1, 1) and its trapezoid area equals the AUROC of
    auroc_directed. A pair with < 10 spots in a class is returned with valid=False and no curve."""
    ref, x = aligned(frame, reference); zlab = ref.zlab.to_numpy(); out = {}
    for lo, hi in BOUNDARIES:
        a = zlab == lo; b = zlab == hi; e = dict(n_low=int(a.sum()), n_high=int(b.sum()), valid=bool(a.sum() >= MIN_N and b.sum() >= MIN_N), fpr=None, tpr=None, threshold=None, area=np.nan)
        if e["valid"]:
            s = np.r_[x[a], x[b]]; pos = np.r_[np.zeros(a.sum()), np.ones(b.sum())]
            thr, inv = np.unique(s, return_inverse=True); thr = thr[::-1]; inv = len(thr) - 1 - inv          # distinct scores, high to low
            tp = np.bincount(inv, weights=pos, minlength=len(thr)); fp = np.bincount(inv, weights=1 - pos, minlength=len(thr))
            e.update(fpr=np.r_[0.0, np.cumsum(fp) / e["n_low"]], tpr=np.r_[0.0, np.cumsum(tp) / e["n_high"]], threshold=np.r_[np.inf, thr])
            e["area"] = float(np.sum(np.diff(e["fpr"]) * (e["tpr"][1:] + e["tpr"][:-1]) / 2))
        out[f"{lo}v{hi}"] = e
    return out


def plot_adjacent_roc(roc, metrics, path_stem=None):
    """One square panel with the four adjacent-zone ROC curves and the chance diagonal; legend AUROCs from `metrics` (evaluate(...)["metrics"]).
    With path_stem, writes <path_stem>.png, .pdf and .csv (pair, valid, n_low, n_high, threshold, fpr, tpr). Returns the figure."""
    import matplotlib.pyplot as plt
    colors = {"1v2": "#0072B2", "2v3": "#E69F00", "3v4": "#009E73", "4v5": "#CC79A7"}
    fig, ax = plt.subplots(figsize=(4.6, 4.6)); rows = []
    ax.plot([0, 1], [0, 1], color="0.6", lw=0.8, ls="--", label="chance")
    for k, e in roc.items():
        lo, hi = k.split("v")
        if e["valid"]:
            ax.plot(e["fpr"], e["tpr"], color=colors[k], lw=1.6, label=f"zone {hi} vs {lo}: AUROC {metrics['AUC' + k]:.3f}")
            rows += [dict(pair=k, valid=True, n_low=e["n_low"], n_high=e["n_high"], threshold=t, fpr=f, tpr=p) for t, f, p in zip(e["threshold"], e["fpr"], e["tpr"])]
        else:
            ax.plot([], [], color=colors[k], lw=1.6, label=f"zone {hi} vs {lo}: undefined (n = {e['n_high']} / {e['n_low']}, < {MIN_N})")
            rows.append(dict(pair=k, valid=False, n_low=e["n_low"], n_high=e["n_high"], threshold=np.nan, fpr=np.nan, tpr=np.nan))
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="false positive rate (lower zone)", ylabel="true positive rate (higher zone)", title="Adjacent-zone ROC curves")
    ax.set_aspect("equal"); ax.legend(loc="lower right", fontsize=7.5, frameon=False); fig.tight_layout()
    if path_stem is not None:
        stem = os.fspath(path_stem)
        fig.savefig(stem + ".png", dpi=200); fig.savefig(stem + ".pdf"); pd.DataFrame(rows).to_csv(stem + ".csv", index=False, float_format="%.17g")
    return fig


def report(res):
    """Short text: the eight metrics and their coverage."""
    m, c = res["metrics"], res["coverage"]
    lines = [f"{k:<20}{m[k]:.4f}" for k in METRICS]
    lines += ["", f"spots {c['n_spots']}; units with a valid Spearman {c['units_valid_spearman']} / {c['n_units']}; AUROC boundaries defined {c['auroc_boundaries_valid']} / 4; W1 unit pairs {c['w1_pairs']} / 66"]
    if c["invalid_units"]: lines.append("units without a Spearman value: " + "; ".join(f"{u} ({r})" for u, r in c["invalid_units"].items()))
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description="benchmark metrics of an oriented coordinate table (barcode, slide, unit, isodepth)")
    ap.add_argument("table"); ap.add_argument("--reference", default=os.path.join(here, "inputs", "benchmark", "reference.npz")); ap.add_argument("--json", default=None); ap.add_argument("--roc", default=None, metavar="STEM")
    a = ap.parse_args()
    table = pd.read_csv(a.table, dtype={"barcode": str, "slide": str, "unit": str}, float_precision="round_trip")
    res = evaluate(table, a.reference)
    print(report(res))
    if a.roc:
        import matplotlib; matplotlib.use("Agg")
        roc = adjacent_roc(table, a.reference); plot_adjacent_roc(roc, res["metrics"], a.roc)
        print("ROC trapezoid areas: " + ", ".join(f"{k} {e['area']:.12f}" for k, e in roc.items()))
    if a.json:
        if os.path.exists(a.json): raise FileExistsError(a.json)
        nan_none = lambda o: {k: nan_none(v) for k, v in o.items()} if isinstance(o, dict) else ([nan_none(v) for v in o] if isinstance(o, list) else (None if isinstance(o, float) and not np.isfinite(o) else o))
        with open(a.json, "w") as f: json.dump(nan_none(dict(table=os.path.abspath(a.table), reference=os.path.abspath(a.reference), **res)), f, indent=1, allow_nan=False)

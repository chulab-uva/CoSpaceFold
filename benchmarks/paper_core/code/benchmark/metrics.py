"""Benchmark statistics of the paper bundle, written to mirror the original implementations (orientation and rank once over the whole cohort, masks applied afterwards, average ranks for ties).
Used only by recompute_benchmarks.py (explicit --verify); the figures never call these functions."""
import itertools
import numpy as np
from scipy.stats import rankdata, spearmanr, wasserstein_distance
MIN_SIDE = 10          # formal AUROC needs at least this many labelled spots on BOTH sides (frozen rule of the skin and small-intestine evaluations)
MIN_CORR_N = 10        # a correlation needs at least this many finite pairs (frozen rule); never 0 when undefined
def global_rank(v):
    """Whole-cohort global rank (average rank - 1) / (N - 1): one transform over ALL spots of the cohort (never within a unit or a metric mask)."""
    v = np.asarray(v, float); assert np.isfinite(v).all(); return (rankdata(v) - 1.0) / (len(v) - 1.0)
def linear_minmax(v):
    """Cohort-wide linear map (v - min) / (max - min) of the oriented prediction over ALL spots (the no-rank scale of Figure 1 C/D); not a native output."""
    v = np.asarray(v, float); return (v - v.min()) / (v.max() - v.min())
def pooled_spearman(x, y, mask):
    """Pooled Spearman correlation between the prediction x and the reference y over the spots of the mask (all units pooled; one coefficient; sign kept)."""
    x = np.asarray(x, float)[mask]; y = np.asarray(y, float)[mask]; fin = np.isfinite(x) & np.isfinite(y); x, y = x[fin], y[fin]
    if len(x) < MIN_CORR_N or np.ptp(x) == 0 or np.ptp(y) == 0: return np.nan
    return float(spearmanr(x, y).statistic)
def mean_pairwise_w1(x, unit, mask, units):
    """Equal-weight mean over all unit pairs of the 1-D Wasserstein-1 distance between the two units' empirical distributions of x (spots of the mask only; every spot of a unit has equal weight)."""
    x = np.asarray(x, float); unit = np.asarray(unit).astype(str); vals = []
    for a, b in itertools.combinations(units, 2):
        xa, xb = x[mask & (unit == a)], x[mask & (unit == b)]
        if len(xa) == 0 or len(xb) == 0: return np.nan
        vals.append(float(wasserstein_distance(xa, xb)))
    return float(np.mean(vals))
def auroc_mw(s_low, s_high):
    """Directed AUROC = P(s_high > s_low) + 0.5 P(s_high == s_low), computed as the Mann-Whitney U statistic with average ranks (identical to sklearn roc_auc_score with the high class positive)."""
    s_low = np.asarray(s_low, float); s_high = np.asarray(s_high, float); n0, n1 = len(s_low), len(s_high); r = rankdata(np.r_[s_low, s_high]); return float((r[n0:].sum() - n1 * (n1 + 1) / 2.0) / (n0 * n1))
def auroc_directed(score, label, lo, hi, min_side=MIN_SIDE):
    """AUROC of the ordered pair lo < hi (later / deeper zone positive); NaN unless both sides have >= min_side spots. No absolute value, no max(AUC, 1 - AUC)."""
    label = np.asarray(label); a = label == lo; b = label == hi
    if a.sum() < min_side or b.sum() < min_side: return np.nan
    return auroc_mw(np.asarray(score, float)[a], np.asarray(score, float)[b])
def mean_adjacent_auroc(score, label, pairs, min_side=MIN_SIDE):
    """Equal-weight mean of the pooled pair AUROCs; NaN if any pair is not formal (no averaging of the remaining pairs)."""
    vals = [auroc_directed(score, label, lo, hi, min_side) for lo, hi in pairs]; return float(np.mean(vals)) if np.isfinite(vals).all() else np.nan, vals
SKIN_PAIRS = {"skin_A1B1_6unit": [("E", "D"), ("D", "A")], "skin_C1D1": [("E", "D"), ("D", "A"), ("A", "M")]}
SI_PAIRS = [(1, 2), (2, 3), (3, 4), (4, 5)]

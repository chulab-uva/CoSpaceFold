"""Orientation and rank of the final axis (cospacefold 0.2).

The raw output of the selected final network has an arbitrary sign. Orientation = ONE whole-dataset flip at most, so that the final axis runs in the same direction as the
run's OWN anchor (zt of the final input, the warm-up target): flip when the Spearman correlation of the axis with the anchor is negative. No cell type, marker, image or
benchmark reference is used, and the anchor's own direction is the reference-free coordinate convention of align.py - so the global direction of the result is a mathematical
convention, not an anatomical orientation (it does not identify superficial / deep or crypt / villus).

Rules: rho > 0 -> kept; rho < 0 -> flipped (multiplied by -1); rho == 0 or undefined -> kept and reported as undetermined (warning). A constant axis cannot be oriented: it is
reported as constant and undetermined, left unflipped, and its rank map is 0.5 everywhere. A constant or non-finite anchor is rejected. Then ONE whole-dataset rank:
isodepth = (average rank - 1) / (N - 1). No per-unit flip, shift, scaling or re-ranking."""
import warnings
import numpy as np
from scipy.stats import spearmanr, rankdata

RULE = "one whole-dataset flip when Spearman(axis, the run's anchor zt) < 0; rho == 0 or undefined: no flip, reported as undetermined; no cell type, marker or benchmark reference"


def orient_to_anchor(v, anchor):
    """Returns (oriented axis, rho = Spearman(v, anchor) before the flip, flipped, constant, undetermined)."""
    v = np.asarray(v, float); anchor = np.asarray(anchor, float).reshape(-1)
    if len(anchor) != len(v): raise ValueError("orient_to_anchor: the anchor has a different number of rows than the axis")
    if not np.isfinite(anchor).all() or anchor.std() == 0: raise ValueError("orient_to_anchor: the anchor is constant or non-finite; it cannot orient anything")
    if not np.isfinite(v).all(): raise ValueError("orient_to_anchor: the axis has non-finite values")
    if v.std() == 0: warnings.warn("orient_to_anchor: the axis is constant; it cannot be oriented and its rank map is 0.5 everywhere"); return v.copy(), float("nan"), False, True, True
    rho = float(spearmanr(v, anchor)[0])
    if not np.isfinite(rho) or rho == 0: warnings.warn(f"orient_to_anchor: Spearman(axis, anchor) = {rho}; the direction is undetermined and the axis is kept as computed"); return v.copy(), rho, False, False, True
    flip = bool(rho < 0); return (-v if flip else v.copy()), rho, flip, False, False


def grank(v):
    """Global average-rank map to [0, 1]; ties receive equal values."""
    v = np.asarray(v, float); return (rankdata(v) - 1) / (len(v) - 1)

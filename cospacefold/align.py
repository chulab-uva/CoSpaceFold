"""Stage 3a - the reference-free alignment of the per-unit rough axes (the deterministic pre-release anchor) and the per-unit coordinate / one-hot construction.

Model (one rank-1 model over all selected, standardised features F, N x P):

    F_ij = a_j + b_j * d_i + residual,      d_i = alpha_u(i) + beta_u(i) * z_i        (alpha_u, beta_u unrestricted: beta_u may be negative)

z is the fixed per-unit standardised rough axis. Let Y = F minus its column means and S the set of cohort-centred vectors of the per-unit affine form above. Once the
intercepts are eliminated (a_j = mean_j(F) - b_j * mean(d)) and the arbitrary scale of d is fixed, the least-squares problem is

    maximise ||Y^T d||^2 over d in S with ||d|| = 1.

Its exact solution is the leading left singular vector u1 of P Y (P = the orthogonal projector onto S), unique up to one global sign when sigma1 > sigma2: for d in S,
||Y - d b^T||^2 = ||(I - P) Y||^2 + ||P Y - d b^T||^2, and the second term is minimised by the best rank-1 approximation of P Y. P Y is computed without any N x N matrix:
within every unit, each feature column is replaced by its ordinary-least-squares fit on [1, z_u], and the result is centred over the cohort. Replacing z_u by a_u + c_u * z_u
(c_u != 0; e.g. -z_u, or 1 - rank) leaves every per-unit fit, hence P Y and the solution, unchanged: no reference cell type and no per-unit pre-flip is needed, and there is no
initial value.

The returned quantities are consistent by construction: d = alpha_u + beta_u * z exactly (alpha, beta from the per-unit OLS of sqrt(N) * u1 on [1, z_u]); (a, b) are the
least-squares feature intercepts / slopes of that same d; iso = the global average-rank map of d; zt = standardised iso (float32, the warm-up target).

Global direction: (d, b) and (-d, -b) fit equally well. The package returns the sign under which the feature with the largest absolute loading |b_j| has b_j > 0 (exact
ties: the lowest column index). This is a coordinate convention, NOT an anatomical orientation: it does not identify superficial / deep, crypt / villus or any marker direction.

Failure handling (never a silent "unique" axis): non-finite F or z -> ValueError; a unit whose rough axis is constant (no within-unit ordering) -> CoSpaceFoldError; no
feature variation explained by any admissible coordinate (sigma1^2 <= MIN_SIGNAL_FRACTION * ||Y||^2) -> CoSpaceFoldError; a numerically repeated leading singular value
((sigma1 - sigma2) / sigma1 < REL_GAP_ERROR, about the precision of float32 rank inputs) -> CoSpaceFoldError, the axis is not identified; lambda2 / lambda1 =
(sigma2 / sigma1)^2 >= NEAR_REPEATED_RATIO -> AlignmentWarning and a recorded flag (weakly identified); a FLAT unit -> AlignmentWarning. Flatness is measured by the unit's spread
ratio |beta_u| * sd(z_u) / sd(d) - the SD of the unit's fitted coordinate relative to the cohort SD of d, which does not change under any affine rescaling of z_u (a flipped or
rescaled ruler gives the same ratio). A unit is flat when its ratio is <= FLAT_UNIT_REL: it carries no meaningful within-unit ordering, and the within-unit ranks of its spots in
the anchor then reflect floating-point roundoff. When EVERY unit is flat, the shared feature signal is carried only by between-unit offsets; a separate explicit warning says so
(all_units_flat in the diagnostics). The fitted coordinates are never altered by these diagnostics.

legacy_als_align is the alternating-least-squares iteration of cospacefold 0.1, verbatim and reference-oriented. The 0.2 pipeline does NOT use it; it is kept only for
audits of 0.1 results. Its finite iteration is a power method (one step = Q Y Y^T d, Q = P with every per-unit slope shrunk by vz / (vz + 1e-12)) whose result can depend on
the start - e.g. on per-unit pre-flips - when the start is (nearly) orthogonal to u1, and its alpha / beta are those of the last iteration BEFORE its final standardisation."""
import warnings
import numpy as np
from scipy.stats import pearsonr
from ._util import uni, zc, as_str, CoSpaceFoldError, AlignmentWarning

REL_GAP_ERROR = 1e-6           # (sigma1 - sigma2) / sigma1 below this: the leading direction is not identified numerically -> error
NEAR_REPEATED_RATIO = 0.9      # lambda2 / lambda1 = (sigma2 / sigma1)^2 at or above this: weakly identified -> AlignmentWarning + flag (a heuristic, not a test)
MIN_SIGNAL_FRACTION = 1e-12    # sigma1^2 / ||Y||_F^2 at or below this: no shared signal -> error
FLAT_UNIT_REL = 1e-6           # spread ratio |beta_u| * sd(z_u) / sd(d) <= this: the unit is (nearly) flat on the aligned axis -> AlignmentWarning (invariant to affine rescaling of z_u)
SPREAD_RATIO = "|beta_u| * sd(z_u) / sd(d): the SD of the unit's fitted coordinate relative to the cohort SD of the aligned coordinate d (population SDs; invariant to any affine rescaling of z_u)"
METHOD = "exact orthogonal projection onto the per-unit affine span (OLS of every feature on [1, z_u] within each unit, then cohort centring) + leading singular vector; no iteration, no initial value, no reference cell type"
SIGN_RULE = "the feature with the largest absolute loading |b_j| has b_j > 0 (exact ties: the lowest column index); a coordinate convention, not an anatomical orientation"


def _unit_rows(unit, units, N):
    unit = as_str(unit); units = [str(u) for u in units]
    if len(unit) != N: raise ValueError(f"spectral_align: {len(unit)} unit labels for {N} rows")
    if len(set(units)) != len(units): raise ValueError("spectral_align: units has duplicates")
    idx = {u: np.where(unit == u)[0] for u in units}
    empty = [u for u, r in idx.items() if len(r) == 0]
    if empty: raise ValueError(f"spectral_align: units without spots: {empty}")
    if sum(len(r) for r in idx.values()) != N: raise ValueError("spectral_align: every spot must belong to exactly one of the listed units")
    return idx


def recon(F, d):
    """Least-squares feature intercepts / slopes of a coordinate d and the mean squared reconstruction error (the definition used by cospacefold 0.1). Returns (mse, a, b)."""
    zs = d - d.mean(); den = (zs * zs).sum(); b = (F * zs[:, None]).sum(0) / den; a = F.mean(0) - b * d.mean()
    return float(((F - (a[None, :] + d[:, None] * b[None, :])) ** 2).mean()), a, b


def spectral_align(F, z, unit, units, feature_names=None):
    """F: N x P standardised selected features; z: N per-unit standardised rough axis (any per-unit affine version - sign included - gives the same result).
    Returns dict(d = the pre-rank aligned coordinate (N, mean ~0, sd ~1, equal to alpha_u + beta_u * z exactly), iso = rank-uniform anchor, zt = standardised iso (float32),
    alpha {unit}, beta {unit}, a (P), b (P), mse, diagnostics). See the module docstring for the solution, the sign convention and the failure handling."""
    F = np.asarray(F, np.float64); z = np.asarray(z, np.float64).reshape(-1)
    if F.ndim != 2 or F.shape[0] < 2 or F.shape[1] < 1: raise ValueError("spectral_align: F must be N x P with N >= 2 and P >= 1")
    N, P_ = F.shape
    if len(z) != N: raise ValueError(f"spectral_align: z has {len(z)} values for {N} rows")
    if not np.isfinite(F).all(): raise ValueError("spectral_align: F has non-finite values")
    if not np.isfinite(z).all(): raise ValueError("spectral_align: z has non-finite values")
    if feature_names is not None and len(feature_names) != P_: raise ValueError("spectral_align: feature_names length differs from the number of columns of F")
    idx = _unit_rows(unit, units, N)
    Y = F - F.mean(0); tot = float((Y * Y).sum())
    if not tot > 0: raise CoSpaceFoldError("spectral_align: every selected feature is constant over the cohort; there is nothing to align")
    PY = np.empty_like(Y); zcu = {}; vz = {}
    for u, r in idx.items():
        zu = z[r]
        if len(r) < 2 or zu.max() == zu.min(): raise CoSpaceFoldError(f"spectral_align: unit {u!r}: the rough axis is constant over its {len(r)} spot(s); its affine map is not identified - every unit needs a non-constant rough axis")
        c = zu - zu.mean(); v = float(c @ c); Yu = Y[r]; mu = Yu.mean(0)
        PY[r] = mu[None, :] + np.outer(c, (c @ (Yu - mu[None, :])) / v); zcu[u] = c; vz[u] = v          # per unit: OLS fit of every feature column on [1, z_u]
    PY -= PY.mean(0)                                                                                        # cohort centring -> P Y (the projection onto S)
    Us, s, _ = np.linalg.svd(PY, full_matrices=False)
    s1 = float(s[0]); s2 = float(s[1]) if len(s) > 1 else 0.0; frac = s1 * s1 / tot
    if not (np.isfinite(s1) and s1 > 0) or frac <= MIN_SIGNAL_FRACTION:
        raise CoSpaceFoldError(f"spectral_align: no feature variation is explained by any per-unit affine coordinate (sigma1^2 / ||Y||^2 = {frac:.3e} <= {MIN_SIGNAL_FRACTION:g}); there is no shared axis to align")
    rel_gap = (s1 - s2) / s1; ratio = (s2 / s1) ** 2
    if rel_gap < REL_GAP_ERROR:
        raise CoSpaceFoldError(f"spectral_align: the two largest singular values of the projected features are numerically equal (sigma1 = {s1:.6g}, sigma2 = {s2:.6g}, relative gap {rel_gap:.3e} < {REL_GAP_ERROR:g}): "
                               "the data do not identify one shared axis within the leading subspace, so none is returned (check the selected features and the units)")
    notes = []
    if ratio >= NEAR_REPEATED_RATIO:
        notes.append(f"near-repeated leading singular value: lambda2 / lambda1 = {ratio:.4f} >= {NEAR_REPEATED_RATIO:g}; the shared axis is weakly identified (small changes of the features can rotate it within the leading subspace)")
    d0 = Us[:, 0] * np.sqrt(N)                                                                              # unit vector -> mean ~0, sd ~1
    alpha = {}; beta = {}; d = np.empty(N)
    for u, r in idx.items():
        be = float(zcu[u] @ d0[r]) / vz[u]; al = float(d0[r].mean()) - be * float(z[r].mean()); alpha[u] = al; beta[u] = be; d[r] = al + be * z[r]
    affine_residual = float(np.abs(d - d0).max())                                                           # the SVD vector vs its exact per-unit affine form (rounding only)
    mse, a, b = recon(F, d); j = int(np.argmax(np.abs(b))); flipped = bool(b[j] < 0)
    if flipped:
        alpha = {u: -v for u, v in alpha.items()}; beta = {u: -v for u, v in beta.items()}
        for u, r in idx.items(): d[r] = alpha[u] + beta[u] * z[r]
        mse, a, b = recon(F, d)
    amax = float(abs(b[j])); tie = bool((np.abs(b) == amax).sum() > 1); opp = np.abs(b[b < 0]); margin = float((amax - (opp.max() if len(opp) else 0.0)) / amax)
    sd_d = float(d.std()); spread = {u: abs(beta[u]) * float(z[r].std()) / sd_d for u, r in idx.items()}          # scale-free: a rescaled ruler z_u -> a + c z_u gives beta_u / c
    flat = [u for u in idx if spread[u] <= FLAT_UNIT_REL]; all_flat = len(flat) == len(idx)
    if all_flat: notes.append(f"ALL {len(idx)} units are flat on the aligned axis (spread ratio |beta_u| * sd(z_u) / sd(d) <= {FLAT_UNIT_REL:g} in every unit; largest {max(spread.values()):.3e}): the shared feature signal is "
                              "carried only by between-unit offsets, so the anchor has no meaningful within-unit ordering - within-unit ranks of the anchor reflect floating-point roundoff, not the rough axes")
    elif flat: notes.append(f"unit(s) {flat} are flat on the aligned axis (spread ratio |beta_u| * sd(z_u) / sd(d) <= {FLAT_UNIT_REL:g}; values {', '.join(f'{u}: {spread[u]:.3e}' for u in flat)}): their spots receive "
                            "almost one anchor value and their within-unit ranks carry no meaningful ordering")
    for m in notes: warnings.warn("spectral_align: " + m, AlignmentWarning, stacklevel=2)
    iso = uni(d); zt = zc(iso).astype(np.float32)
    diag = dict(method=METHOD, sign_rule=SIGN_RULE, n_spots=int(N), n_features=int(P_), n_units=len(idx), singular_values=[float(x) for x in s[:6]], lambda2_over_lambda1=float(ratio), relative_gap=float(rel_gap),
                near_repeated=bool(ratio >= NEAR_REPEATED_RATIO), explained_fraction=float(frac), projected_fraction=float((PY * PY).sum() / tot), sign_feature_index=j,
                sign_feature_name=(str(feature_names[j]) if feature_names is not None else None), sign_tie=tie, sign_margin=margin, flipped_by_sign_rule=flipped, affine_residual=affine_residual,
                d_mean=float(d.mean()), d_sd=float(d.std()), n_negative_beta=int(sum(v < 0 for v in beta.values())), unit_spread_ratio=spread, spread_ratio_definition=SPREAD_RATIO, flat_units=flat,
                all_units_flat=bool(all_flat), warnings=notes,
                thresholds=dict(rel_gap_error=REL_GAP_ERROR, near_repeated_ratio=NEAR_REPEATED_RATIO, min_signal_fraction=MIN_SIGNAL_FRACTION, flat_unit_spread_ratio=FLAT_UNIT_REL))
    return dict(d=d, iso=iso, zt=zt, alpha=alpha, beta=beta, a=a, b=b, mse=mse, diagnostics=diag)


def legacy_als_align(F, z, unit, units, ref, ref_low=True, iters=400):
    """cospacefold 0.1's als_align, verbatim (historical, reference-oriented; NOT used by the 0.2 pipeline - kept for audits of 0.1 results).
    F: N x P standardised selected features; z: N per-unit standardised rough axis; ref: N reference cell-type fraction (None: no orientation).
    Returns (iso rank-uniform oriented anchor, zt standardised float32 anchor, alpha {unit}, beta {unit}, a (P), b (P), reconstruction MSE); alpha / beta are those of the last
    iteration before the final standardisation (not synchronised with the returned anchor)."""
    N = len(z); uidx = {un: np.where(unit == un)[0] for un in units}; zstar = z.copy(); alpha = {}; beta = {}
    def recon(zst):
        zs = zst - zst.mean(); den = (zs * zs).sum(); b = (F * zs[:, None]).sum(0) / den; a = F.mean(0) - b * zst.mean()
        return ((F - (a[None, :] + zst[:, None] * b[None, :])) ** 2).mean(), a, b
    for it in range(int(iters)):
        zsm = zstar.mean(); zss = zstar - zsm; den = (zss * zss).sum()
        b = (F * zss[:, None]).sum(0) / den; a = F.mean(0) - b * zsm          # step 1: per-feature a_j, b_j
        bb = (b * b).sum(); t = ((F - a[None, :]) * b[None, :]).sum(1) / bb    # step 2: per-spot optimal t
        for un, idx in uidx.items():
            zu = z[idx]; tu = t[idx]; zum = zu.mean(); vz = ((zu - zum) ** 2).sum()
            be = ((zu - zum) * (tu - tu.mean())).sum() / (vz + 1e-12); al = tu.mean() - be * zum
            alpha[un] = al; beta[un] = be; zstar[idx] = al + be * zu
        zstar = (zstar - zstar.mean()) / (zstar.std() + 1e-8)
    mse, a_fin, b_fin = recon(zstar)
    iso = uni(zstar)
    if ref is not None and (pearsonr(iso, ref)[0] > 0) == ref_low: iso = 1 - iso; zstar = -zstar      # ONE global orientation (reference at the low / high end); ref=None: no orientation
    return iso, zc(iso).astype(np.float32), alpha, beta, a_fin, b_fin, mse


def als_align(*args, **kwargs):
    """Removed in cospacefold 0.2 (it was the reference-oriented ALS of 0.1)."""
    raise CoSpaceFoldError("align.als_align was the reference-oriented alternating least squares of cospacefold 0.1; 0.2 aligns with the exact reference-free spectral_align. "
                           "The historical function is kept, unchanged, as align.legacy_als_align for audits of 0.1 results")


def unit_coords(xy, unit, units):
    """Per unit: subtract the centre, multiply by 1 / RMS radius (computed on the unit's spots); unit one-hot in `units` order. Returns (co float32 N x 2, Bm float32 N x nU, centres, scales)."""
    co = np.zeros((len(xy), 2)); Bm = np.zeros((len(xy), len(units))); ctr = {}; scl = {}
    for k, u in enumerate(units):
        m = unit == u; c = xy[m] - xy[m].mean(0); ctr[u] = xy[m].mean(0); scl[u] = 1.0 / np.sqrt((c ** 2).sum(1).mean()); co[m] = (xy[m] - ctr[u]) * scl[u]; Bm[m, k] = 1
    if Bm.sum(1).min() != 1 or Bm.sum(1).max() != 1: raise ValueError("unit_coords: every spot must belong to exactly one of the listed units")
    return co.astype(np.float32), Bm.astype(np.float32), ctr, scl

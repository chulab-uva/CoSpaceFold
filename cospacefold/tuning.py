"""The staged 5-fold structure scan of `fit(tune=True)` (the benchmark's driver.py / bx_common.py rules as pure functions).

Candidates (fixed lists and order; at most 3 hidden layers; the empty decoder [] is a linear decoder):
  ENCODERS (20) and DECODERS (15) below.
Stages:  A  decoder fixed at [20, 20], every encoder            -> E*
         B  encoder E*, every decoder                            -> D*
         C  if D* != [20, 20]: the two next-best stage-A encoders with D*   (back-check)
         D  best of ALL tested pairs                            -> locked structure
Each CV fit is a complete fit (warm-up + joint updates) on the training rows of the fold only; the validation rows never enter a gradient update and are used once, after
training, for the validation reconstruction MSE (CPU float32 forward of the final weights, float64 MSE). Folds: units in fixed order; barcodes sorted within the unit; ONE
numpy RandomState(0) permutes each unit in turn; numpy.array_split into 5 chunks; chunk f of every unit = validation rows of fold f. All candidates share the folds.
Score = per seed the mean over the 5 folds, then the mean over the seeds (0, 1, 2); a candidate with any missing / non-finite value gets +inf (it is listed, never silently
dropped). Ties on exactly equal scores: fewer total parameters, then lower encoder index, then lower decoder index.

This is a given-upstream cross-validation of the network structure: the features, the rough axes, the feature selection and the anchor are computed once on the whole
cohort, not per fold. The validation error is an internal selection criterion of the model, not a measure of anatomical accuracy."""
import numpy as np
from .network import n_params

ENCODERS = [[32], [64], [128], [256], [20, 20], [32, 32], [64, 64], [128, 128], [256, 256], [32, 32, 32], [64, 64, 64], [128, 128, 128], [256, 256, 256], [64, 32], [128, 64], [256, 128], [64, 32, 16], [128, 64, 32], [256, 128, 64], [512, 512, 512]]
DECODERS = [[], [3], [5], [10], [20], [40], [80], [10, 10], [20, 20], [40, 40], [80, 80], [40, 20], [20, 40], [20, 20, 20], [40, 40, 40]]
FIXED_ENC = [64, 64, 64]; FIXED_DEC = [20, 20]; N_FOLDS = 5; CV_SEEDS = [0, 1, 2]
RULE = dict(score="per seed the mean over the folds of the validation reconstruction MSE, then the mean over the seeds", tie_break="exactly equal finite scores: fewer total parameters, then lower encoder index, then lower decoder index",
            uses_only="the recorded internal validation reconstruction errors of the CV fits; no training error, no geometric / marker / benchmark number")


def make_folds(bc, unit, units, n_folds=N_FOLDS, seed=0):
    """The frozen fold rule (see module docstring). Returns an int array of fold ids (one per row)."""
    bc = np.asarray(bc); unit = np.asarray(unit); rs = np.random.RandomState(seed); fold = np.full(len(bc), -1, int)
    for u in units:
        idx = np.where(unit == u)[0]; idx = idx[np.argsort(bc[idx])]; perm = idx[rs.permutation(len(idx))]
        for f, chunk in enumerate(np.array_split(perm, n_folds)): fold[chunk] = f
    if (fold < 0).any(): raise ValueError("make_folds: some rows belong to no listed unit")
    return fold


def check_folds(fold, unit, units, n_folds=N_FOLDS):
    """Every unit must have at least one validation row in every fold (otherwise a fold would miss a unit entirely)."""
    bad = [(u, f) for u in units for f in range(n_folds) if not ((unit == u) & (fold == f)).any()]
    if bad: raise ValueError(f"folds: unit / fold pairs without validation rows: {bad[:5]} - too few spots per unit for {n_folds} folds")


def combo_score(vals, seeds=CV_SEEDS, n_folds=N_FOLDS):
    """vals: {(seed, fold): val_mse or None}. +inf when any value is missing or non-finite."""
    v = [vals.get((s, f)) for s in seeds for f in range(n_folds)]
    if any(x is None or not np.isfinite(x) for x in v): return float("inf")
    return float(np.mean([float(np.mean([vals[(s, f)] for f in range(n_folds)])) for s in seeds]))


def rank_key(score, enc, dec, nU, P, encoders=ENCODERS, decoders=DECODERS):
    """Lower is better: score, then fewer total parameters, then encoder index, then decoder index (used only for exactly equal scores)."""
    return (score, n_params(nU, P, enc, dec)[0], encoders.index(list(enc)), decoders.index(list(dec)))


def score_table(combos, get_values, nU, P, seeds=CV_SEEDS, n_folds=N_FOLDS, encoders=ENCODERS, decoders=DECODERS):
    """Rank the (encoder, decoder) pairs by the CV score. get_values(enc, dec) -> {(seed, fold): val_mse or None}."""
    rows = []
    for enc, dec in combos:
        enc = list(enc); dec = list(dec); vals = get_values(enc, dec); sc = combo_score(vals, seeds, n_folds); tot, ne, nd = n_params(nU, P, enc, dec); fin = sc != float("inf")
        rows.append(dict(encoder=enc, decoder=dec, encoder_index=encoders.index(enc), decoder_index=decoders.index(dec), n_params=tot, n_params_encoder=ne, n_params_decoder=nd, cv_score=(sc if fin else None), cv_score_finite=fin,
                         per_seed_mean={str(s): (float(np.mean([vals[(s, f)] for f in range(n_folds)])) if all(vals.get((s, f)) is not None and np.isfinite(vals[(s, f)]) for f in range(n_folds)) else None) for s in seeds},
                         values={f"seed{s}_fold{f}": vals.get((s, f)) for s in seeds for f in range(n_folds)}, _key=rank_key(sc, enc, dec, nU, P, encoders, decoders)))
    rows.sort(key=lambda r: r["_key"]); scores = [r["_key"][0] for r in rows]
    for i, r in enumerate(rows): r["rank"] = i + 1; r["n_tied_on_score"] = scores.count(r["_key"][0])
    for r in rows: del r["_key"]
    return rows


def stage_a_combos(encoders=ENCODERS, fixed_dec=FIXED_DEC): return [(list(e), list(fixed_dec)) for e in encoders]
def stage_b_combos(E, decoders=DECODERS): return [(list(E), list(d)) for d in decoders]


def stage_c_combos(ranking_of_encoders, E, D, fixed_dec=FIXED_DEC):
    """The two next-best stage-A encoders with D* when D* differs from the fixed decoder (else nothing: those pairs were tested in stage A)."""
    if list(D) == list(fixed_dec): return []
    others = [list(e) for e in ranking_of_encoders if list(e) != list(E)][:2]; return [(e, list(D)) for e in others]


def decide(stage, get_values, nU, P, E=None, D=None, ranking_A=None, tables=None, encoders=ENCODERS, decoders=DECODERS, fixed_enc=FIXED_ENC, fixed_dec=FIXED_DEC, seeds=CV_SEEDS, n_folds=N_FOLDS):
    """The decision document of one finished stage (a pure function of the recorded validation errors)."""
    base = dict(stage=stage, rule=RULE, cv_seeds=list(seeds), n_folds=int(n_folds))
    if stage == "A":
        tab = score_table(stage_a_combos(encoders, fixed_dec), get_values, nU, P, seeds, n_folds, encoders, decoders)
        return dict(base, question=f"decoder structure {fixed_dec}; which encoder?", table=tab, selected_encoder=tab[0]["encoder"], ranking_of_encoders=[r["encoder"] for r in tab], n_non_finite=sum(1 for r in tab if not r["cv_score_finite"]))
    if stage == "B":
        tab = score_table(stage_b_combos(E, decoders), get_values, nU, P, seeds, n_folds, encoders, decoders)
        return dict(base, question=f"encoder {E}; which decoder?", table=tab, selected_decoder=tab[0]["decoder"], reused_from_stage_A=f"{E} + {fixed_dec}", n_non_finite=sum(1 for r in tab if not r["cv_score_finite"]))
    if stage == "C":
        combos = stage_c_combos(ranking_A, E, D, fixed_dec); need = list(D) != list(fixed_dec)
        return dict(base, question="back-check: the two next-best stage-A encoders with D*", needed=need, reason=(f"D* differs from {fixed_dec}" if need else f"D* equals {fixed_dec}: these pairs were already tested in stage A"), combos=[dict(encoder=e, decoder=x) for e, x in combos])
    if stage == "D":
        A_, B_, C_ = tables["A"], tables["B"], tables["C"]; combos = []
        for e, x in [(r["encoder"], r["decoder"]) for r in A_["table"]] + [(r["encoder"], r["decoder"]) for r in B_["table"]] + [(c["encoder"], c["decoder"]) for c in C_["combos"]]:
            if (e, x) not in combos: combos.append((e, x))
        tab = score_table(combos, get_values, nU, P, seeds, n_folds, encoders, decoders)
        if not tab[0]["cv_score_finite"]: raise RuntimeError("no finite CV score: no structure can be locked (every candidate has a missing or non-finite validation error)")
        fx = next((r for r in tab if r["encoder"] == list(fixed_enc) and r["decoder"] == list(fixed_dec)), None)
        return dict(base, question="best of all tested pairs", n_structures_tested=len(combos), n_cv_fits_used=len(combos) * n_folds * len(seeds), table=tab, locked_encoder=tab[0]["encoder"], locked_decoder=tab[0]["decoder"], locked_cv_score=tab[0]["cv_score"],
                    top3=[dict(encoder=r["encoder"], decoder=r["decoder"], cv_score=r["cv_score"], n_params=r["n_params"]) for r in tab[:3]], equals_fixed_structure=bool(tab[0]["encoder"] == list(fixed_enc) and tab[0]["decoder"] == list(fixed_dec)),
                    fixed_structure_rank=(fx["rank"] if fx else None), fixed_structure_cv_score=(fx["cv_score"] if fx else None), n_non_finite=sum(1 for r in tab if not r["cv_score_finite"]))
    raise ValueError(stage)


def run_scan(get_values, ensure_fits, nU, P, encoders=ENCODERS, decoders=DECODERS, fixed_enc=FIXED_ENC, fixed_dec=FIXED_DEC, seeds=CV_SEEDS, n_folds=N_FOLDS, on_decision=None):
    """Drive the four stages. ensure_fits(combos) must make every CV fit of the listed (encoder, decoder) pairs available (trained or verified) before get_values is called.
    on_decision(stage, doc) is called after each stage (e.g. to persist the decision). Returns dict(stages={A, B, C, D}, locked=(enc, dec))."""
    docs = {}
    def step(st, combos, **kw):
        if combos: ensure_fits(combos)
        docs[st] = decide(st, get_values, nU, P, encoders=encoders, decoders=decoders, fixed_enc=fixed_enc, fixed_dec=fixed_dec, seeds=seeds, n_folds=n_folds, **kw)
        if on_decision: on_decision(st, docs[st])
        return docs[st]
    A_ = step("A", stage_a_combos(encoders, fixed_dec)); E = A_["selected_encoder"]
    B_ = step("B", stage_b_combos(E, decoders), E=E); D = B_["selected_decoder"]
    C_ = step("C", [], E=E, D=D, ranking_A=A_["ranking_of_encoders"]); cc = [(c["encoder"], c["decoder"]) for c in C_["combos"]]
    if cc: ensure_fits(cc)
    D_ = step("D", [], tables=docs)
    return dict(stages=docs, locked=(D_["locked_encoder"], D_["locked_decoder"]))

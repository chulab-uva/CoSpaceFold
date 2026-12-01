"""Optional, explicit re-verification of the plotted benchmark numbers from the bundled frozen predictions and references.
Usage:  python code/recompute_benchmarks.py --verify
Scope (everything a figure plots as a statistic or as a predicted value):
  Figure 1  : mean adjacent-zone AUROC, pooled KRT14 Spearman, W1 on the global rank and on the cohort-wide linear min-max scale (selected models, 8 methods x 2 skin cohorts)
  Figures 2/3: the plotted spot values equal the frozen oriented / rank / min-max axes; the printed pooled Spearman per row
  Figure 4  : the four adjacent-pair AUROCs and their mean (8 methods); the plotted spot values equal the frozen axes
  Figure 5  : KRT14 Spearman, mean adjacent AUROC and W1 of EVERY trained candidate (260 per cohort) and of SpaceFold's single solution; the selected candidate of every row equals the saved selection index
  Figure 6  : x (warm-up) and y (no warm-up) of all 240 seed pairs recomputed from the candidate axes, the selected flags against the saved selection indices, the higher / tie flags and the per-panel counts
  Figure 7  : KRT14 Spearman and W1 of all 180 ablation candidates and of the 6 selected models; selected seeds against the saved selection indices
  Figure 8/9: the plotted signed distances equal the bundled reference
Not recomputed: nothing is trained, selected, re-oriented or re-masked (orientation is the frozen one stored with each axis; the global rank is recomputed from the stored oriented axis and compared with the
stored rank; masks and labels are the bundled frozen references); zone labels and KRT14 distances are frozen inputs; the ablation arms have no marker AUROC in any figure and none is computed.
Never run by reproduce_figures.py or by the packaging. Writes provenance/VERIFY_REPORT.json and exits non-zero on any difference above 1e-9. Requirements: numpy, pandas, scipy."""
import os, sys, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, os.path.join(HERE, "benchmark")); sys.path.insert(0, os.path.join(HERE, "plotting"))
import numpy as np, pandas as pd
import metrics as M
import common as C
def load(name): return pd.read_csv(os.path.join(ROOT, "data", "plot_tables", name), float_precision="round_trip")
def main(verify):
    if not verify: print("Nothing done. Pass --verify to recompute and compare the benchmark statistics (optional, slow-ish)."); return 0
    t0 = time.time(); R = dict(started_utc=time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()), checks=[], max_abs_diff={}); diffs = {}
    def add(name, key, a, b):
        d = abs(float(a) - float(b)) if np.isfinite(a) and np.isfinite(b) else (0.0 if (not np.isfinite(a) and not np.isfinite(b)) else np.inf); diffs.setdefault(key, []).append(d); return d
    F1 = load("fig01_pareto_points.csv"); W1S = load("fig01_w1_scales.csv"); F2 = load("fig02_metrics.csv"); F4 = load("fig04_si_auroc_values.csv"); F5 = load("fig05_warmup_all_candidates.csv"); F7 = load("fig07_feature_ablation_seeds.csv"); F7s = load("fig07_feature_ablation_selected.csv")
    F6 = load("fig06_warmup_paired_default.csv"); F6c = load("fig06_paired_counts.csv"); F4s = pd.read_csv(os.path.join(ROOT, "data", "plot_tables", "fig04_si_spatial_spots.csv.gz"), float_precision="round_trip"); F8 = load("fig08_krt14_spots.csv")
    # default output scale plotted in Figures 2-4: global rank for the two CoSpaceFold rows, the oriented unranked network output for Vanilla / Multi-GASTON, SpaceFold's oriented min-max output
    SCALE_COL = {m: ("rank__" + m if m in ("cospacefold_default", "cospacefold_auto") else "oriented__" + m) for m in C.MAIN8}
    for ds in (C.AB, C.CD, C.SI):
        ax = np.load(os.path.join(ROOT, "data", "benchmark_inputs", f"axes__{ds}.npz"), allow_pickle=True); cand = np.load(os.path.join(ROOT, "data", "benchmark_inputs", f"candidates__{ds}.npz"), allow_pickle=True); ref = pd.read_csv(os.path.join(ROOT, "data", "benchmark_inputs", f"reference__{ds}.csv.gz"), float_precision="round_trip")
        bc = ax["barcode"].astype(str); unit = ax["unit"].astype(str); units = C.COHORT[ds]["units"]; assert np.array_equal(ref.barcode.values.astype(str), bc); N = len(bc)
        if ds == C.SI: mask = np.ones(N, bool); y = ref.zc.values.astype(float); lab = ref.zlab.values.astype(int); pairs = M.SI_PAIRS
        else: mask = ref.krt14_reference_valid.astype(str).str.lower().eq("true").values; y = ref.krt14_d_signed_um.values.astype(float); lab = ref.zone_label.values.astype(str); pairs = M.SKIN_PAIRS[ds]
        # ---- selected models (Figures 1-4, 7 selected)
        for m in C.MAIN8 + (C.ABLATION_ARMS if ds != C.SI else []):
            o = ax[f"oriented__{m}"]; rk = M.global_rank(o); d = add("rank", "stored rank = rank(oriented)", np.abs(rk - ax[f"rank__{m}"]).max(), 0.0)
            rho = M.pooled_spearman(rk, y, mask); w1 = M.mean_pairwise_w1(rk, unit, mask, units)
            if m in C.MAIN8 and ds != C.SI:
                row = F1[(F1.dataset == ds) & (F1.method == m)].iloc[0]; add("f1", "Figure1 KRT14 Spearman", rho, row.y_krt14_spearman); add("f1", "Figure1 W1 global rank", w1, row.w1_mean_allrank)
                mean_auc, _ = M.mean_adjacent_auroc(o, lab, pairs); add("f1", "Figure1 mean adjacent AUROC", mean_auc, row.x_auroc)
                w1mm = M.mean_pairwise_w1(M.linear_minmax(o), unit, mask, units); add("f1", "Figure1 W1 linear min-max", w1mm, W1S[(W1S.dataset == ds) & (W1S.method == m)].w1_global_minmax.iloc[0])
                add("f2", "Figure2/3 Spearman", rho, F2[(F2.dataset == ds) & (F2.method == m)].spearman_pooled.iloc[0])
            if m in C.MAIN8 and ds == C.SI:
                mean_auc, vals = M.mean_adjacent_auroc(o, lab, pairs); add("f4", "Figure4 fixed_mean4", mean_auc, F4[(F4.method == m) & (F4.column == "fixed_mean4")].value.iloc[0])
                for (lo, hi), v in zip(pairs, vals): add("f4", "Figure4 pair AUROC", v, F4[(F4.method == m) & (F4.column == f"AUC{lo}v{hi}")].value.iloc[0])
            if m in C.ABLATION_ARMS:
                row = F7s[(F7s.dataset == ds) & (F7s.method == m)].iloc[0]; add("f7", "Figure7 selected Spearman", rho, row.x_spearman); add("f7", "Figure7 selected W1", w1, row.w1_mean)
        # ---- all candidates (Figure 5, Figure 7 seeds)
        for m in [r for r in C.WARMUP_ROWS if r != C.SFM] + (C.ABLATION_ARMS if ds != C.SI else []):
            O = cand[f"{m}__oriented"]; seeds = cand[f"{m}__seeds"]; lasso = cand[f"{m}__lasso"] if f"{m}__lasso" in cand.files else np.full(len(seeds), np.nan); n = O.shape[1]
            for j in range(n):
                rk = M.global_rank(O[:, j]); rho = M.pooled_spearman(rk, y, mask); w1 = M.mean_pairwise_w1(rk, unit, mask, units); mean_auc, vals = M.mean_adjacent_auroc(O[:, j], lab, pairs)
                if m in C.ABLATION_ARMS:
                    row = F7[(F7.dataset == ds) & (F7.method == m) & (F7.seed == int(seeds[j]))].iloc[0]; add("f7c", "Figure7 candidate Spearman", rho, row.krt14__signed_valid__spearman_pooled); add("f7c", "Figure7 candidate W1", w1, row.krt14__signed_valid__w1_mean); continue
                g = F5[(F5.dataset == ds) & (F5.method == m) & (F5.seed == int(seeds[j]))]
                if np.isfinite(lasso[j]): g = g[np.isclose(g.lasso.astype(float), lasso[j])]
                gi = g.set_index("metric")
                if ds != C.SI: add("f5", "Figure5 KRT14 Spearman (candidates)", rho, gi.loc["rho", "raw_value"])
                add("f5", "Figure5 mean adjacent AUROC (candidates)", mean_auc, gi.loc["auroc", "raw_value"]); add("f5", "Figure5 W1 (candidates)", w1, gi.loc["negw1", "raw_value"])
        # ---- SpaceFold single solution: Spearman / AUROC on the default output are invariant to the rank transform; W1 on its global rank
        o = ax["oriented__spacefold_default"]; rk = M.global_rank(o); add("sf", "SpaceFold stored rank = rank(oriented)", np.abs(rk - ax["rank__spacefold_default"]).max(), 0.0)
        if ds != C.SI:
            row = F1[(F1.dataset == ds) & (F1.method == C.SFM)].iloc[0]; add("sf", "SpaceFold Figure1 Spearman", M.pooled_spearman(o, y, mask), row.y_krt14_spearman); add("sf", "SpaceFold Figure1 W1 rank", M.mean_pairwise_w1(rk, unit, mask, units), row.w1_mean_allrank); add("sf", "SpaceFold Figure1 AUROC", M.mean_adjacent_auroc(o, lab, pairs)[0], row.x_auroc)
        g = F5[(F5.dataset == ds) & (F5.method == C.SFM)].set_index("metric"); add("sf", "SpaceFold Figure5 AUROC", M.mean_adjacent_auroc(o, lab, pairs)[0], g.loc["auroc", "raw_value"]); add("sf", "SpaceFold Figure5 W1 rank", M.mean_pairwise_w1(rk, unit, mask, units), g.loc["negw1", "raw_value"])
        if ds != C.SI: add("sf", "SpaceFold Figure5 KRT14 Spearman (skin mask)", M.pooled_spearman(o, y, mask), g.loc["rho", "raw_value"])
        # ---- selected candidate of every trained row = the saved selection index (Figure 5 red diamonds, Figure 7 selected seeds)
        for m in [r for r in C.WARMUP_ROWS if r != C.SFM]:
            j = int(cand[f"{m}__selected_index"]); s = F5[(F5.dataset == ds) & (F5.method == m) & (F5.metric == "auroc") & (F5.selected == True)]; add("sel", "Figure5 selected candidate = saved selection index (seed)", float(s.seed.iloc[0]), float(cand[f"{m}__seeds"][j]))
            if f"{m}__lasso" in cand.files and np.isfinite(cand[f"{m}__lasso"][j]): add("sel", "Figure5 selected candidate = saved selection index (lasso)", float(s.lasso.iloc[0]), float(cand[f"{m}__lasso"][j]))
        if ds != C.SI:
            for m in C.ABLATION_ARMS: j = int(cand[f"{m}__selected_index"]); add("sel", "Figure7 selected seed = saved selection index", float(F7s[(F7s.dataset == ds) & (F7s.method == m)].selected_seed.iloc[0]), float(cand[f"{m}__seeds"][j]))
        # ---- Figure 6: the 30 seed pairs per panel (warm-up vs no warm-up, default structure) recomputed from the candidate axes; selected / higher flags; per-panel counts
        wm, nm = "cospacefold_default", "cospacefold_nowarmup_default_structure"; Ow, Sw, Iw = cand[f"{wm}__oriented"], cand[f"{wm}__seeds"], int(cand[f"{wm}__selected_index"]); On, Sn, In = cand[f"{nm}__oriented"], cand[f"{nm}__seeds"], int(cand[f"{nm}__selected_index"])
        def stat(metric, o):
            if metric == "rho": return M.pooled_spearman(M.global_rank(o), y, mask)
            if metric == "auroc": return M.mean_adjacent_auroc(o, lab, pairs)[0]
            return M.mean_pairwise_w1(M.global_rank(o), unit, mask, units)
        for panel, g in F6[F6.dataset == ds].groupby("panel"):
            metric = g.metric.iloc[0]; cnt = dict(warmup_higher=0, nowarmup_higher=0, ties=0)
            for r in g.itertuples():
                jw = int(np.where(Sw == int(r.seed))[0][0]); jn = int(np.where(Sn == int(r.seed))[0][0]); xw = stat(metric, Ow[:, jw]); yn = stat(metric, On[:, jn]); add("f6", "Figure6 x (warm-up) raw", xw, r.x_warmup_raw); add("f6", "Figure6 y (no warm-up) raw", yn, r.y_nowarmup_raw)
                xp, yp = ((-xw, -yn) if metric == "negw1" else (xw, yn)); add("f6", "Figure6 x plotted", xp, r.x_plot); add("f6", "Figure6 y plotted", yp, r.y_plot)
                add("f6", "Figure6 selected flags = saved selection indices", float(bool(r.warm_selected if hasattr(r, "warm_selected") else r.warmup_selected) == (jw == Iw)) + float(bool(r.nowarmup_selected) == (jn == In)), 2.0)
                hw, hn = xp > yp, yp > xp; add("f6", "Figure6 higher flags", float(bool(r.warmup_higher) == hw) + float(bool(r.nowarmup_higher) == hn), 2.0); cnt["warmup_higher" if hw else ("nowarmup_higher" if hn else "ties")] += 1
            c = F6c[(F6c.dataset == ds) & (F6c.metric == metric)].iloc[0]
            for k in ("warmup_higher", "nowarmup_higher", "ties"): add("f6c", f"Figure6 panel count {k}", cnt[k], getattr(c, k))
            add("f6c", "Figure6 panel n", len(g), c.n); add("f6c", "Figure6 selected seed (warm-up)", float(Sw[Iw]), c.warmup_selected_seed); add("f6c", "Figure6 selected seed (no warm-up)", float(Sn[In]), c.nowarmup_selected_seed)
        # ---- plotted spot values of Figures 2 / 3 / 4 / 8 equal the frozen inputs
        pos = {b: i for i, b in enumerate(bc)}
        if ds != C.SI:
            S2 = pd.read_csv(os.path.join(ROOT, "data", "plot_tables", f"fig02_spots__{ds}.csv.gz"), float_precision="round_trip")
            for m in C.MAIN8: g = S2[S2.method == m]; idx = np.array([pos[b] for b in g.barcode.astype(str)]); add("spots", "Figure2/3 plotted axis = frozen axis", np.abs(g.predicted_axis.values.astype(float) - ax[SCALE_COL[m]][idx]).max(), 0.0)
            g = F8[F8.dataset == ds]; idx = np.array([pos[b] for b in g.barcode.astype(str)]); d_ref = ref.krt14_d_signed_um.values.astype(float)[idx]; d_plot = g.d_signed_um.values.astype(float); both = np.isfinite(d_ref) & np.isfinite(d_plot); add("spots", "Figure8/9 plotted signed distance = reference", float(np.abs(d_ref[both] - d_plot[both]).max()) + float((np.isfinite(d_ref) != np.isfinite(d_plot)).sum()), 0.0)
        else:
            for m in C.MAIN8: g = F4s[F4s.method == m]; idx = np.array([pos[b] for b in g.barcode.astype(str)]); add("spots", "Figure4 plotted axis = frozen axis", np.abs(g.predicted_axis.values.astype(float) - ax[SCALE_COL[m]][idx]).max(), 0.0)
        print(f"{ds}: done ({time.time() - t0:.0f}s)", flush=True)
    TOL = 1e-9; summary = {k: dict(n=len(v), max_abs_diff=float(np.max(v)), passed=bool(np.max(v) <= TOL)) for k, v in diffs.items()}; ok = all(s["passed"] for s in summary.values())
    R.update(finished_utc=time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()), seconds=round(time.time() - t0, 1), tolerance=TOL, passed=ok, comparisons=summary, n_comparisons=int(sum(len(v) for v in diffs.values())), definitions=dict(rank="(average rank - 1)/(N - 1) over all cohort spots", spearman="scipy spearmanr of the global rank against the unranked reference over the mask (KRT14 decided-side spots; SI all spots)", w1="scipy wasserstein_distance between the two units' rank values on the mask, equal-weight mean over all unit pairs", auroc="Mann-Whitney directed AUROC (ties 0.5), later zone positive, >= 10 spots per side, equal-weight mean over the pairs"), versions=dict(python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__, scipy=__import__("scipy").__version__))
    os.makedirs(os.path.join(ROOT, "provenance"), exist_ok=True); json.dump(R, open(os.path.join(ROOT, "provenance", "VERIFY_REPORT.json"), "w", encoding="utf-8"), indent=1)
    for k, s in summary.items(): print(f"{'PASS' if s['passed'] else 'FAIL'}  {k}: n={s['n']} max|diff|={s['max_abs_diff']:.2e}")
    print("VERIFY", "PASSED" if ok else "FAILED", f"({R['n_comparisons']} comparisons, {time.time() - t0:.0f}s)"); return 0 if ok else 1
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--verify", action="store_true"); sys.exit(main(ap.parse_args().verify))

"""cospacefold 0.2: the reference-free alignment and the removal of the reference cell type. Synthetic data only; TEST budgets (not benchmark settings); no real dataset.
 1 signed per-unit affine reparameterisation (reversal, 1 - rank, shift / scale) leaves the aligned axis unchanged; alpha / beta transform as stated
 2 the spectral solution equals an independent dense closed form (explicit projector + eigenvector) and minimises the loss over the admissible set
 3 the orthogonal-start counterexample: the 0.1 iteration (400 steps) depends on a per-unit pre-flip and misses the optimum; the spectral solution does not
 4 ties, rank deficiency, zero signal, repeated / near-repeated leading singular values, non-finite input, flat units: explicit errors or warnings
 5 the global sign convention (largest |loading| positive, exact ties -> lowest column) and its invariance to a global reversal of the input
 6 alpha, beta, a, b, d, iso, zt are mutually consistent (d = alpha_u + beta_u z exactly)
 7 no biological reference in the API, the inputs or the outputs; 0.1 final-input files load as provenance only
 8 0.1 results load unchanged (never re-oriented); 0.1 work directories and fit records are refused for new fits (cache isolation by algorithm version)
 9 a light end-to-end upstream (PreparedFeatures -> rough axes -> MI on plain ranks -> spectral anchor -> final fits) with test budgets
10 code review repair 1: the all-flat, offset-only example flags every unit (spread ratio |beta_u| sd(z_u) / sd(d)) with an explicit warning, coordinates unaltered
11 code review repair 1: the flat-unit diagnostics are unchanged under signed affine rescalings a_u + c_u z_u of each unit (|c_u| from 1e-3 to 1e3)"""
import os, sys, json, shutil, tempfile, unittest, warnings, inspect
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cospacefold as cf
from cospacefold import align, orient, select, records as R, _util as U
from cospacefold.inputs import FinalInput, PreparedFeatures
from test_rules import tiny_final_input


def std_units(z, unit, units):
    out = np.empty(len(z))
    for u in units: m = unit == u; out[m] = (z[m] - z[m].mean()) / z[m].std()
    return out


def make_case(seed=0, n=(30, 40, 25), P=5, noise=0.1):
    """Units whose rough axes are affine maps (alternating signs) of one latent depth plus noise; features = depth x loadings + noise, standardised."""
    rs = np.random.RandomState(seed); units = [f"u{k}" for k in range(len(n))]; unit = np.repeat(units, n); N = sum(n); depth = rs.uniform(size=N); z = np.empty(N)
    for k, u in enumerate(units): m = unit == u; z[m] = (1 if k % 2 == 0 else -1) * (2.0 + k) * depth[m] + k + 0.05 * rs.normal(size=int(m.sum()))
    F = np.outer(depth, rs.normal(size=P)) + noise * rs.normal(size=(N, P)); F = (F - F.mean(0)) / F.std(0)
    return F, std_units(z, unit, units), unit, units


def dense_projector(z, unit, units):
    """Explicit orthogonal projector onto S = range(C H) (small N only; an EXPLICIT cutoff - numpy's default pinv cutoff can keep the centring's zero singular value)."""
    N = len(z); H = np.zeros((N, 2 * len(units)))
    for k, u in enumerate(units): m = unit == u; H[m, k] = 1.0; H[m, len(units) + k] = z[m]
    CH = (np.eye(N) - np.ones((N, N)) / N) @ H; Uc, sc, _ = np.linalg.svd(CH, full_matrices=False); Ur = Uc[:, sc > 1e-10 * sc[0]]; return Ur @ Ur.T


def loss(Y, d): return float((Y ** 2).sum() - np.linalg.norm(Y.T @ d) ** 2 / (d @ d))


def counterexample(ratio=0.95, n=50, seed=3):
    """Two equal units; the start z (per-unit standardised) is EXACTLY orthogonal to the leading direction v1 (unit B reversed relative to A) and equal to the second one v2."""
    rs = np.random.RandomState(seed); unit = np.repeat(["A", "B"], n); a = rs.normal(size=n); b = rs.normal(size=n); a = (a - a.mean()) / a.std(); b = (b - b.mean()) / b.std()
    z = np.concatenate([a, b]); v2 = z / np.linalg.norm(z); v1 = np.concatenate([a, -b]); v1 /= np.linalg.norm(v1); G = np.linalg.qr(rs.normal(size=(3, 2)))[0]
    F = np.outer(v1, G[:, 0]) + np.sqrt(ratio) * np.outer(v2, G[:, 1]); return F, z, unit, ["A", "B"], v1, v2


def quiet(f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); return f(*a, **k)


class Alignment(unittest.TestCase):
    def test_1_signed_affine_reparameterisation(self):
        F, z, unit, units = make_case(); r0 = align.spectral_align(F, z, unit, units); c = dict(zip(units, [-2.5, 0.7, -1.0])); sh = dict(zip(units, [3.0, -1.0, 0.25])); z2 = z.copy()
        for u in units: m = unit == u; z2[m] = sh[u] + c[u] * z[m]
        r1 = align.spectral_align(F, z2, unit, units)
        self.assertLess(np.abs(r1["d"] - r0["d"]).max(), 1e-10); self.assertTrue(np.array_equal(r1["iso"], r0["iso"]))
        for u in units: self.assertLess(abs(r1["beta"][u] * c[u] - r0["beta"][u]), 1e-10); self.assertLess(abs(r1["alpha"][u] + r1["beta"][u] * sh[u] - r0["alpha"][u]), 1e-10)
        self.assertLess(r0["beta"]["u0"] * r0["beta"]["u1"], 0); self.assertGreater(r0["beta"]["u0"] * r0["beta"]["u2"], 0); self.assertIn(r0["diagnostics"]["n_negative_beta"], (1, 2))   # signed slopes: u1 runs the other way
        rk = np.concatenate([U.uni(z[unit == u]) for u in units]); rkf = np.concatenate([(1 - U.uni(z[unit == u])) if k % 2 else U.uni(z[unit == u]) for k, u in enumerate(units)])   # rank vs 1 - rank in some units
        a1 = align.spectral_align(F, std_units(rk, unit, units), unit, units); a2 = align.spectral_align(F, std_units(rkf, unit, units), unit, units)
        self.assertLess(np.abs(a1["d"] - a2["d"]).max(), 1e-10); self.assertTrue(np.array_equal(a1["iso"], a2["iso"]))

    def test_2_closed_form_and_optimality(self):
        F, z, unit, units = make_case(seed=1, n=(12, 15, 10), P=4); r = align.spectral_align(F, z, unit, units); d = r["d"]; Y = F - F.mean(0)
        P = dense_projector(z, unit, units); K = P @ Y @ Y.T @ P; w, V = np.linalg.eigh(K); v1 = V[:, -1]
        self.assertGreater(abs(d @ v1) / np.linalg.norm(d), 1 - 1e-12); self.assertLess(abs(loss(Y, d) - ((Y ** 2).sum() - w[-1])), 1e-9 * (Y ** 2).sum())
        self.assertLess(np.abs(P @ d - d).max(), 1e-12)                                                                              # d lies in S (centred per-unit affine form)
        rs = np.random.RandomState(7); worst = min(loss(Y, P @ rs.normal(size=len(d))) for _ in range(500)); self.assertGreaterEqual(worst, loss(Y, d) - 1e-9)
        self.assertAlmostEqual(r["mse"], loss(Y, d - d.mean()) / Y.size, places=12)
        sv = np.linalg.svd(P @ Y, compute_uv=False); self.assertTrue(np.allclose(r["diagnostics"]["singular_values"][:3], sv[:3], rtol=1e-10)); self.assertAlmostEqual(r["diagnostics"]["lambda2_over_lambda1"], (sv[1] / sv[0]) ** 2, places=12)

    def test_3_orthogonal_start_counterexample(self):
        F, z, unit, units, v1, v2 = counterexample(); z_flip = np.concatenate([z[:50], -z[50:]]); Y = F - F.mean(0)
        self.assertLess(abs(z @ v1) / np.linalg.norm(z), 1e-12)                                                                      # the start is orthogonal to the optimum
        res = {}
        for name, zin in (("as_given", z), ("B_preflipped", z_flip)):
            iso_l, _, _, _, _, _, mse_l = align.legacy_als_align(F, zin.copy(), unit, units, None, ref_low=None, iters=400)
            with warnings.catch_warnings(record=True) as ww:
                warnings.simplefilter("always"); r = align.spectral_align(F, zin, unit, units)
            self.assertTrue(any(issubclass(x.category, cf.AlignmentWarning) for x in ww)); self.assertTrue(r["diagnostics"]["near_repeated"])     # lambda2 / lambda1 = 0.95: flagged
            res[name] = (iso_l, mse_l, r)
        self.assertTrue(np.allclose(res["as_given"][0], U.uni(v2)) or np.allclose(res["as_given"][0], 1 - U.uni(v2)))            # the 0.1 iteration stays on the start direction
        self.assertTrue(np.allclose(res["B_preflipped"][0], U.uni(v1)) or np.allclose(res["B_preflipped"][0], 1 - U.uni(v1)))    # ... and finds the optimum only after the pre-flip
        self.assertGreater(res["as_given"][1], res["B_preflipped"][1] * 1.04)
        ra, rb = res["as_given"][2], res["B_preflipped"][2]
        self.assertLess(np.abs(ra["d"] - rb["d"]).max(), 1e-9); self.assertGreater(abs(ra["d"] @ v1) / np.linalg.norm(ra["d"]), 1 - 1e-9); self.assertAlmostEqual(ra["mse"], res["B_preflipped"][1], places=10)
        self.assertLess(ra["beta"]["A"] * ra["beta"]["B"], 0)                                                                        # the optimum reverses unit B relative to A (a negative relative slope)

    def test_4_degenerate_inputs(self):
        F, z, unit, units = make_case(seed=2)
        for bad in (np.where(np.arange(F.size).reshape(F.shape) == 5, np.nan, F), np.where(np.arange(F.size).reshape(F.shape) == 5, np.inf, F)):
            with self.assertRaises(ValueError): align.spectral_align(bad, z, unit, units)
        with self.assertRaises(ValueError): align.spectral_align(F, np.r_[z[:-1], np.nan], unit, units)
        zc = z.copy(); zc[unit == "u1"] = 0.3
        with self.assertRaises(cf.CoSpaceFoldError) as cm: align.spectral_align(F, zc, unit, units)
        self.assertIn("constant", str(cm.exception))
        with self.assertRaises(cf.CoSpaceFoldError): align.spectral_align(np.ones_like(F), z, unit, units)                          # every feature constant
        Yo = np.random.RandomState(0).normal(size=F.shape)
        for u in units:                                                                                                               # features orthogonal to every admissible coordinate: P Y = 0
            m = unit == u; B = np.column_stack([np.ones(int(m.sum())), z[m]]); Yo[m] -= B @ np.linalg.lstsq(B, Yo[m], rcond=None)[0]
        with self.assertRaises(cf.CoSpaceFoldError) as cm: align.spectral_align(Yo, z, unit, units)
        self.assertIn("no feature variation", str(cm.exception))
        Fr, zr, ur, uu, _, _ = counterexample(ratio=1.0)
        with self.assertRaises(cf.CoSpaceFoldError) as cm: align.spectral_align(Fr, zr, ur, uu)
        self.assertIn("numerically equal", str(cm.exception))
        with self.assertRaises(ValueError): align.spectral_align(F, z, unit[:-1], units)
        with self.assertRaises(ValueError): align.spectral_align(F, z, unit, units[:2])                                              # a spot outside the listed units
        zt_ = z.copy(); m = unit == "u0"; zt_[m] = np.round(zt_[m] * 2) / 2                                                           # ties inside a unit are fine
        r = align.spectral_align(F, zt_, unit, units); self.assertTrue(np.isfinite(r["d"]).all()); self.assertTrue(np.array_equal(r["iso"], U.uni(r["d"])))
        r1 = align.spectral_align(F[:, :1], z, unit, units); self.assertGreater(r1["b"][0], 0); self.assertEqual(r1["diagnostics"]["lambda2_over_lambda1"], 0.0)     # one feature
        rs = np.random.RandomState(4); n = (20, 20, 20); un = np.repeat(units, n); zz = std_units(rs.normal(size=60), un, units); dt = zz.copy(); dt[un == "u2"] = 0.0     # unit u2 carries no signal
        Ff = np.outer(dt, rs.normal(size=4)) + 1e-9 * rs.normal(size=(60, 4))
        with warnings.catch_warnings(record=True) as ww:
            warnings.simplefilter("always"); rf = align.spectral_align(Ff, zz, un, units)
        self.assertIn("u2", rf["diagnostics"]["flat_units"]); self.assertTrue(any(issubclass(x.category, cf.AlignmentWarning) and "flat" in str(x.message) for x in ww))

    def test_5_sign_convention(self):
        F, z, unit, units = make_case(seed=5); r = align.spectral_align(F, z, unit, units); j = int(np.argmax(np.abs(r["b"]))); self.assertGreater(r["b"][j], 0); self.assertEqual(r["diagnostics"]["sign_feature_index"], j)
        rn = align.spectral_align(F, -z, unit, units); self.assertLess(np.abs(rn["d"] - r["d"]).max(), 1e-12); self.assertTrue(np.array_equal(rn["iso"], r["iso"]))     # a global reversal of every input changes nothing
        rf = align.spectral_align(-F, z, unit, units); self.assertLess(np.abs(rf["d"] + r["d"]).max(), 1e-12)                         # reversing every FEATURE reverses the convention (documented: the sign is a feature-loading convention)
        g = F[:, 0]; Ft = np.column_stack([g, -g]); rt = align.spectral_align(Ft, z, unit, units)                                    # exact |loading| tie with opposite signs -> the lowest column wins
        self.assertTrue(rt["diagnostics"]["sign_tie"]); self.assertGreater(rt["b"][0], 0); self.assertEqual(rt["b"][0], -rt["b"][1]); self.assertEqual(rt["diagnostics"]["sign_margin"], 0.0)

    def test_10_all_flat_offset_only_example(self):
        """Code review repair 1: only between-unit offsets carry the signal; every beta is roundoff. All units must be flagged (the pre-repair beta / max|beta| rule flagged only one)."""
        units = ["a", "b", "c"]; unit = np.repeat(units, 30); z = np.tile(np.linspace(-1, 1, 30), 3); f = np.repeat([-1.0, 0.0, 1.0], 30); F = np.column_stack([f, -f])
        with warnings.catch_warnings(record=True) as ww:
            warnings.simplefilter("always"); r = align.spectral_align(F, z, unit, units)
        dg = r["diagnostics"]; self.assertEqual(dg["flat_units"], units); self.assertTrue(dg["all_units_flat"]); self.assertEqual(dg["thresholds"]["flat_unit_spread_ratio"], align.FLAT_UNIT_REL)
        for u in units:
            m = unit == u; self.assertAlmostEqual(dg["unit_spread_ratio"][u], abs(r["beta"][u]) * z[m].std() / r["d"].std(), places=20); self.assertLess(dg["unit_spread_ratio"][u], 1e-12)    # roundoff level
            self.assertLess(r["d"][m].std(), 1e-12)
        self.assertTrue(any(issubclass(x.category, cf.AlignmentWarning) and "ALL 3 units are flat" in str(x.message) for x in ww))
        means = [r["d"][unit == u].mean() for u in units]; self.assertTrue(means[0] < means[1] < means[2])            # the offsets are the signal; the tie rule (column 0 positive) fixes the direction
        d = np.empty(len(z))
        for u in units: m = np.where(unit == u)[0]; d[m] = r["alpha"][u] + r["beta"][u] * z[m]
        self.assertTrue(np.array_equal(d, r["d"]))                                                                    # the fitted coordinates are not altered by the diagnostic

    def test_11_flat_diagnostics_invariant_to_signed_affine_rescaling(self):
        """Code review repair 1: the spread ratio |beta_u| sd(z_u) / sd(d) and the flat-unit verdicts do not change when each unit's ruler z_u is replaced by a_u + c_u z_u."""
        rs = np.random.RandomState(4); units = ["u0", "u1", "u2"]; un = np.repeat(units, (20, 20, 20)); zz = std_units(rs.normal(size=60), un, units); dt = zz.copy(); dt[un == "u2"] = 0.0
        Fm = np.outer(dt, rs.normal(size=4)) + 1e-9 * rs.normal(size=(60, 4))                                          # u2 flat, u0 / u1 not
        ua = ["a", "b", "c"]; ul = np.repeat(ua, 30); zf = np.tile(np.linspace(-1, 1, 30), 3); f = np.repeat([-1.0, 0.0, 1.0], 30); Ff = np.column_stack([f, -f])     # all flat
        tr = np.random.RandomState(11)
        for F, z, unit, uu, flat0 in ((Fm, zz, un, units, ["u2"]), (Ff, zf, ul, ua, ua)):
            base = quiet(align.spectral_align, F, z, unit, uu)["diagnostics"]; self.assertEqual(base["flat_units"], flat0); self.assertEqual(base["all_units_flat"], flat0 == uu)
            for trial in range(8):
                c = {u: float(tr.choice([-1, 1]) * 10 ** tr.uniform(-3, 3)) for u in uu}; a = {u: float(tr.normal(scale=10)) for u in uu}; z2 = z.copy()
                for u in uu: m = unit == u; z2[m] = a[u] + c[u] * z[m]
                dg = quiet(align.spectral_align, F, z2, unit, uu)["diagnostics"]
                self.assertEqual(dg["flat_units"], base["flat_units"], (trial, c)); self.assertEqual(dg["all_units_flat"], base["all_units_flat"])
                for u in uu:
                    if u in flat0: self.assertLessEqual(dg["unit_spread_ratio"][u], align.FLAT_UNIT_REL)
                    else: self.assertAlmostEqual(dg["unit_spread_ratio"][u] / base["unit_spread_ratio"][u], 1.0, delta=1e-9)

    def test_6_consistency(self):
        F, z, unit, units = make_case(seed=6); r = align.spectral_align(F, z, unit, units); d = np.empty(len(z))
        for u in units: m = np.where(unit == u)[0]; d[m] = r["alpha"][u] + r["beta"][u] * z[m]
        self.assertTrue(np.array_equal(d, r["d"]))
        mse, a, b = align.recon(F, r["d"]); self.assertEqual(mse, r["mse"]); self.assertTrue(np.array_equal(a, r["a"]) and np.array_equal(b, r["b"]))
        self.assertTrue(np.array_equal(r["iso"], U.uni(r["d"]))); self.assertTrue(np.array_equal(r["zt"], U.zc(r["iso"]).astype(np.float32)))
        self.assertLess(abs(r["d"].mean()), 1e-12); self.assertLess(abs(r["d"].std() - 1), 1e-9); self.assertLess(r["diagnostics"]["affine_residual"], 1e-10)


class Api(unittest.TestCase):
    def test_7_no_reference_in_api_inputs_outputs(self):
        sig = inspect.signature(cf.CoSpaceFold.__init__).parameters; self.assertNotIn("ref_celltype", sig); self.assertNotIn("ref_high", sig)
        self.assertNotIn("ref_celltype", inspect.signature(FinalInput.from_npz).parameters); self.assertNotIn("orient_ref", FinalInput.__dataclass_fields__)
        fi = tiny_final_input()
        with tempfile.TemporaryDirectory() as t:
            p_old = os.path.join(t, "old.npz"); np.savez_compressed(p_old, A=fi.A, zt=fi.zt, co=fi.co, Bm=fi.Bm, bc=fi.bc, unit=fi.unit, unit_order=np.array(fi.unit_order), orient_ref=np.linspace(0, 1, len(fi.bc)), ref_celltype=np.array("Suprabasal"), ref_high=np.array(False))
            with self.assertWarns(cf.LegacyOrientationWarning): g = FinalInput.from_npz(p_old)
            self.assertEqual(g.legacy_orientation["ref_celltype"], "Suprabasal"); self.assertIs(g.legacy_orientation["ref_high"], False); self.assertEqual(g.fingerprint(), FinalInput(A=fi.A, zt=fi.zt, co=fi.co, Bm=fi.Bm, bc=fi.bc, unit=fi.unit, unit_order=fi.unit_order).fingerprint())
            p_re = g.to_npz(os.path.join(t, "re.npz")); keys = set(np.load(p_re).files); self.assertTrue({"legacy_ref_celltype", "legacy_ref_high", "legacy_orient_ref"} <= keys); self.assertFalse({"ref_celltype", "ref_high", "orient_ref"} & keys)
            with self.assertWarns(cf.LegacyOrientationWarning): g2 = FinalInput.from_npz(p_re)
            self.assertEqual(g2.legacy_descriptor(), g.legacy_descriptor()); self.assertEqual(g2.identity(), g.identity())
            p_s1 = os.path.join(t, "s1.npz"); np.savez_compressed(p_s1, A=fi.A, zt=fi.zt, co=fi.co, Bm=fi.Bm, bc=fi.bc, unit=fi.unit, unit_order=np.array(fi.unit_order), orient_ref=np.linspace(0, 1, len(fi.bc)), iso_anchor=fi.iso_anchor)   # the benchmark S1_inputs layout
            with self.assertWarns(cf.LegacyOrientationWarning): g3 = FinalInput.from_npz(p_s1)
            self.assertIsNone(g3.legacy_orientation["ref_high"])
            with self.assertWarns(cf.LegacyOrientationWarning): cf.CoSpaceFold(g, workdir=os.path.join(t, "wd"), device="cpu")
        rs = np.random.RandomState(0); pf = PreparedFeatures(genePC=rs.normal(size=(20, 2)), cellPC=rs.normal(size=(20, 2)), ctfrac=rs.dirichlet([1, 1], 20), ctnames=["typeX", "typeY"], xy=rs.uniform(size=(20, 2)), unit=["a"] * 10 + ["b"] * 10, bc=[f"b{i}" for i in range(20)])
        with tempfile.TemporaryDirectory() as t: r = cf.CoSpaceFold(pf, workdir=t, device="cpu"); self.assertNotIn("ref_celltype", json.dumps(r._manifest, default=str)); self.assertEqual(r._manifest["algorithm_version"], cf.ALGORITHM_VERSION)
        self.assertEqual(cf.__version__, "0.2.3"); self.assertEqual(cf.ALGORITHM_VERSION, "cospacefold-S1-reference-free-2026-10-17"); self.assertNotIn(cf.ALGORITHM_VERSION, U.LEGACY_ALGORITHM_VERSIONS)   # 0.2.1 - 0.2.3: same training procedure, same algorithm version

    def test_8_legacy_results_load_unchanged_and_are_never_continued(self):
        tmp = tempfile.mkdtemp(prefix="cospacefold_legacy_")
        try:
            fi = tiny_final_input(N=40); wd = os.path.join(tmp, "wd01"); rdir = os.path.join(wd, "results", "default__e6-6__d3"); os.makedirs(rdir); N = len(fi.bc); rs = np.random.RandomState(1)
            raw = rs.normal(size=N); oriented = -raw; iso = cf.orient.grank(oriented); ref = cf.orient.grank(raw)                       # a 0.1 result whose axis WAS flipped by the reference cell type
            np.savez_compressed(os.path.join(rdir, "axis.npz"), bc=fi.bc, unit=fi.unit, slide=fi.slide, xy=fi.xy, co=fi.co, depth_raw=raw, depth_oriented=oriented, isodepth=iso, iso_anchor=fi.iso_anchor, zt=fi.zt, orient_ref=ref, unit_order=np.array(fi.unit_order))
            np.savez_compressed(os.path.join(rdir, "seed_pools.npz"), seeds=np.array([0]), raw=raw[:, None], oriented=oriented[:, None], rank=iso[:, None], criterion=np.array([0.5]), flipped=np.array([True]), selected_index=np.int64(0))
            pd.DataFrame(dict(seed=[0], criterion=[0.5])).to_csv(os.path.join(rdir, "seeds.csv"), index=False)
            sel = dict(seed=0, criterion=0.5, n_candidates=1, n_tied=1, flipped=True, orientation_rho=0.9, constant=False, record_dir="fits/x", final_state_md5="0", orientation_rule="one whole-dataset flip when Spearman(axis, 'Suprabasal' fraction) > 0 (reference at the low end)")
            U.jdump(sel, os.path.join(rdir, "selection.json"))
            U.jdump(dict(structure=dict(encoder=[6, 6], decoder=[3]), tuned=False, selected=sel, n_fits_trained_now=1, n_fits_reused=0, versions=dict(algorithm=U.LEGACY_ALGORITHM_VERSIONS[0], cospacefold="0.1.0", torch="x"), device="cpu", benchmark_grade=False,
                         config={}, unit_order=fi.unit_order, ref_celltype="Suprabasal", ref_high=False, n_spots=N, n_units=2, n_features=4, mode="final"), os.path.join(rdir, "result.json"))
            U.jdump(dict(files={f: U.sha256_file(os.path.join(rdir, f)) for f in cf.CoSpaceFold.RESULT_FILES}), os.path.join(rdir, "RESULT_MANIFEST.json")); U.jdump(dict(default=dict(results_dir=os.path.relpath(rdir, wd))), os.path.join(wd, "RESULT.json"))
            U.jdump(dict(mode="final", unit_order=fi.unit_order, ref_celltype="Suprabasal", ref_high=False, device="cpu", algorithm_version=U.LEGACY_ALGORITHM_VERSIONS[0], versions=dict(torch="x"), code_identity_md5="old"), os.path.join(wd, "manifest.json"))
            before = {f: U.sha256_file(os.path.join(rdir, f)) for f in os.listdir(rdir)}
            with self.assertWarns(cf.LegacyOrientationWarning): run = cf.load_run(wd, verbose=False)
            self.assertTrue(np.array_equal(run.isodepth.values, iso) and np.array_equal(run.depth_oriented.values, oriented) and np.array_equal(run.depth_raw.values, raw))     # as stored: never re-oriented
            self.assertTrue(np.array_equal(run.result["orient_ref"], ref)); self.assertTrue(run.info["legacy_result"]); self.assertEqual(run.info["ref_celltype"], "Suprabasal"); self.assertTrue(run.summary()["flipped"])
            self.assertEqual(before, {f: U.sha256_file(os.path.join(rdir, f)) for f in os.listdir(rdir)})                              # loading writes nothing
            with self.assertRaises(cf.CacheMismatchError) as cm: quiet(cf.CoSpaceFold, fi, workdir=wd, device="cpu", allow_reduced_budget=True, verbose=False, seeds=[0], warmup_updates=2, joint_updates=2, encoder=[6, 6], decoder=[3]).fit()
            self.assertIn("algorithm_version", str(cm.exception))
            wd2 = os.path.join(tmp, "wd02"); r2 = cf.CoSpaceFold(fi, workdir=wd2, device="cpu", allow_reduced_budget=True, verbose=False, seeds=[0], warmup_updates=2, joint_updates=2, encoder=[6, 6], decoder=[3], n_cpu_workers=1, n_gpu_workers=1).fit()
            sp = r2._sd_spec(r2.final_input, [6, 6], [3], "full", None, 0); self.assertEqual(R.lifecycle_states(wd2, [sp])[sp["task"]][0], "done"); mp = os.path.join(sp["record_dir"], "run_meta.json"); m = U.jload(mp)
            m["algorithm_version"] = U.LEGACY_ALGORITHM_VERSIONS[0]; U.jdump(m, mp); ok, why = R.verify_record(sp)                    # a fit record of the old algorithm never verifies
            self.assertFalse(ok); self.assertTrue(any("algorithm version" in x for x in why)); self.assertNotEqual(R.lifecycle_states(wd2, [sp])[sp["task"]][0], "done")
        finally: shutil.rmtree(tmp, ignore_errors=True)

    def test_9_end_to_end_upstream(self):
        tmp = tempfile.mkdtemp(prefix="cospacefold_e2e_")
        try:
            rs = np.random.RandomState(0); N = 60; unit = np.array(["a"] * 30 + ["b"] * 30); xy = rs.uniform(0, 100, (N, 2)); depth = xy[:, 1] / 100; depth[unit == "b"] = 1 - depth[unit == "b"]   # unit b runs the other way
            ctfrac = np.column_stack([1 - depth, depth, np.full(N, 0.5)]); ctfrac /= ctfrac.sum(1, keepdims=True); genePC = np.column_stack([depth + 0.05 * rs.normal(size=N), rs.normal(size=N), rs.normal(size=N)])
            pf = PreparedFeatures(genePC=genePC, cellPC=rs.normal(size=(N, 3)), ctfrac=ctfrac, ctnames=["top", "bottom", "flat"], xy=xy, unit=unit, bc=[f"S|b{i}" for i in range(N)])
            opts = dict(seeds=[0, 1], warmup_updates=4, joint_updates=4, encoder=[6, 6], decoder=[3], rough_updates=15, rough_seeds=[0], n_gene_pc=2, n_cell_pc=2, mi_perm=2, mi_dfloor=0.0, mi_vote_frac=0.5, mi_procs=1, n_cpu_workers=2, n_gpu_workers=1)
            wd = os.path.join(tmp, "wd"); run = quiet(cf.CoSpaceFold, pf, workdir=wd, device="cpu", allow_reduced_budget=True, verbose=False, **opts); fi = quiet(run.prepare)
            self.assertIsNone(fi.legacy_orientation); up = U.jload(os.path.join(wd, "upstream", "upstream.json")); an = np.load(os.path.join(wd, "upstream", "anchor.npz"), allow_pickle=True)
            self.assertEqual(up["anchor"]["method"], align.METHOD); self.assertIn("lambda2_over_lambda1", up["anchor"]["diagnostics"]); self.assertNotIn("corr_ref", json.dumps(up)); self.assertFalse(any(k.endswith("__ref") for k in np.load(os.path.join(wd, "upstream", "rough_inputs.npz")).files))
            units = [str(u) for u in an["units"]]; d = np.empty(N)
            for k, u in enumerate(units): m = np.where(unit == u)[0]; d[m] = an["alpha"][k] + an["beta"][k] * an["z_unit_standardised"][m]
            self.assertTrue(np.array_equal(d, an["d"])); self.assertTrue(np.array_equal(an["iso_anchor"], fi.iso_anchor)); self.assertTrue(np.array_equal(an["zt"], fi.zt))
            sz = np.load(os.path.join(wd, "upstream", "selection.npz"), allow_pickle=True)
            for u in units:                                                                                                          # the MI test saw the plain rank of the selected rough axis (no flip)
                seed = up["units"][u]["selected_seed"]; z_raw = np.load(os.path.join(R.record_dir_rough(wd, u, seed), "result.npz"))["z_raw"]; self.assertTrue(np.array_equal(sz[f"z_{u}"], U.uni(z_raw)))
            r = quiet(run.fit); self.assertFalse(r.info["legacy_result"]); self.assertEqual(r.selected["orientation_rule"], orient.RULE); self.assertEqual(r.selected["flipped"], bool(r.selected["orientation_rho"] < 0))
            rj = U.jload(os.path.join(r._results_dir, "result.json")); self.assertEqual(rj["algorithm_version"], cf.ALGORITHM_VERSION); self.assertNotIn("ref_celltype", rj)
        finally: shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__": unittest.main()

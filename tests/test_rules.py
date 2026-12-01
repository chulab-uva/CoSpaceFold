"""Pure-function rules: defaults, guards (including the explicit refusal of the 0.1 reference keywords), network construction / two-phase training, folds, CV scoring and staged
decisions, orientation to the run's anchor, rank ties, seed selection, input validation, the spectral alignment's interface.
Runs with `python -m pytest tests` or `python -m unittest discover tests`. The small training budgets used here are NOT benchmark settings (they are test budgets)."""
import os, sys, unittest, warnings, tempfile
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cospacefold as cf
from cospacefold import tuning, network, orient, select, align, rough
from cospacefold.pipeline import S1_DEFAULTS, pick_min_seed
from cospacefold.inputs import FinalInput, PreparedFeatures


def tiny_final_input(N=60, nU=2, P=4, seed=0):
    rs = np.random.RandomState(seed); unit = np.array([f"U{i % nU}" for i in range(N)]); units = [f"U{i}" for i in range(nU)]; xy = rs.uniform(0, 100, (N, 2)); co, Bm, _, _ = align.unit_coords(xy, unit, units)
    zt = ((rs.uniform(-1, 1, N)) - 0).astype(np.float32); zt = ((zt - zt.mean()) / zt.std()).astype(np.float32); A = (np.outer(zt, rs.uniform(-1, 1, P)) + 0.1 * rs.normal(size=(N, P))).astype(np.float32)
    return FinalInput(A=A, zt=zt, co=co, Bm=Bm, bc=np.array([f"S|b{i}" for i in range(N)]), unit=unit, unit_order=units, xy=xy, feature_names=[f"f{i}" for i in range(P)], iso_anchor=cf.pipeline.uni(zt))


class Defaults(unittest.TestCase):
    def test_s1_defaults(self):
        self.assertEqual(S1_DEFAULTS["encoder"], [64, 64, 64]); self.assertEqual(S1_DEFAULTS["decoder"], [20, 20]); self.assertEqual(S1_DEFAULTS["seeds"], list(range(30)))
        self.assertEqual((S1_DEFAULTS["warmup_updates"], S1_DEFAULTS["joint_updates"], S1_DEFAULTS["lr"]), (3000, 6000, 0.001)); self.assertEqual((S1_DEFAULTS["rough_updates"], S1_DEFAULTS["rough_seeds"], S1_DEFAULTS["rough_S_hidden"], S1_DEFAULTS["rough_A_hidden"]), (10000, [0, 1, 2], [20, 20], [10]))
        self.assertEqual((S1_DEFAULTS["mi_perm"], S1_DEFAULTS["mi_dfloor"], S1_DEFAULTS["mi_vote_frac"]), (150, 0.10, 0.95)); self.assertNotIn("als_iters", S1_DEFAULTS); self.assertEqual((S1_DEFAULTS["cv_folds"], S1_DEFAULTS["cv_seeds"]), (5, [0, 1, 2]))
        self.assertEqual(len(S1_DEFAULTS["encoders"]), 20); self.assertEqual(len(S1_DEFAULTS["decoders"]), 15); self.assertEqual(S1_DEFAULTS["decoders"][0], []); self.assertTrue(all(len(e) <= 3 for e in S1_DEFAULTS["encoders"]))
        import inspect; self.assertIs(inspect.signature(cf.CoSpaceFold.fit).parameters["tune"].default, False)      # fit() never tunes unless asked

    def test_warmup_cannot_be_disabled(self):
        fi = tiny_final_input()
        with tempfile.TemporaryDirectory() as d:
            for bad in (0, -5):
                with self.assertRaises(ValueError): cf.CoSpaceFold(fi, workdir=d, device="cpu", allow_reduced_budget=True, warmup_updates=bad, seeds=[0])
        with self.assertRaises(ValueError): network.train_two_phase(fi.co, fi.Bm, fi.A, fi.zt, nU=2, seed=0, enc=[4], dec=[], updates_a=0, updates_b=3, lr=1e-3, device="cpu")

    def test_reduced_budget_needs_flag_and_is_marked(self):
        fi = tiny_final_input()
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError): cf.CoSpaceFold(fi, workdir=d, device="cpu", seeds=[0, 1])
            with self.assertRaises(ValueError): cf.CoSpaceFold(fi, workdir=d, device="cpu", warmup_updates=10)
            r = cf.CoSpaceFold(fi, workdir=d, device="cpu", allow_reduced_budget=True, seeds=[0, 1]); self.assertFalse(r.benchmark_grade)
            r = cf.CoSpaceFold(fi, workdir=d, device="cpu"); self.assertTrue(r.benchmark_grade); self.assertEqual(r.cfg["seeds"], list(range(30)))

    def test_bad_options(self):
        fi = tiny_final_input()
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(TypeError): cf.CoSpaceFold(fi, workdir=d, device="cpu", nonsense=1)
            with self.assertRaises(ValueError): cf.CoSpaceFold(fi, workdir=d, device="cpu", unit_order=["U1", "U0", "U2"])
            for removed in (dict(ref_celltype="Suprabasal"), dict(ref_celltype=None), dict(ref_high=True), dict(als_iters=400)):          # 0.1 keywords: refused explicitly, never ignored
                with self.assertRaises(TypeError) as cm: cf.CoSpaceFold(fi, workdir=d, device="cpu", **removed)
                self.assertIn("removed in cospacefold 0.2.0", str(cm.exception))
            pf = PreparedFeatures(genePC=np.random.RandomState(0).normal(size=(10, 3)), cellPC=np.zeros((10, 3)), ctfrac=np.full((10, 3), 1 / 3), ctnames=["a", "b", "c"], xy=np.random.RandomState(1).uniform(size=(10, 2)), unit=["u"] * 10, bc=[f"b{i}" for i in range(10)])
            r = cf.CoSpaceFold(pf, workdir=os.path.join(d, "pf"), device="cpu"); self.assertNotIn("ref_celltype", r._manifest); self.assertFalse(hasattr(r, "ref"))      # no cell type named 'Suprabasal' (or any reference) is needed


class Network(unittest.TestCase):
    def test_structure_and_param_count(self):
        m = network.make_model(3, 7, [8, 4], [5]); keys = list(m.state_dict()); self.assertTrue(keys[0].startswith("enc.") and keys[-1].startswith("dec."))
        self.assertEqual(sum(p.numel() for p in m.parameters()), network.n_params(3, 7, [8, 4], [5])[0]); self.assertEqual(len(network.make_model(3, 7, [8], []).dec), 1)   # empty decoder = one Linear
        with self.assertRaises(ValueError): network.make_model(3, 7, [], [5])

    def test_one_adam_across_phases_and_determinism(self):
        import torch
        fi = tiny_final_input(); made = []; orig = torch.optim.Adam.__init__
        def spy(self_, *a, **k): made.append(1); orig(self_, *a, **k)
        torch.optim.Adam.__init__ = spy
        try: r1 = network.train_two_phase(fi.co, fi.Bm, fi.A, fi.zt, nU=2, seed=3, enc=[6], dec=[4], updates_a=4, updates_b=5, lr=1e-3, device="cpu")
        finally: torch.optim.Adam.__init__ = orig
        self.assertEqual(len(made), 1); self.assertTrue(r1["single_optimizer"]); self.assertEqual(r1["n_optimizer_steps"], 9); self.assertGreater(r1["optimizer_state_entries_after"], 0); self.assertEqual(r1["optimizer_before_training"]["n_state_entries"], 0)
        r2 = network.train_two_phase(fi.co, fi.Bm, fi.A, fi.zt, nU=2, seed=3, enc=[6], dec=[4], updates_a=4, updates_b=5, lr=1e-3, device="cpu")
        self.assertTrue(all(torch.equal(r1["model_cpu"].state_dict()[k], r2["model_cpu"].state_dict()[k]) for k in r1["model_cpu"].state_dict())); self.assertTrue(np.array_equal(r1["lossA"], r2["lossA"]) and np.array_equal(r1["lossB"], r2["lossB"]))
        torch.manual_seed(3); fresh = network.make_model(2, 4, [6], [4]).state_dict(); self.assertTrue(all(torch.equal(fresh[k], r1["init_state"][k]) for k in fresh))      # initial weights = manual_seed(seed) -> encoder, then decoder
        r3 = network.train_two_phase(fi.co, fi.Bm, fi.A, fi.zt, nU=2, seed=4, enc=[6], dec=[4], updates_a=4, updates_b=5, lr=1e-3, device="cpu"); self.assertFalse(torch.equal(r3["init_state"]["enc.0.weight"], r1["init_state"]["enc.0.weight"]))

    def test_rough_fit_counts_updates(self):
        rs = np.random.RandomState(0); xy = rs.uniform(0, 50, (40, 2)); feat = rs.normal(size=(40, 3)).astype(np.float32)
        r = rough.fit_rough_unit(xy, feat, seed=1, epochs=7, S_hidden_list=[5], A_hidden_list=[3]); self.assertEqual(r["n_optimizer_steps"], 7); self.assertEqual(len(r["loss_list"]), 7); self.assertTrue(r["eligible"]); self.assertEqual(r["grad_xy"].shape, (40, 2))
        r2 = rough.fit_rough_unit(xy, feat, seed=1, epochs=7, S_hidden_list=[5], A_hidden_list=[3]); self.assertTrue(np.array_equal(r["z_raw"], r2["z_raw"]))


class Tuning(unittest.TestCase):
    def test_folds_rule(self):
        bc = np.array([f"b{i:02d}" for i in range(12)])[::-1]; unit = np.array(["A"] * 7 + ["B"] * 5); fold = tuning.make_folds(bc, unit, ["A", "B"], n_folds=3, seed=0)
        rs = np.random.RandomState(0); exp = np.full(12, -1)
        for u in ["A", "B"]:
            idx = np.where(unit == u)[0]; idx = idx[np.argsort(bc[idx])]; perm = idx[rs.permutation(len(idx))]
            for f, ch in enumerate(np.array_split(perm, 3)): exp[ch] = f
        self.assertTrue(np.array_equal(fold, exp)); tuning.check_folds(fold, unit, ["A", "B"], 3)
        with self.assertRaises(ValueError): tuning.check_folds(tuning.make_folds(bc[:9], unit[:9], ["A", "B"], n_folds=3), unit[:9], ["A", "B"], 3)     # unit B has 2 spots -> one fold without validation rows
        with self.assertRaises(ValueError): tuning.make_folds(bc, unit, ["A"], 3)

    def test_score_and_ties(self):
        v = {(0, 0): 1.0, (0, 1): 3.0, (1, 0): 2.0, (1, 1): 2.0}; self.assertEqual(tuning.combo_score(v, seeds=[0, 1], n_folds=2), 2.0)
        self.assertEqual(tuning.combo_score({**v, (1, 1): None}, seeds=[0, 1], n_folds=2), float("inf")); self.assertEqual(tuning.combo_score({**v, (1, 1): float("nan")}, seeds=[0, 1], n_folds=2), float("inf"))
        k1 = tuning.rank_key(1.0, [20, 20], [20, 20], 3, 10); k2 = tuning.rank_key(1.0, [64, 64, 64], [20, 20], 3, 10); self.assertLess(k1, k2)      # equal score: fewer parameters first
        self.assertLess(tuning.rank_key(1.0, [32], [3], 3, 10), tuning.rank_key(1.0, [32], [5], 3, 10)); self.assertLess(tuning.rank_key(0.5, [512, 512, 512], [40, 40, 40], 3, 10), k1)

    def test_staged_scan_known_answer(self):
        enc = [[8], [16], [8, 8]]; dec = [[], [4], [6, 6]]; nU, P = 2, 5; fixed_dec = [6, 6]
        def score(e, d): return {(8,): 2.0, (16,): 1.0, (8, 8): 1.5}[tuple(e)] + {(): 0.5, (4,): 0.0, (6, 6): 0.2}[tuple(d)]
        asked = []
        def get_values(e, d): return {(s, f): score(e, d) for s in [0] for f in range(2)}
        res = tuning.run_scan(get_values, lambda c: asked.append(list(c)), nU, P, enc, dec, [8, 8], fixed_dec, seeds=[0], n_folds=2)
        self.assertEqual(res["stages"]["A"]["selected_encoder"], [16]); self.assertEqual(res["stages"]["B"]["selected_decoder"], [4]); self.assertTrue(res["stages"]["C"]["needed"]); self.assertEqual([c["encoder"] for c in res["stages"]["C"]["combos"]], [[8, 8], [8]])
        self.assertEqual(res["locked"], ([16], [4])); self.assertEqual(res["stages"]["D"]["n_structures_tested"], 3 + 2 + 2); self.assertEqual(asked[0], [(e, fixed_dec) for e in enc]); self.assertEqual(res["stages"]["D"]["fixed_structure_rank"], 5)
        def get_values2(e, d): return {(s, f): (score(e, d) if tuple(d) != (4,) else None) for s in [0] for f in range(2)}      # decoder [4] never finishes -> listed, never selected
        res2 = tuning.run_scan(get_values2, lambda c: None, nU, P, enc, dec, [8, 8], fixed_dec, seeds=[0], n_folds=2); tabB = res2["stages"]["B"]["table"]
        self.assertEqual(res2["stages"]["B"]["selected_decoder"], [6, 6]); self.assertEqual([r["cv_score_finite"] for r in tabB if r["decoder"] == [4]], [False]); self.assertEqual(res2["stages"]["B"]["n_non_finite"], 1); self.assertFalse(res2["stages"]["C"]["needed"])
        with self.assertRaises(RuntimeError): tuning.run_scan(lambda e, d: {(0, 0): None, (0, 1): None}, lambda c: None, nU, P, enc, dec, [8, 8], fixed_dec, seeds=[0], n_folds=2)


class OrientRank(unittest.TestCase):
    def test_rank_ties(self):
        self.assertTrue(np.allclose(orient.grank([1, 1, 2]), [0.25, 0.25, 1.0])); self.assertTrue(np.allclose(orient.grank([5, 5, 5]), [0.5, 0.5, 0.5]))

    def test_orientation_to_the_anchor(self):
        v = np.arange(10.0); anchor = np.arange(10.0)
        o, rho, fl, c, und = orient.orient_to_anchor(v, anchor); self.assertTrue(not fl and np.array_equal(o, v) and rho > 0 and not c and not und)
        o, rho, fl, c, und = orient.orient_to_anchor(-v, anchor); self.assertTrue(fl and np.array_equal(o, v) and rho < 0)                  # one whole-dataset flip towards the anchor
        with self.assertRaises(ValueError): orient.orient_to_anchor(v, np.ones(10))
        with self.assertRaises(ValueError): orient.orient_to_anchor(v, anchor[:5])
        with self.assertRaises(ValueError): orient.orient_to_anchor(v, np.r_[anchor[:9], np.nan])
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always"); o, rho, fl, c, und = orient.orient_to_anchor(np.ones(10), anchor); self.assertTrue(c and und and fl is False and np.isnan(rho) and len(w) == 1)
        sym = np.array([1.0, -1.0, -1.0, 1.0]); anc = np.array([0.0, 1.0, 2.0, 3.0])                                                         # Spearman exactly 0: kept, reported as undetermined
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always"); o, rho, fl, c, und = orient.orient_to_anchor(sym, anc); self.assertTrue(und and not fl and rho == 0 and np.array_equal(o, sym) and len(w) == 1)
        self.assertFalse(hasattr(select, "orient_rank")); r = select.rank_axis(np.array([3, 1, 2], np.float32)); self.assertEqual(r.dtype, np.float32); self.assertTrue(np.array_equal(r, np.array([1.0, 0.0, 0.5], np.float32)))

    def test_seed_selection_rule(self):
        self.assertEqual(pick_min_seed({3: 0.5, 1: 0.5, 2: 0.7}), (1, 0.5, 2)); self.assertEqual(pick_min_seed({0: float("nan"), 4: 0.9}), (4, 0.9, 1))
        with self.assertRaises(cf.CoSpaceFoldError): pick_min_seed({0: None, 1: float("inf")})
        rows = [dict(seed=0, criterion=0.3, eligible=False), dict(seed=1, criterion=0.4, eligible=True), dict(seed=2, criterion=0.4, eligible=True)]; self.assertEqual(select.best_seed(rows, [0, 1, 2]), (1, 0.4, 2))
        with self.assertRaises(ValueError): select.best_seed(rows[:1], [0])


class Inputs(unittest.TestCase):
    def test_final_input_validation(self):
        fi = tiny_final_input(); d = dict(A=fi.A, zt=fi.zt, co=fi.co, Bm=fi.Bm, bc=fi.bc, unit=fi.unit, unit_order=fi.unit_order)
        with self.assertRaises(ValueError): FinalInput(**dict(d, unit=np.roll(fi.unit, 1)))                       # unit labels no longer match the one-hot rows
        with self.assertRaises(ValueError): FinalInput(**dict(d, bc=np.array(["S|b0"] * len(fi.bc))))              # duplicate barcodes
        with self.assertRaises(ValueError): FinalInput(**dict(d, A=fi.A.astype(np.float64)))                      # dtype must be float32
        with self.assertRaises(ValueError): FinalInput(**dict(d, unit_order=["U0"]))                             # a label outside unit_order
        with self.assertRaises(ValueError): FinalInput(**dict(d, bc=fi.bc[:-1]))                                 # row mismatch
        for k, v in (("orient_ref", np.zeros(len(fi.bc))), ("ref_celltype", "Suprabasal"), ("ref_high", False)):
            with self.assertRaises(TypeError): FinalInput(**dict(d, **{k: v}))                                   # the 0.1 orientation fields are not accepted by the 0.2 constructor
        with tempfile.TemporaryDirectory() as t:
            p = fi.to_npz(os.path.join(t, "fi.npz")); g = FinalInput.from_npz(p); self.assertEqual(g.fingerprint(), fi.fingerprint()); self.assertIsNone(g.legacy_orientation)
            with self.assertRaises(TypeError): FinalInput.from_npz(p, ref_celltype="Suprabasal")
        perm = np.random.RandomState(0).permutation(len(fi.bc)); g = FinalInput(**{k: (v[perm] if isinstance(v, np.ndarray) and len(v) == len(fi.bc) else v) for k, v in d.items()}); self.assertNotEqual(g.fingerprint(), fi.fingerprint())   # another row order is another input

    def test_prepared_features_and_spatial_data(self):
        rs = np.random.RandomState(0)
        with self.assertRaises(ValueError): PreparedFeatures(genePC=rs.normal(size=(10, 3)), cellPC=np.zeros((9, 3)), ctfrac=np.full((10, 3), 1 / 3), ctnames=["a", "b", "c"], xy=rs.uniform(size=(10, 2)), unit=["u"] * 10, bc=[f"b{i}" for i in range(10)])
        with self.assertRaises(ValueError): PreparedFeatures(genePC=rs.normal(size=(10, 3)), cellPC=np.zeros((10, 3)), ctfrac=np.full((10, 3), 1 / 3), ctnames=["a", "b", "c"], xy=rs.uniform(size=(10, 2)), unit=["u"] * 10, bc=["b"] * 10)
        counts = rs.poisson(2, (10, 5)).astype(np.float32); theta = pd.DataFrame(np.full((10, 2), 0.5), index=[f"S|b{i}" for i in range(10)], columns=["x", "y"])
        sd = cf.SpatialData(counts=counts, genes=[f"g{i}" for i in range(5)], xy=rs.uniform(size=(10, 2)), unit=["S_1"] * 5 + ["S_2"] * 5, slide=["S"] * 10, barcode=[f"S|b{i}" for i in range(10)], theta=theta); self.assertEqual(sd.units, ["S_1", "S_2"])
        with self.assertRaises(ValueError): cf.SpatialData(counts=counts, genes=[f"g{i}" for i in range(5)], xy=rs.uniform(size=(10, 2)), unit=["S_1"] * 10, slide=["S"] * 10, barcode=[f"S|b{i}" for i in range(10)], theta=theta.iloc[::-1])
        with self.assertRaises(ValueError): sd.select_units(["S_9"])
        self.assertEqual(sd.select_units(["S_2"]).n_spots, 5)


class SelectAlign(unittest.TestCase):
    def test_lateral_targets_coords_als(self):
        rs = np.random.RandomState(0); xy = rs.uniform(0, 10, (30, 2)); w = select.lateral_w(xy, rs.normal(size=(30, 2))); self.assertAlmostEqual(w.min(), 0); self.assertAlmostEqual(w.max(), 1)
        genePC = rs.normal(size=(30, 3)); ctfrac = rs.dirichlet([1, 1, 1], 30); A, Fm, names = select.build_targets(genePC, ctfrac, ["a", "b", "c"], ["PC2", "PC0"], ["c"]); self.assertEqual(A.dtype, np.float32); self.assertEqual(names, ["genePC2", "genePC0", "ctfrac::c"]); self.assertEqual(Fm.shape, (30, 3))
        unit = np.array(["u0"] * 15 + ["u1"] * 15); co, Bm, ctr, scl = align.unit_coords(xy, unit, ["u0", "u1"]); self.assertEqual((co.dtype, Bm.dtype), (np.float32, np.float32)); self.assertTrue(np.array_equal(Bm.sum(1), np.ones(30))); self.assertAlmostEqual(float(np.sqrt((co[:15] ** 2).sum(1).mean())), 1.0, places=5)
        z = select.unit_standardise({"u0": rs.normal(size=15), "u1": rs.normal(size=15)}, unit, ["u0", "u1"])
        al = align.spectral_align(Fm, z, unit, ["u0", "u1"], feature_names=names); self.assertEqual(al["zt"].dtype, np.float32); self.assertTrue(np.array_equal(al["iso"], cf.pipeline.uni(al["d"])))
        self.assertGreater(al["b"][al["diagnostics"]["sign_feature_index"]], 0); self.assertEqual(al["diagnostics"]["sign_feature_name"], names[al["diagnostics"]["sign_feature_index"]])
        iso_l, *_ = align.legacy_als_align(Fm, z, unit, ["u0", "u1"], None, ref_low=None, iters=400); self.assertTrue(np.array_equal(iso_l, al["iso"]) or np.allclose(iso_l, 1 - al["iso"]))   # the 0.1 iteration reaches the same axis here (well-separated case, generic start)
        with self.assertRaises(cf.CoSpaceFoldError): align.als_align(Fm, z, unit, ["u0", "u1"], None)                                                                                           # the old name refuses, pointing to legacy_als_align

    def test_mi_select_thresholds(self):
        rs = np.random.RandomState(0); N = 40; z = rs.uniform(size=N); fv = np.column_stack([z + 0.01 * rs.normal(size=N), rs.normal(size=N)]); unit = np.array(["a"] * 20 + ["b"] * 20)
        Z = {"a": z[:20], "b": z[20:]}; W = {"a": rs.uniform(size=20), "b": rs.uniform(size=20)}; out = select.mi_select(fv, ["PC0", "ct"], unit, ["a", "b"], Z, W, perm=3, dfloor=0.0, vote_frac=0.95, procs=1)
        self.assertEqual(int(out["thr"]), 1); self.assertEqual(out["MIz"].shape, (2, 2)); self.assertIn("PC0", list(out["selPC"]))


if __name__ == "__main__": unittest.main()

"""cospacefold 0.2.1: the optional post-fit output orientation run.orient_output. Synthetic data and TEST budgets only (not benchmark settings); CPU workers.
 rule        both signs, no flip, ties / rank reflection, zero / constant references and axes (undetermined, warned, never reversed), reference_high must be bool
 alignment   barcode permutation accepted; missing / extra / duplicate / non-string barcodes, non-numeric and non-finite values rejected (nothing masked)
 immutability the run's arrays, metadata, fingerprints, the warm-up anchor, the work-directory files and the caller's inputs are unchanged; the view shares no memory
 use         repeated calls do not accumulate flips; loaded runs (Series; named only after attach), PreparedFeatures and FinalInput sources; export + sidecar roundtrip, no overwrite
 strict JSON an undefined rho (constant reference / constant axis) is null in the sidecar, NaN in memory; any other non-finite value raises and leaves no file"""
import os, sys, json, copy, types, shutil, hashlib, tempfile, unittest, warnings
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cospacefold as cf
from cospacefold import output as O, orient
from cospacefold.inputs import PreparedFeatures
from test_rules import tiny_final_input

SMALL = dict(seeds=[0, 1, 2], warmup_updates=6, joint_updates=6, n_gpu_workers=2, n_cpu_workers=3, mi_procs=1, encoder=[6, 6], decoder=[3])


def tree(d):
    out = {}
    for dp, _, fs in os.walk(d):
        for f in fs: p = os.path.join(dp, f); out[os.path.relpath(p, d)] = hashlib.sha256(rb(p)).hexdigest()
    return out


def rb(p):
    with open(p, "rb") as f: return f.read()


def jl(p):
    with open(p, encoding="utf-8") as f: return json.load(f)


def strict_json(p):
    """json.load that rejects the non-standard constants NaN / Infinity / -Infinity."""
    def bad(c): raise ValueError(f"non-standard JSON constant {c}")
    with open(p, encoding="utf-8") as f: return json.load(f, parse_constant=bad)


def quiet(f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); return f(*a, **k)


class Rule(unittest.TestCase):
    """The decision and the reversal as pure functions."""
    def setUp(self):
        rs = np.random.RandomState(0); self.dor = rs.normal(size=50); self.iso = orient.grank(self.dor); self.pos = self.iso + 0.05 * rs.normal(size=50)

    def test_both_signs_and_no_flip(self):
        for ref, rho_sign in ((self.pos, 1), (-self.pos, -1)):
            for high in (True, False):
                d = O.orientation_decision(self.iso, ref, high); self.assertEqual(np.sign(d["rho_before"]), rho_sign); self.assertFalse(d["undetermined"])
                self.assertEqual(d["flipped"], (rho_sign == 1) != high); self.assertEqual(d["desired_sign"], 1 if high else -1)
                iso, dor = O.apply_orientation(self.iso, self.dor, d["flipped"])
                if d["flipped"]: self.assertTrue(np.array_equal(iso, 1.0 - self.iso) and np.array_equal(dor, -self.dor))
                else: self.assertTrue(np.array_equal(iso, self.iso) and np.array_equal(dor, self.dor))
                self.assertEqual(np.sign(spearmanr(iso, ref)[0]), d["desired_sign"])

    def test_ties_and_rank_reflection(self):
        dor = np.round(self.dor * 2) / 2; iso = orient.grank(dor); self.assertLess(len(np.unique(iso)), len(iso))          # tie groups present
        iso_f, dor_f = O.apply_orientation(iso, dor, True); self.assertTrue(np.array_equal(iso_f, 1.0 - iso))
        self.assertTrue(np.array_equal(rankdata(iso_f), rankdata(-dor)))                                               # 1 - rank map = rank map of the reversed depth, ties kept
        self.assertLess(np.abs(iso_f - orient.grank(dor_f)).max(), 1e-15)
        groups = lambda v: sorted(tuple(np.where(v == x)[0]) for x in np.unique(v)); self.assertEqual(groups(iso_f), groups(iso))

    def test_undetermined_cases(self):
        for ref, why in ((np.full(50, 0.3), "reference is constant"),):
            d = O.orientation_decision(self.iso, ref, True); self.assertTrue(d["undetermined"] and not d["flipped"] and np.isnan(d["rho_before"])); self.assertIn(why, d["undetermined_reason"])
        d = O.orientation_decision(np.full(50, 0.5), self.pos, False); self.assertTrue(d["undetermined"] and not d["flipped"]); self.assertIn("axis is constant", d["undetermined_reason"])
        d = O.orientation_decision(np.array([0, 1 / 3, 2 / 3, 1]), np.array([1.0, 0.0, 0.0, 1.0]), False); self.assertTrue(d["undetermined"] and not d["flipped"]); self.assertIn("zero", d["undetermined_reason"])

    def test_reference_high_must_be_bool(self):
        for bad in (0, 1, "False", None, 1.0):
            with self.assertRaises(TypeError): O.orientation_decision(self.iso, self.pos, bad)
        self.assertFalse(O.orientation_decision(self.iso, self.pos, np.bool_(True))["flipped"])


class OnARun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="cospacefold_orient_"); cls.fi = tiny_final_input(N=80, nU=2, P=4); cls.wd = os.path.join(cls.tmp, "wd")
        cls.run_ = cf.CoSpaceFold(cls.fi, workdir=cls.wd, device="cpu", allow_reduced_budget=True, verbose=False, **SMALL).fit()
        cls.bc = cls.run_.barcodes.copy(); cls.iso = cls.run_.isodepth.values.copy(); cls.N = len(cls.bc)
        rs = np.random.RandomState(1); cls.ref_pos = pd.Series(0.2 + 0.6 * cls.iso + 0.02 * rs.normal(size=cls.N), index=cls.bc, name="typeA")          # fraction-like, increasing with the default axis
    @classmethod
    def tearDownClass(cls): shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_both_signs_on_a_run(self):
        r = self.run_
        for ref, rho_pos in ((self.ref_pos, True), (1 - self.ref_pos, False)):
            for high in (True, False):
                o = r.orient_output(reference=ref, reference_high=high); m = o.metadata; flip = rho_pos != high
                self.assertEqual(o.flipped, flip); self.assertFalse(o.undetermined); self.assertEqual(m["desired_sign"], 1 if high else -1); self.assertEqual(m["rho_before"] > 0, rho_pos)
                self.assertEqual(np.sign(m["rho_after"]), m["desired_sign"]); self.assertAlmostEqual(m["rho_after"], -m["rho_before"] if flip else m["rho_before"], places=12)
                exp_iso = (1.0 - r.isodepth.values) if flip else r.isodepth.values; exp_dor = (-r.depth_oriented.values) if flip else r.depth_oriented.values
                self.assertTrue(np.array_equal(o.isodepth.values, exp_iso) and np.array_equal(o.depth_oriented.values, exp_dor) and np.array_equal(o.depth_raw.values, r.depth_raw.values))
                self.assertTrue(np.array_equal(o.isodepth.index.values, r.barcodes)); self.assertEqual(m["transform"].startswith("isodepth_out = 1 - isodepth_default"), flip)

    def test_barcode_reorder_and_invalid_alignment(self):
        r = self.run_; perm = np.random.RandomState(2).permutation(self.N); a = r.orient_output(reference=self.ref_pos, reference_high=False); b = r.orient_output(reference=self.ref_pos.iloc[perm], reference_high=False)
        self.assertTrue(np.array_equal(a.isodepth.values, b.isodepth.values) and np.array_equal(a.reference.values, b.reference.values)); self.assertEqual(a.metadata["reference"]["sha256"], b.metadata["reference"]["sha256"])
        bad = {"missing": self.ref_pos.iloc[1:], "not in the run": pd.concat([self.ref_pos, pd.Series([0.5], index=["S|extra"])]), "duplicate": pd.concat([self.ref_pos, self.ref_pos.iloc[:1]]),
               "non-string": pd.Series(self.ref_pos.values), "non-finite": self.ref_pos.where(np.arange(self.N) != 5, np.nan)}
        for why, s in bad.items():
            with self.assertRaises(ValueError) as cm: r.orient_output(reference=s, reference_high=True)
            self.assertIn(why, str(cm.exception), why)
        with self.assertRaises(ValueError): r.orient_output(reference=self.ref_pos.where(np.arange(self.N) != 7, np.inf), reference_high=True)
        for s in (self.ref_pos.values, list(self.ref_pos.values), self.ref_pos.to_dict(), pd.Series(["x"] * self.N, index=self.bc)):
            with self.assertRaises(TypeError): r.orient_output(reference=s, reference_high=True)

    def test_exactly_one_reference_and_boolean_direction(self):
        r = self.run_
        with self.assertRaises(TypeError): r.orient_output(reference_high=True)
        with self.assertRaises(TypeError): r.orient_output(reference_celltype="typeA", reference=self.ref_pos, reference_high=True)
        with self.assertRaises(TypeError): r.orient_output(reference=self.ref_pos)                                            # reference_high is required
        for bad in (0, 1, "False", None):
            with self.assertRaises(TypeError): r.orient_output(reference=self.ref_pos, reference_high=bad)

    def test_zero_and_constant_references(self):
        r = self.run_; self.assertEqual(len(np.unique(self.iso)), self.N)                                                   # the fixture axis has no ties
        rk = rankdata(self.iso); sym = pd.Series(np.abs(rk - (self.N + 1) / 2), index=self.bc, name="symmetric")            # Spearman exactly 0 by symmetry (up to rounding)
        for s, why in ((pd.Series(np.full(self.N, 0.25), index=self.bc, name="flat"), "constant"), (sym, "zero")):
            with self.assertWarns(cf.OrientationWarning): o = r.orient_output(reference=s, reference_high=True)
            self.assertTrue(o.undetermined and not o.flipped); self.assertIn(why, o.metadata["undetermined_reason"]); self.assertTrue(np.array_equal(o.isodepth.values, r.isodepth.values))

    def test_immutability_of_run_inputs_and_files(self):
        r = self.run_; before = dict(result={k: copy.deepcopy(v) for k, v in r.result.items()}, selected=copy.deepcopy(r.selected), info=copy.deepcopy(r.info), config=copy.deepcopy(r.config), manifest=copy.deepcopy(r._manifest),
                                     fingerprint=r.final_input.fingerprint(), identity=r.final_input.identity(), anchor=r.anchor.values.copy(), files=tree(self.wd))
        ref = self.ref_pos.copy(); ref_before = (ref.values.copy(), ref.index.values.copy(), ref.name)
        with tempfile.TemporaryDirectory() as t:
            o = r.orient_output(reference=ref, reference_high=False); o.to_csv(os.path.join(t, "o.csv")); o2 = r.orient_output(reference=ref, reference_high=True)
            s = o.isodepth; s.iloc[0] = -99.0; self.assertNotEqual(o.isodepth.iloc[0], -99.0)                               # accessors return copies
            for a in (o._iso, o._dor, o._raw, o._ref): self.assertFalse(a.flags.writeable); self.assertFalse(any(np.shares_memory(a, v) for v in r.result.values() if isinstance(v, np.ndarray)))
        for k, v in before["result"].items():
            same = np.array_equal(v, r.result[k]) if isinstance(v, np.ndarray) else (v == r.result[k]); self.assertTrue(same, k)
        self.assertEqual((before["selected"], before["info"], before["config"], before["manifest"]), (r.selected, r.info, r.config, r._manifest))
        self.assertEqual((before["fingerprint"], before["identity"]), (r.final_input.fingerprint(), r.final_input.identity())); self.assertTrue(np.array_equal(before["anchor"], r.anchor.values))
        self.assertEqual(before["files"], tree(self.wd))                                                                    # no file in the work directory created or changed
        self.assertTrue(np.array_equal(ref.values, ref_before[0]) and np.array_equal(ref.index.values, ref_before[1]) and ref.name == ref_before[2]); self.assertFalse(hasattr(r, "orientation"))

    def test_repeat_calls_do_not_accumulate(self):
        r = self.run_; o1 = r.orient_output(reference=self.ref_pos, reference_high=False); o2 = r.orient_output(reference=self.ref_pos, reference_high=False); o3 = r.orient_output(reference=self.ref_pos, reference_high=True)
        self.assertTrue(np.array_equal(o1.isodepth.values, o2.isodepth.values) and np.array_equal(o1.depth_oriented.values, o2.depth_oriented.values)); self.assertTrue(o1.flipped and o2.flipped and not o3.flipped)
        self.assertTrue(np.allclose(o1.isodepth.values + o3.isodepth.values, 1.0, atol=1e-15, rtol=0)); self.assertTrue(np.array_equal(o3.isodepth.values, r.isodepth.values))

    def test_export_roundtrip_and_no_overwrite(self):
        o = self.run_.orient_output(reference=self.ref_pos, reference_high=False)
        with tempfile.TemporaryDirectory() as t:
            p = os.path.join(t, "oriented_axis.csv"); df = o.to_csv(p); back = pd.read_csv(p, float_precision="round_trip"); side = jl(p + ".json")
            self.assertEqual(list(back.columns), ["barcode", "slide", "unit", "x", "y", "isodepth", "depth_oriented", "depth_raw", "reference_value"]); self.assertEqual(list(side["columns"]), list(back.columns))
            for c in ("isodepth", "depth_oriented", "depth_raw", "reference_value", "x", "y"): self.assertTrue(np.array_equal(back[c].values, df[c].values), c)
            self.assertTrue(np.array_equal(back.barcode.astype(str).values, o.isodepth.index.values)); self.assertEqual(side["csv_sha256"], hashlib.sha256(rb(p)).hexdigest())
            self.assertEqual(side["orientation"], json.loads(json.dumps(o.metadata))); self.assertTrue(side["orientation"]["flipped"]); self.assertIn("training target", side["orientation"]["anchor_note"])
            self.assertEqual(side["orientation"]["source_result"]["files_sha256"]["RESULT_MANIFEST.json"], hashlib.sha256(rb(os.path.join(self.run_._results_dir, "RESULT_MANIFEST.json"))).hexdigest())
            raw = rb(p)
            with self.assertRaises(FileExistsError): o.to_csv(p)
            self.assertEqual(rb(p), raw)
            o.to_csv(p, overwrite=True); self.assertEqual(rb(p), raw)

    def test_undefined_rho_is_null_in_strict_json_export(self):
        """A constant reference (on the fitted run; the reviewer's reproduction) and a constant axis (a stub result: a fitted network on this fixture never gives a constant
        axis) leave rho undefined: NaN in memory, null in a strict-JSON sidecar, undetermined_reason kept, the CSV correct and not reversed, no temporary file, no overwrite."""
        r = self.run_; bc = [f"S|b{i}" for i in range(9)]; iso_c = np.full(9, 0.5)
        stub = types.SimpleNamespace(result=dict(bc=np.array(bc), slide=np.array(["S"] * 9), unit=np.array(["u"] * 9), xy=np.arange(18, dtype=float).reshape(9, 2), isodepth=iso_c, depth_oriented=np.zeros(9),
                                                 depth_raw=np.linspace(-1, 1, 9)), _need=lambda: None, data=None, workdir=None, _results_dir=None, selected={}, info={}, structure=None, tuned=None)
        cases = (("reference is constant", lambda: r.orient_output(reference=pd.Series(np.ones(self.N), index=self.bc, name="flat"), reference_high=True), r.isodepth.values),
                 ("axis is constant", lambda: O.orient_view(stub, reference=pd.Series(np.linspace(0, 1, 9), index=bc, name="ramp"), reference_high=False), iso_c))
        for why, make, iso0 in cases:
            with self.assertWarns(cf.OrientationWarning): o = make()
            m = o.metadata; self.assertTrue(o.undetermined and not o.flipped and np.isnan(m["rho_before"]) and np.isnan(m["rho_after"])); self.assertIn(why, m["undetermined_reason"])
            with tempfile.TemporaryDirectory() as t:
                p = os.path.join(t, "oriented_axis.csv"); df = o.to_csv(p); side = strict_json(p + ".json")
                self.assertEqual(sorted(os.listdir(t)), ["oriented_axis.csv", "oriented_axis.csv.json"])
                s = side["orientation"]; self.assertIsNone(s["rho_before"]); self.assertIsNone(s["rho_after"]); self.assertEqual(s["undetermined_reason"], m["undetermined_reason"])
                self.assertEqual(s, json.loads(json.dumps(dict(m, rho_before=None, rho_after=None)))); self.assertTrue(s["undetermined"] and not s["flipped"]); self.assertIn("null", side["null_values"])
                back = pd.read_csv(p, float_precision="round_trip"); self.assertEqual(side["csv_sha256"], hashlib.sha256(rb(p)).hexdigest()); self.assertEqual(side["n_rows"], len(back))
                for c in ("isodepth", "depth_oriented", "depth_raw", "reference_value", "x", "y"): self.assertTrue(np.array_equal(back[c].values, df[c].values), c)
                self.assertTrue(np.array_equal(back.isodepth.values, iso0)); self.assertTrue(np.array_equal(back.barcode.astype(str).values, o.isodepth.index.values))
                raw = (rb(p), rb(p + ".json"))
                with self.assertRaises(FileExistsError): o.to_csv(p)
                self.assertEqual((rb(p), rb(p + ".json")), raw)

    def test_other_non_finite_metadata_fails_without_partial_files(self):
        """Only an undefined rho is written as null: a non-finite value anywhere else in the metadata (Python float, numpy float64 or float32) raises ValueError and leaves no file."""
        o = self.run_.orient_output(reference=self.ref_pos, reference_high=True); f = o.to_frame()
        for bad in (float("nan"), np.float64(np.inf), np.float32(np.nan)):
            v = cf.OrientedOutput(f.barcode, f.slide, f.unit, f[["x", "y"]].values, f.isodepth, f.depth_oriented, f.depth_raw, f.reference_value, dict(o.metadata, rho_zero_tolerance=bad))
            with tempfile.TemporaryDirectory() as t:
                with self.assertRaises(ValueError): v.to_csv(os.path.join(t, "o.csv"))
                self.assertEqual(os.listdir(t), [])

    def test_loaded_run_series_named_and_attach(self):
        lr = cf.load_run(self.wd, verbose=False); ref = self.ref_pos
        a = lr.orient_output(reference=ref, reference_high=False); b = self.run_.orient_output(reference=ref, reference_high=False)
        self.assertTrue(np.array_equal(a.isodepth.values, b.isodepth.values)); self.assertEqual(a.metadata["source_result"]["files_sha256"], b.metadata["source_result"]["files_sha256"])
        with self.assertRaises(cf.CoSpaceFoldError) as cm: lr.orient_output(reference_celltype="typeA", reference_high=False)
        self.assertIn("run.attach(", str(cm.exception)); self.assertIn("reference=pd.Series", str(cm.exception))
        theta = pd.DataFrame(dict(typeA=ref.values, typeB=1 - ref.values), index=self.bc); sd = cf.SpatialData(counts=np.zeros((self.N, 2), np.float32), genes=["g0", "g1"], xy=lr.result["xy"], unit=lr.result["unit"], slide=lr.result["slide"], barcode=self.bc, theta=theta)
        lr.attach(sd); c = lr.orient_output(reference_celltype="typeA", reference_high=False)
        self.assertTrue(np.array_equal(c.isodepth.values, a.isodepth.values)); self.assertEqual(c.metadata["reference"]["sha256"], a.metadata["reference"]["sha256"]); self.assertIn("SpatialData.theta", c.metadata["reference"]["source"])
        with self.assertRaises(ValueError): lr.orient_output(reference_celltype="Suprabasal", reference_high=False)          # not a column: the available names are listed

    def test_final_input_run_has_no_named_fractions(self):
        with self.assertRaises(cf.CoSpaceFoldError) as cm: self.run_.orient_output(reference_celltype="typeA", reference_high=True)
        self.assertIn("FinalInput", str(cm.exception))

    def test_constructor_points_to_orient_output(self):
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaises(TypeError) as cm: cf.CoSpaceFold(self.fi, workdir=t, device="cpu", ref_celltype="Suprabasal")
        self.assertIn("orient_output(reference_celltype=", str(cm.exception))


class PreparedFeaturesSource(unittest.TestCase):
    def test_named_reference_from_prepared_features(self):
        tmp = tempfile.mkdtemp(prefix="cospacefold_orient_pf_")
        try:
            rs = np.random.RandomState(0); N = 60; unit = np.array(["a"] * 30 + ["b"] * 30); xy = rs.uniform(0, 100, (N, 2)); depth = xy[:, 1] / 100; depth[unit == "b"] = 1 - depth[unit == "b"]
            ctfrac = np.column_stack([1 - depth, depth, np.full(N, 0.5)]); ctfrac /= ctfrac.sum(1, keepdims=True); genePC = np.column_stack([depth + 0.05 * rs.normal(size=N), rs.normal(size=N), rs.normal(size=N)])
            pf = PreparedFeatures(genePC=genePC, cellPC=rs.normal(size=(N, 3)), ctfrac=ctfrac, ctnames=["top", "bottom", "flat"], xy=xy, unit=unit, bc=[f"S|b{i}" for i in range(N)])
            opts = dict(seeds=[0, 1], warmup_updates=4, joint_updates=4, encoder=[6, 6], decoder=[3], rough_updates=15, rough_seeds=[0], n_gene_pc=2, n_cell_pc=2, mi_perm=2, mi_dfloor=0.0, mi_vote_frac=0.5, mi_procs=1, n_cpu_workers=2, n_gpu_workers=1)
            run = quiet(cf.CoSpaceFold(pf, workdir=os.path.join(tmp, "wd"), device="cpu", allow_reduced_budget=True, verbose=False, **opts).fit)
            for high in (True, False):
                a = run.orient_output(reference_celltype="top", reference_high=high); b = run.orient_output(reference=pd.Series(ctfrac[:, 0], index=pf.bc, name="top"), reference_high=high)
                self.assertTrue(np.array_equal(a.isodepth.values, b.isodepth.values)); self.assertIn("PreparedFeatures.ctfrac", a.metadata["reference"]["source"]); self.assertEqual(np.sign(a.metadata["rho_after"]), 1 if high else -1)
        finally: shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__": unittest.main()

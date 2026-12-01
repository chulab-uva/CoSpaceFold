"""Review items of 2026-10-06 (independent review of the first implementation), each with a targeted test through the public API or the record layer:
 1 required model files, 2 lifecycle-based reuse (nonzero / unknown exit, contradictory evidence fail closed), 3 a recorded success is never retrained automatically,
 4 symmetric PC dimensions, 5 complete cache identity (coordinates / labels / names), 6 cached upstream verified by file hashes + rough-record lifecycle; load_run verifies result files,
 7 unit labels are not path components, 8 code / dependency identity of caches with explicit lineage acceptance, 9 CUDA_VISIBLE_DEVICES respected, 10 default and tuned results of the same structure coexist.
TEST budgets only (not benchmark settings); CPU workers in subprocesses; every path stays inside a temporary directory."""
import os, sys, json, shutil, tempfile, unittest
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cospacefold as cf
from cospacefold import records as R, runner as RU
from cospacefold.inputs import PreparedFeatures, FinalInput
from test_rules import tiny_final_input

SMALL = dict(seeds=[0, 1], warmup_updates=4, joint_updates=4, cv_folds=2, cv_seeds=[0], encoders=[[6, 6]], decoders=[[3]], scan_decoder=[3], n_gpu_workers=2, n_cpu_workers=3, mi_procs=1, encoder=[6, 6], decoder=[3])


def _append(workdir, **ev):
    with open(R.life_path(workdir), "a") as f: f.write(json.dumps(dict(t_utc="x", **ev)) + "\n")


class Review(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="cospacefold_review_"); cls.fi = tiny_final_input(N=60, nU=2, P=4); cls.wd = os.path.join(cls.tmp, "wd")
        cls.base = cf.CoSpaceFold(cls.fi, workdir=cls.wd, device="cpu", allow_reduced_budget=True, verbose=False, **SMALL).fit(); cls.spec0 = cls.base._sd_spec(cls.fi, [6, 6], [3], "full", None, 0)
    @classmethod
    def tearDownClass(cls): shutil.rmtree(cls.tmp, ignore_errors=True)

    def _fresh_copy(self, name):
        d = os.path.join(self.tmp, name); shutil.copytree(self.wd, d); return d, cf.CoSpaceFold(self.fi, workdir=d, device="cpu", allow_reduced_budget=True, verbose=False, **SMALL)

    def test_1_required_files(self):
        sp = dict(self.spec0); d, run = self._fresh_copy("req"); sp["record_dir"] = R.record_dir_sd(d, [6, 6], [3], "full", None, 0); sp["workdir"] = d
        self.assertTrue(R.verify_record(sp)[0]); m = json.load(open(os.path.join(sp["record_dir"], "run_meta.json"))); m["files"] = {"unrelated.txt": "0"}; open(os.path.join(sp["record_dir"], "unrelated.txt"), "w").write("")
        json.dump(m, open(os.path.join(sp["record_dir"], "run_meta.json"), "w")); ok, rs = R.verify_record(sp); self.assertFalse(ok); self.assertTrue(any("required files not recorded" in r for r in rs))
        os.remove(os.path.join(sp["record_dir"], "final_state_dict.pt")); m["files"] = dict(json.load(open(os.path.join(self.spec0["record_dir"], "run_meta.json")))["files"]); json.dump(m, open(os.path.join(sp["record_dir"], "run_meta.json"), "w"))
        ok, rs = R.verify_record(sp); self.assertFalse(ok); self.assertIn("final_state_dict.pt missing", rs)

    def test_2_lifecycle_fail_closed(self):
        d, run = self._fresh_copy("life"); sp = run._sd_spec(self.fi, [6, 6], [3], "full", None, 0); self.assertEqual(R.lifecycle_states(d, [sp])[sp["task"]][0], "done")
        evs = [json.loads(l) for l in open(R.life_path(d))]; st = [e for e in evs if e["event"] == "start" and e["task"] == sp["task"]][-1]
        _append(d, event="start", task=sp["task"], pid=st["pid"], identity=st["identity"], argv=st["argv"], cwd=st["cwd"], run_dir=st["run_dir"]); _append(d, event="finish", task=sp["task"], pid=st["pid"], identity=st["identity"], argv=st["argv"], cwd=st["cwd"], run_dir=st["run_dir"], exit_code=1, verified=True, record_hashes=R.record_hashes(sp))
        self.assertEqual(R.lifecycle_states(d, [sp])[sp["task"]][0], "blocked_contradictory")                      # a later attempt after the recorded success (and a non-zero exit): never reused, never retrained automatically
        with self.assertRaises(cf.FitError) as cm: cf.CoSpaceFold(self.fi, workdir=d, device="cpu", allow_reduced_budget=True, verbose=False, **SMALL).fit(retry_failed=True)
        self.assertIn("blocked_contradictory", str(cm.exception)); self.assertTrue(os.path.exists(os.path.join(sp["record_dir"], "final_state_dict.pt")))
        d2 = os.path.join(self.tmp, "nolife"); shutil.copytree(self.wd, d2); os.remove(R.life_path(d2)); sp2 = dict(sp, workdir=d2, record_dir=R.record_dir_sd(d2, [6, 6], [3], "full", None, 0))
        self.assertEqual(R.lifecycle_states(d2, [sp2])[sp2["task"]][0], "blocked_contradictory")                    # a complete valid record without any lifecycle evidence
        with self.assertRaises(cf.FitError): cf.CoSpaceFold(self.fi, workdir=d2, device="cpu", allow_reduced_budget=True, verbose=False, **SMALL).fit(retry_failed=True)

    def test_3_recorded_success_never_retrained(self):
        d, run = self._fresh_copy("corrupt"); sp = run._sd_spec(self.fi, [6, 6], [3], "full", None, 1); p = os.path.join(sp["record_dir"], "final_state_dict.pt"); orig = open(p, "rb").read()
        open(p, "wb").write(b"damaged"); self.assertEqual(R.lifecycle_states(d, [sp])[sp["task"]][0], "blocked_corrupted_success")
        with self.assertRaises(cf.FitError) as cm: run.fit(retry_failed=True)
        self.assertIn("blocked_corrupted_success", str(cm.exception)); self.assertEqual(open(p, "rb").read(), b"damaged"); self.assertFalse(os.path.exists(os.path.join(d, "_discarded")))
        open(p, "wb").write(orig); self.assertEqual(R.lifecycle_states(d, [sp])[sp["task"]][0], "done"); r = run.fit(); self.assertEqual(r.info["n_fits_reused"], 2)      # restoring the original bytes makes it reusable again
        os.remove(p); self.assertEqual(R.lifecycle_states(d, [sp])[sp["task"]][0], "blocked_corrupted_success"); shutil.rmtree(sp["record_dir"]); self.assertEqual(R.lifecycle_states(d, [sp])[sp["task"]][0], "blocked_corrupted_success")
        with self.assertRaises(cf.FitError): run.fit(retry_failed=True)

    def test_4_pc_dimensions(self):
        rs = np.random.RandomState(0)
        with self.assertRaises(ValueError): PreparedFeatures(genePC=rs.normal(size=(10, 1)), cellPC=np.zeros((10, 2)), ctfrac=np.full((10, 2), 0.5), ctnames=["a", "b"], xy=rs.uniform(size=(10, 2)), unit=["u"] * 10, bc=[f"b{i}" for i in range(10)])
        with self.assertRaises(ValueError): cf.select.universe(rs.normal(size=(10, 1)), np.full((10, 2), 0.5), ["a", "b"])

    def test_5_complete_identity(self):
        fi = self.fi; base = dict(A=fi.A, zt=fi.zt, co=fi.co, Bm=fi.Bm, bc=fi.bc, unit=fi.unit, unit_order=fi.unit_order, xy=fi.xy, iso_anchor=fi.iso_anchor, feature_names=fi.feature_names)
        for k, v in [("xy", fi.xy + 1.0), ("feature_names", [f"g{i}" for i in range(4)]), ("slide", np.array(["T"] * len(fi.bc))), ("iso_anchor", 1 - fi.iso_anchor), ("legacy_orientation", dict(ref_celltype="Suprabasal", ref_high=False))]:
            g = FinalInput(**dict(base, **{k: v})); self.assertEqual(g.fingerprint(), fi.fingerprint(), k); self.assertNotEqual(g.identity(), fi.identity(), k)
            with self.assertRaises(cf.CacheMismatchError): cf.CoSpaceFold(g, workdir=self.wd, device="cpu", allow_reduced_budget=True, verbose=False, **SMALL).fit()
        rs = np.random.RandomState(0); pf = dict(genePC=rs.normal(size=(10, 2)), cellPC=rs.normal(size=(10, 2)), ctfrac=np.full((10, 2), 0.5), ctnames=["a", "b"], xy=rs.uniform(size=(10, 2)), unit=["u"] * 10, bc=[f"b{i}" for i in range(10)])
        self.assertNotEqual(PreparedFeatures(**pf).md5s(), PreparedFeatures(**dict(pf, slide=["Z"] * 10)).md5s())

    def test_6_cached_upstream_and_results_verified(self):
        rs = np.random.RandomState(0); N = 60; unit = np.array(["a"] * 30 + ["b"] * 30); xy = rs.uniform(0, 100, (N, 2)); K = 3; depth = xy[:, 1] / 100
        ctfrac = np.column_stack([1 - depth, depth, np.full(N, 0.5)]); ctfrac /= ctfrac.sum(1, keepdims=True); genePC = np.column_stack([depth + 0.05 * rs.normal(size=N), rs.normal(size=N), rs.normal(size=N)]); cellPC = rs.normal(size=(N, K))
        pf = PreparedFeatures(genePC=genePC, cellPC=cellPC, ctfrac=ctfrac, ctnames=["Suprabasal", "deep", "x"], xy=xy, unit=unit, bc=[f"S|b{i}" for i in range(N)])
        up = dict(SMALL, rough_updates=15, rough_seeds=[0, 1], n_gene_pc=2, n_cell_pc=2, mi_perm=2, mi_dfloor=0.0, mi_vote_frac=0.5); d = os.path.join(self.tmp, "up")
        run = cf.CoSpaceFold(pf, workdir=d, device="cpu", allow_reduced_budget=True, verbose=False, **up); fi = run.prepare(); run2 = cf.CoSpaceFold(pf, workdir=d, device="cpu", allow_reduced_budget=True, verbose=False, **up); self.assertEqual(run2.prepare().identity(), fi.identity())
        p = os.path.join(d, "upstream", "anchor.npz"); orig = open(p, "rb").read(); open(p, "ab").write(b"x")
        with self.assertRaises(cf.CacheMismatchError): run2.prepare()
        open(p, "wb").write(orig); run2.prepare(); rp = os.path.join(d, "rough", "a", "seed0", "result.npz"); orig2 = open(rp, "rb").read(); open(rp, "wb").write(b"bad")
        with self.assertRaises(cf.CacheMismatchError) as cm: run2.prepare()
        self.assertIn("rough-axis records", str(cm.exception)); open(rp, "wb").write(orig2); run2.prepare()
        ax = os.path.join(self.base._results_dir, "axis.npz"); orig3 = open(ax, "rb").read(); open(ax, "ab").write(b"x")
        with self.assertRaises(cf.CoSpaceFoldError): cf.load_run(self.wd)
        open(ax, "wb").write(orig3); cf.load_run(self.wd)

    def test_7_unit_labels_are_not_paths(self):
        rs = np.random.RandomState(1); N = 60; labels = ["../escape", "/abs/unit", "a/b"]; unit = np.array([labels[i % 3] for i in range(N)]); xy = rs.uniform(0, 100, (N, 2)); depth = xy[:, 1] / 100; K = 3
        ctfrac = np.column_stack([1 - depth, depth, np.full(N, 0.5)]); ctfrac /= ctfrac.sum(1, keepdims=True); pf = PreparedFeatures(genePC=np.column_stack([depth, rs.normal(size=N), rs.normal(size=N)]), cellPC=rs.normal(size=(N, K)), ctfrac=ctfrac, ctnames=["Suprabasal", "deep", "x"], xy=xy, unit=unit, bc=[f"S|b{i}" for i in range(N)])
        root = os.path.join(self.tmp, "unitroot"); os.makedirs(root); d = os.path.join(root, "wd"); before = set(os.listdir(self.tmp))
        run = cf.CoSpaceFold(pf, workdir=d, device="cpu", allow_reduced_budget=True, verbose=False, **dict(SMALL, rough_updates=10, rough_seeds=[0], n_gene_pc=2, n_cell_pc=2, mi_perm=2, mi_dfloor=0.0, mi_vote_frac=0.5)); run.prepare()
        self.assertEqual(set(os.listdir(self.tmp)), before); self.assertEqual(os.listdir(root), ["wd"]); m = json.load(open(os.path.join(d, "rough", "UNIT_DIRS.json"))); self.assertEqual(sorted(m.values()), sorted(labels))
        for k in m: self.assertTrue(os.path.isdir(os.path.join(d, "rough", k, "seed0")) and R.safe_unit_name(m[k]) == k and "/" not in k and k not in (".", ".."))
        self.assertEqual(R.safe_unit_name("A1_1"), "A1_1"); self.assertTrue(R.safe_unit_name("..").startswith("u_")); self.assertNotIn("/", R.task_id_rough("a/b", 0))

    def test_8_code_identity_and_lineage(self):
        d, run = self._fresh_copy("code"); sp = run._sd_spec(self.fi, [6, 6], [3], "full", None, 0); saved = dict(R._CODE)
        try:
            cur = R.code_identity(); R._CODE["id"] = dict(cur, md5="0" * 32, files=dict(cur["files"], **{"network.py": "f" * 64}))
            self.assertEqual(R.lifecycle_states(d, [sp])[sp["task"]][0], "blocked_code_changed")
            with self.assertRaises(cf.CacheMismatchError) as cm: cf.CoSpaceFold(self.fi, workdir=d, device="cpu", allow_reduced_budget=True, verbose=False, **SMALL).fit()
            self.assertIn("accept_code_lineage", str(cm.exception))
            with self.assertRaises(cf.FitError): RU.Runner(d, 1, 1, verbose=False).run([sp], retry_failed=True)          # other code is never retrained automatically either
            cf.accept_code_lineage(d, cur["md5"], "test: training numerics unchanged"); self.assertEqual(R.lifecycle_states(d, [sp])[sp["task"]][0], "done")
            r = cf.CoSpaceFold(self.fi, workdir=d, device="cpu", allow_reduced_budget=True, verbose=False, **SMALL).fit(); self.assertEqual(r.info["n_fits_reused"], 2)
        finally: R._CODE.clear(); R._CODE.update(saved)
        with self.assertRaises(ValueError): cf.accept_code_lineage(d, "x", "")

    def test_9_cuda_visible_devices_respected(self):
        old = os.environ.get("CUDA_VISIBLE_DEVICES")
        try:
            os.environ["CUDA_VISIBLE_DEVICES"] = "3"; self.assertEqual(RU.worker_env("sd", 2, "cuda")["CUDA_VISIBLE_DEVICES"], "3"); self.assertEqual(RU.worker_env("sd", 2, "cpu")["CUDA_VISIBLE_DEVICES"], ""); self.assertEqual(RU.worker_env("rough")["CUDA_VISIBLE_DEVICES"], "")
            os.environ.pop("CUDA_VISIBLE_DEVICES"); self.assertNotIn("CUDA_VISIBLE_DEVICES", RU.worker_env("sd", 2, "cuda"))
        finally:
            if old is None: os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else: os.environ["CUDA_VISIBLE_DEVICES"] = old

    def test_10_default_and_tuned_same_structure_coexist(self):
        d, run = self._fresh_copy("same"); t = cf.CoSpaceFold(self.fi, workdir=d, device="cpu", allow_reduced_budget=True, verbose=False, **SMALL).fit(tune=True)       # the only candidate IS the default structure
        self.assertEqual(t.structure, ([6, 6], [3])); self.assertTrue(t.tuned); self.assertEqual(t.info["n_fits_reused"], 2)
        ptr = json.load(open(os.path.join(d, "RESULT.json"))); self.assertNotEqual(ptr["default"]["results_dir"], ptr["tuned"]["results_dir"]); self.assertTrue(ptr["default"]["results_dir"].startswith("results/default__")); self.assertTrue(ptr["tuned"]["results_dir"].startswith("results/tuned__"))
        a = cf.load_run(d, tuned=False); b = cf.load_run(d, tuned=True); self.assertFalse(a.tuned); self.assertTrue(b.tuned); self.assertEqual(a.structure, b.structure); self.assertTrue(np.array_equal(a.isodepth.values, b.isodepth.values)); self.assertIsNone(a.cv_table); self.assertIsNotNone(b.cv_table)
        c = cf.CoSpaceFold(self.fi, workdir=d, device="cpu", allow_reduced_budget=True, verbose=False, **SMALL).fit(); self.assertFalse(c.tuned); self.assertTrue(cf.load_run(d, tuned=True).tuned)      # refitting the default does not touch the tuned result


if __name__ == "__main__": unittest.main()

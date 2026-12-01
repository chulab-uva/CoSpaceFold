"""End-to-end behaviour of CoSpaceFold on a tiny synthetic FinalInput with TEST budgets (not benchmark settings), CPU workers in subprocesses: default fit (no CV, every seed, selection
rule), cache reuse, cache rejection on changed input / configuration, save + reload, recompute, incomplete-record refusal, retry_failed, CV fits never train on validation rows,
tune=True dispatch (folds, stages, lock, final fits), worker-level refusal of a zero warm-up."""
import os, sys, json, shutil, tempfile, unittest
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cospacefold as cf
from cospacefold import records as R, training
from test_rules import tiny_final_input

SMALL = dict(seeds=[0, 1, 2], warmup_updates=6, joint_updates=6, cv_folds=2, cv_seeds=[0], encoders=[[4], [6, 6]], decoders=[[], [3]], scan_decoder=[3], n_gpu_workers=2, n_cpu_workers=3, mi_procs=1, encoder=[6, 6], decoder=[3])


class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="cospacefold_test_"); cls.fi = tiny_final_input(N=80, nU=2, P=4); cls.wd = os.path.join(cls.tmp, "wd")
        cls.fit_run = cf.CoSpaceFold(cls.fi, workdir=cls.wd, device="cpu", allow_reduced_budget=True, verbose=False, **SMALL).fit()      # (not `cls.run`: TestCase.run is unittest's own method)
    @classmethod
    def tearDownClass(cls): shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_default_fit_trains_every_seed_without_cv(self):
        r = self.fit_run; self.assertFalse(r.tuned); self.assertEqual(r.structure, ([6, 6], [3])); self.assertEqual(sorted(r.seed_table.seed), [0, 1, 2]); self.assertFalse(os.path.exists(os.path.join(self.wd, "tuning"))); self.assertIsNone(r.cv_table)
        self.assertEqual(r.selected["seed"], int(r.seed_table.sort_values(["criterion", "seed"]).iloc[0].seed)); self.assertEqual(r.selected["criterion"], float(r.seed_table.criterion.min()))
        self.assertTrue(np.allclose(np.sort(r.isodepth.values), np.linspace(0, 1, len(r.isodepth)))); self.assertEqual(r.info["n_fits_trained_now"], 3)
        m = json.load(open(os.path.join(self.wd, r.selected["record_dir"], "run_meta.json"))); self.assertTrue(m["anchor_used"] and m["single_optimizer_across_phases"] and m["init_equals_regenerated_from_seed"]); self.assertEqual(m["n_optimizer_steps"], 12); self.assertFalse(m["benchmark_grade"])
        self.assertTrue(np.array_equal(r.recompute_depth().astype(np.float32), r.depth_raw.values.astype(np.float32))); self.assertEqual(len(r.to_csv(os.path.join(self.tmp, "a.csv"))), 80)
        self.assertEqual(r.selected["flipped"], bool(r.selected["orientation_rho"] < 0)); self.assertGreater(float(np.corrcoef(np.argsort(np.argsort(r.depth_oriented.values)), np.argsort(np.argsort(self.fi.zt)))[0, 1]), 0)   # the axis runs with the run's own anchor
        rj = json.load(open(os.path.join(r._results_dir, "result.json"))); self.assertNotIn("ref_celltype", rj); self.assertNotIn("orient_ref", np.load(os.path.join(r._results_dir, "axis.npz")).files); self.assertFalse(r.info["legacy_result"])

    def test_reuse_and_reload(self):
        r2 = cf.CoSpaceFold(self.fi, workdir=self.wd, device="cpu", allow_reduced_budget=True, verbose=False, **SMALL).fit(); self.assertEqual(r2.info["n_fits_reused"], 3); self.assertEqual(r2.info["n_fits_trained_now"], 0)
        self.assertTrue(np.array_equal(r2.isodepth.values, self.fit_run.isodepth.values)); r3 = cf.load_run(self.wd); self.assertTrue(np.array_equal(r3.isodepth.values, self.fit_run.isodepth.values)); self.assertEqual(r3.selected, self.fit_run.selected)
        self.assertTrue(np.array_equal(r3.recompute_depth().astype(np.float32), self.fit_run.depth_raw.values.astype(np.float32)))

    def test_cache_rejects_other_input_or_config(self):
        other = tiny_final_input(N=80, nU=2, P=4, seed=5)
        with self.assertRaises(cf.CacheMismatchError): cf.CoSpaceFold(other, workdir=self.wd, device="cpu", allow_reduced_budget=True, verbose=False, **SMALL).fit()
        with self.assertRaises(cf.CacheMismatchError): cf.CoSpaceFold(self.fi, workdir=self.wd, device="cpu", allow_reduced_budget=True, verbose=False, **dict(SMALL, warmup_updates=7)).fit()
        with self.assertRaises(cf.CacheMismatchError): cf.CoSpaceFold(self.fi, workdir=self.wd, device="cpu", allow_reduced_budget=True, verbose=False, **dict(SMALL, cv_folds=3)).fit()
        perm = np.random.RandomState(1).permutation(80); d = self.fi
        permuted = cf.FinalInput(A=d.A[perm], zt=d.zt[perm], co=d.co[perm], Bm=d.Bm[perm], bc=d.bc[perm], unit=d.unit[perm], unit_order=d.unit_order)
        with self.assertRaises(cf.CacheMismatchError): cf.CoSpaceFold(permuted, workdir=self.wd, device="cpu", allow_reduced_budget=True, verbose=False, **SMALL).fit()      # same spots, other row order -> other input

    def test_incomplete_record_is_refused_then_retried(self):
        wd = os.path.join(self.tmp, "wd_incomplete"); run = cf.CoSpaceFold(self.fi, workdir=wd, device="cpu", allow_reduced_budget=True, verbose=False, **SMALL); fi = run.prepare()
        rd = R.record_dir_sd(wd, [6, 6], [3], "full", None, 1); os.makedirs(rd); open(os.path.join(rd, "result.npz"), "wb").write(b"garbage")
        with self.assertRaises(cf.FitError) as cm: run.fit()
        self.assertIn("sd__e6-6__d3__full_s1", str(cm.exception)); self.assertTrue(os.path.exists(os.path.join(rd, "result.npz")))
        run.fit(retry_failed=True); self.assertTrue(os.path.isdir(os.path.join(wd, "_discarded"))); self.assertEqual(run.info["n_fits_trained_now"], 3)
        ev = [json.loads(l) for l in open(os.path.join(wd, "logs", "lifecycle.jsonl"))]; self.assertTrue(any(e["event"] == "discarded" for e in ev)); self.assertTrue(all("pid" in e and "argv" in e for e in ev if e["event"] == "start"))

    def test_tune_dispatch(self):
        wd = os.path.join(self.tmp, "wd_tune"); run = cf.CoSpaceFold(self.fi, workdir=wd, device="cpu", allow_reduced_budget=True, verbose=False, **SMALL).fit(tune=True)
        self.assertTrue(run.tuned); lk = json.load(open(os.path.join(wd, "tuning", "structure_lock.json"))); self.assertEqual(run.structure, (lk["locked_encoder"], lk["locked_decoder"])); self.assertEqual(lk["n_structures_tested"], 2 + 1 + (0 if lk["locked_decoder"] == [3] else 0))
        self.assertTrue(all(os.path.exists(os.path.join(wd, "tuning", f"stage_{s}.json")) for s in "ABCD")); self.assertEqual(len(run.cv_table), lk["n_structures_tested"]); self.assertEqual(len(run.folds), 80); self.assertEqual(sorted(run.folds.unique()), [0, 1])
        for d_ in [x for x in os.listdir(os.path.join(wd, "fits")) for x in [os.path.join(wd, "fits", x)]]:
            for rec in [os.path.join(d_, y) for y in os.listdir(d_) if y.startswith("cv_")]:
                m = json.load(open(os.path.join(rec, "run_meta.json"))); r = np.load(os.path.join(rec, "result.npz")); f = int(m["fold"]); fold = run.folds.reindex(self.fi.bc).values
                self.assertIs(m["validation_rows_in_gradient_updates"], False); self.assertEqual(m["n_train_rows"] + m["n_val_rows"], 80); self.assertTrue(np.array_equal(r["is_train_row"], fold != f)); self.assertIsNotNone(m["val_mse"])
        stA = json.load(open(os.path.join(wd, "tuning", "stage_A.json"))); self.assertEqual([r["decoder"] for r in stA["table"]], [[3], [3]]); self.assertEqual(sorted(r.encoder for r in run.seed_table.itertuples()) if "encoder" in run.seed_table else [0, 1, 2], [0, 1, 2])
        run2 = cf.CoSpaceFold(self.fi, workdir=wd, device="cpu", allow_reduced_budget=True, verbose=False, **SMALL).fit(tune=True); self.assertEqual(run2.info["n_fits_reused"], 3); self.assertEqual(run2.structure, run.structure)
        self.assertTrue(np.array_equal(cf.load_run(wd, tuned=True).isodepth.values, run.isodepth.values))

    def test_worker_refuses_zero_warmup(self):
        wd = os.path.join(self.tmp, "wd_zero"); os.makedirs(wd); p = self.fi.to_npz(os.path.join(wd, "final_input.npz"))
        spec = R.sd_spec(wd, p, self.fi.fingerprint(), [4], [], "full", None, 0, 0, 5, 1e-3, "cpu", 1); rc = training.run_sd_fit(spec); self.assertEqual(rc, 1)
        m = json.load(open(os.path.join(spec["record_dir"], "run_meta.json"))); self.assertEqual(m["status"], "failed"); self.assertIn("warm-up", m["error"]); self.assertFalse(R.verify_record(spec)[0])


if __name__ == "__main__": unittest.main()

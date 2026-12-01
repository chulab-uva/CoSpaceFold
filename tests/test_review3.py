"""Review round 3 (synthetic findings of an internal review, 2026-10-06): a start time or boot id present on one side only is a mismatch; start and finish must carry task,
pid, identity, argv, cwd and run_dir; a recorded success that was 'discarded' still counts (contradictory, never retrainable, resolve_review refuses); an OS that provides neither start time nor
boot id on either side is a reported degradation; the ordinary success path and the legitimate failed -> discarded -> retrained path still work. TEST budgets only; synthetic events are built
from the real events of a tiny fit or from an explicitly synthetic fixture record."""
import os, sys, json, shutil, tempfile, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cospacefold as cf
from cospacefold import records as R, _util as U
from test_rules import tiny_final_input

SMALL = dict(seeds=[0, 1], warmup_updates=4, joint_updates=4, cv_folds=2, cv_seeds=[0], encoders=[[6, 6]], decoders=[[3]], scan_decoder=[3], n_gpu_workers=2, n_cpu_workers=3, mi_procs=1, encoder=[6, 6], decoder=[3])


class Review3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="cospacefold_review3_"); cls.fi = tiny_final_input(N=60, nU=2, P=4); cls.wd = os.path.join(cls.tmp, "wd")
        cls.base = cf.CoSpaceFold(cls.fi, workdir=cls.wd, device="cpu", allow_reduced_budget=True, verbose=False, **SMALL).fit()
        evs = [json.loads(l) for l in open(R.life_path(cls.wd))]; t0 = R.task_id_sd([6, 6], [3], "full", None, 0); cls.other = [e for e in evs if e.get("task") != t0]
        cls.st = [e for e in evs if e.get("event") == "start" and e.get("task") == t0][-1]; cls.fn = [e for e in evs if e.get("event") == "finish" and e.get("task") == t0][-1]
    @classmethod
    def tearDownClass(cls): shutil.rmtree(cls.tmp, ignore_errors=True)

    def _case(self, name, events, tail=""):
        d = os.path.join(self.tmp, name); shutil.copytree(self.wd, d)
        with open(R.life_path(d), "w") as f: f.write("".join(json.dumps({k: v for k, v in e.items() if k != "_line"}) + "\n" for e in self.other + events) + tail)
        run = cf.CoSpaceFold(self.fi, workdir=d, device="cpu", allow_reduced_budget=True, verbose=False, **SMALL); sp = run._sd_spec(self.fi, [6, 6], [3], "full", None, 0); return d, run, sp

    def _state(self, d, sp): return R.lifecycle_states(d, [sp])[sp["task"]]

    def test_real_success_path_is_done(self):
        d, run, sp = self._case("ok", [self.st, self.fn]); st, why = self._state(d, sp); self.assertEqual(st, "done"); self.assertNotIn("degraded", why); self.assertEqual(run.fit().info["n_fits_reused"], 2)

    def test_one_sided_identity_fields_are_rejected(self):
        for name, st, fn in [("fin_no_start", self.st, dict(self.fn, identity={k: v for k, v in self.fn["identity"].items() if k != "starttime"})), ("start_no_start", dict(self.st, identity={k: v for k, v in self.st["identity"].items() if k != "starttime"}), self.fn),
                             ("fin_no_boot", self.st, dict(self.fn, identity={k: v for k, v in self.fn["identity"].items() if k != "boot_id"}))]:
            d, run, sp = self._case(name, [st, fn]); self.assertEqual(self._state(d, sp)[0], "blocked_contradictory", name)
            with self.assertRaises(cf.FitError): run.fit(retry_failed=True)
        self.assertFalse(R.identity_match(dict(pid=1, starttime=5), dict(pid=1))[0]); self.assertFalse(R.identity_match(dict(pid=1), dict(pid=1, boot_id="b"))[0])

    def test_required_event_fields(self):
        for k in ("argv", "cwd", "run_dir", "task", "identity"):          # both events lacking a required field: incomplete evidence (events without a task leave a valid record without lifecycle -> contradictory too)
            d, run, sp = self._case(f"both_no_{k}", [{kk: v for kk, v in self.st.items() if kk != k}, {kk: v for kk, v in self.fn.items() if kk != k}]); self.assertEqual(self._state(d, sp)[0], "blocked_contradictory", k)
        d, run, sp = self._case("start_no_argv", [{k: v for k, v in self.st.items() if k != "argv"}, self.fn]); self.assertEqual(self._state(d, sp)[0], "blocked_contradictory")
        d, run, sp = self._case("fin_no_cwd", [self.st, {k: v for k, v in self.fn.items() if k != "cwd"}]); self.assertEqual(self._state(d, sp)[0], "blocked_contradictory")
        d, run, sp = self._case("empty_argv", [dict(self.st, argv=[]), dict(self.fn, argv=[])]); self.assertEqual(self._state(d, sp)[0], "blocked_contradictory")
        d, run, sp = self._case("no_task", [{k: v for k, v in self.st.items() if k != "task"}, {k: v for k, v in self.fn.items() if k != "task"}]); self.assertEqual(self._state(d, sp)[0], "blocked_contradictory")   # events without a task + a valid record = contradictory

    def test_discarded_success_still_counts(self):
        disc = dict(event="discarded", task=self.st["task"], state="synthetic", reason="synthetic")
        for name, evs in [("disc_then_start", [self.st, self.fn, disc, self.st]), ("disc_only", [self.st, self.fn, disc]), ("disc_then_fail", [self.st, self.fn, disc, self.st, dict(self.fn, exit_code=1, verified=False, record_hashes=None)])]:
            d, run, sp = self._case(name, evs); self.assertEqual(self._state(d, sp)[0], "blocked_contradictory", name)
            with self.assertRaises(ValueError): R.resolve_review(d, sp, "QA", "should not permit any recorded success to be retrained")
            with self.assertRaises(cf.FitError): run.fit(retry_failed=True)
            self.assertTrue(os.path.exists(os.path.join(sp["record_dir"], "final_state_dict.pt")), name)

    def test_failed_then_discarded_then_success_is_fine(self):
        fail = dict(self.fn, exit_code=2, verified=False, record_hashes=None); disc = dict(event="discarded", task=self.st["task"], state="blocked_failed", reason="retry")
        d, run, sp = self._case("retry_path", [self.st, fail, disc, self.st, self.fn]); self.assertEqual(self._state(d, sp)[0], "done")

    def test_os_without_proc_is_a_reported_degradation(self):
        saved = dict(R._CODE); d = os.path.join(self.tmp, "fixture"); os.makedirs(d)
        try:
            R._CODE["id"] = dict(md5="fixture", files={}, versions={}); sp = R.sd_spec(d, os.path.join(d, "input.npz"), "input", [4], [], "full", None, 0, 1, 1, .001, "cpu", 1); rd = sp["record_dir"]; os.makedirs(rd)
            for f in R.SD_FILES: open(os.path.join(rd, f), "wb").write(b"synthetic fixture, not a trained model")
            ident = dict(pid=987654321, starttime=None, boot_id=None, source="pid only (no /proc on this OS)")
            meta = dict(status="ok", task=sp["task"], kind="sd", input_fingerprint="input", config=sp["config"], algorithm_version=sp["algorithm_version"], code_identity=R.code_identity(), files={f: U.md5_file(os.path.join(rd, f)) for f in R.SD_FILES}, n_optimizer_steps=2, reload_ok=True, finite_ok=True, anchor_used=True, single_optimizer_across_phases=True, identity=ident)
            U.jdump(meta, os.path.join(rd, "run_meta.json")); self.assertTrue(R.verify_record(sp)[0])
            st = dict(event="start", task=sp["task"], pid=987654321, identity=ident, argv=["python", "worker"], cwd=d, run_dir=os.path.relpath(rd, d)); fn = dict(event="finish", task=sp["task"], pid=987654321, identity=ident, argv=st["argv"], cwd=d, run_dir=st["run_dir"], exit_code=0, verified=True, record_hashes=R.record_hashes(sp), worker_identity=ident)
            os.makedirs(os.path.join(d, "logs"), exist_ok=True); open(R.life_path(d), "w").write(json.dumps(st) + "\n" + json.dumps(fn) + "\n")
            state, why = R.lifecycle_states(d, [sp])[sp["task"]]; self.assertEqual(state, "done"); self.assertIn("degraded", why); self.assertIn("starttime", why)
            open(R.life_path(d), "w").write(json.dumps(dict(st, identity=dict(ident, starttime=5))) + "\n" + json.dumps(fn) + "\n"); self.assertEqual(R.lifecycle_states(d, [sp])[sp["task"]][0], "blocked_contradictory")     # one side has it, the other does not
        finally: R._CODE.clear(); R._CODE.update(saved)


if __name__ == "__main__": unittest.main()

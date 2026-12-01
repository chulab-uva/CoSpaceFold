"""Review round 2 (synthetic state-machine findings of 2026-10-06): the whole lifecycle history decides; a recorded success is never retrained; unknown exits and contradictions need an
explicit review; identities / argv / cwd / run_dir of start and finish must agree; a damaged log fails closed; lineage acceptances bind (old -> current) and are append-only; unit directory
names are unique. TEST budgets only; CPU workers; every path stays inside a temporary directory; synthetic events are built from the real events of a tiny fit."""
import os, sys, json, shutil, tempfile, unittest
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cospacefold as cf
from cospacefold import records as R, runner as RU
from test_rules import tiny_final_input

SMALL = dict(seeds=[0, 1], warmup_updates=4, joint_updates=4, cv_folds=2, cv_seeds=[0], encoders=[[6, 6]], decoders=[[3]], scan_decoder=[3], n_gpu_workers=2, n_cpu_workers=3, mi_procs=1, encoder=[6, 6], decoder=[3])


class Review2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="cospacefold_review2_"); cls.fi = tiny_final_input(N=60, nU=2, P=4); cls.wd = os.path.join(cls.tmp, "wd")
        cls.base = cf.CoSpaceFold(cls.fi, workdir=cls.wd, device="cpu", allow_reduced_budget=True, verbose=False, **SMALL).fit()
        evs = [json.loads(l) for l in open(R.life_path(cls.wd))]; t0 = R.task_id_sd([6, 6], [3], "full", None, 0); cls.other = [e for e in evs if e.get("task") != t0]
        cls.st = [e for e in evs if e.get("event") == "start" and e.get("task") == t0][-1]; cls.fn = [e for e in evs if e.get("event") == "finish" and e.get("task") == t0][-1]
    @classmethod
    def tearDownClass(cls): shutil.rmtree(cls.tmp, ignore_errors=True)

    def _case(self, name, events, tail=""):
        """A copy of the fitted work directory whose lifecycle holds the other task's real events plus the given synthetic events for seed 0."""
        d = os.path.join(self.tmp, name); shutil.copytree(self.wd, d)
        with open(R.life_path(d), "w") as f: f.write("".join(json.dumps({k: v for k, v in e.items() if k != "_line"}) + "\n" for e in self.other + events) + tail)
        run = cf.CoSpaceFold(self.fi, workdir=d, device="cpu", allow_reduced_budget=True, verbose=False, **SMALL); sp = run._sd_spec(self.fi, [6, 6], [3], "full", None, 0); return d, run, sp

    def _state(self, d, sp): return R.lifecycle_states(d, [sp])[sp["task"]][0]

    def test_wrong_finish_pid_and_malformed_log(self):
        d, run, sp = self._case("pid", [self.st, dict(self.fn, pid=111111)]); self.assertEqual(self._state(d, sp), "blocked_contradictory")
        d, run, sp = self._case("pid2", [self.st, dict(self.fn, identity=dict(self.fn["identity"], starttime=(self.fn["identity"].get("starttime") or 0) + 1))]); self.assertEqual(self._state(d, sp), "blocked_contradictory")
        d, run, sp = self._case("argv", [self.st, dict(self.fn, argv=["other"])]); self.assertEqual(self._state(d, sp), "blocked_contradictory")
        d, run, sp = self._case("bad", [self.st, self.fn], tail="{broken JSON\n"); self.assertEqual(self._state(d, sp), "blocked_log_damaged")
        other = run._sd_spec(self.fi, [6, 6], [3], "full", None, 1); self.assertEqual(R.lifecycle_states(d, [other])[other["task"]][0], "blocked_log_damaged")           # one damaged line blocks everything
        with self.assertRaises(cf.FitError): run.fit(retry_failed=True)
        with self.assertRaises(ValueError): R.resolve_review(d, sp, "qa", "cannot resolve a damaged log")

    def test_unknown_exit_needs_review(self):
        d, run, sp = self._case("unknown", [dict(self.st, pid=999999999, identity=dict(pid=999999999, starttime=1, boot_id="x"))]); self.assertEqual(self._state(d, sp), "blocked_unknown_exit"); self.assertTrue(R.verify_record(sp)[0])
        with self.assertRaises(cf.FitError): run.fit(retry_failed=True)                                                        # the generic switch is not enough
        self.assertTrue(os.path.exists(os.path.join(sp["record_dir"], "final_state_dict.pt")))
        R.resolve_review(d, sp, "qa reviewer", "worker killed by the OS; no success recorded; retrain"); self.assertEqual(self._state(d, sp), "resolved_retrain")
        r = run.fit(); self.assertEqual(r.info["n_fits_trained_now"], 1); self.assertEqual(r.info["n_fits_reused"], 1); evs = [json.loads(l) for l in open(R.life_path(d))]
        self.assertTrue(any(e["event"] == "discarded" and e.get("by") == "review decision" for e in evs)); self.assertTrue(any(e["event"] == "review_resolved" for e in evs)); self.assertEqual(self._state(d, sp), "done")

    def test_nonzero_exit_with_valid_artifact_is_contradictory(self):
        d, run, sp = self._case("nz", [self.st, dict(self.fn, exit_code=1)]); self.assertEqual(self._state(d, sp), "blocked_contradictory"); self.assertNotIn("blocked_contradictory", R.RETRYABLE)
        with self.assertRaises(cf.FitError): run.fit(retry_failed=True)
        R.resolve_review(d, sp, "qa", "exit code 1 came from a logging error after the artifact was complete; retrain anyway"); self.assertEqual(self._state(d, sp), "resolved_retrain"); run.fit(); self.assertEqual(self._state(d, sp), "done")

    def test_clear_failure_is_retryable(self):
        d, run, sp = self._case("failed", [self.st, dict(self.fn, exit_code=2, verified=False, record_hashes=None)]); m = json.load(open(os.path.join(sp["record_dir"], "run_meta.json"))); m["status"] = "failed"; json.dump(m, open(os.path.join(sp["record_dir"], "run_meta.json"), "w"))
        self.assertEqual(self._state(d, sp), "blocked_failed")
        with self.assertRaises(cf.FitError): run.fit()
        r = run.fit(retry_failed=True); self.assertEqual(r.info["n_fits_trained_now"], 1); self.assertEqual(self._state(d, sp), "done")

    def test_success_history_is_never_retrained(self):
        for name, evs in [("s_unknown", [self.st, self.fn, self.st]), ("s_nonzero", [self.st, self.fn, self.st, dict(self.fn, exit_code=1)]), ("s_twice", [self.st, self.fn, self.st, self.fn])]:
            d, run, sp = self._case(name, evs); self.assertEqual(self._state(d, sp), "blocked_contradictory", name)
            with self.assertRaises(cf.FitError): run.fit(retry_failed=True)
            with self.assertRaises(ValueError): R.resolve_review(d, sp, "qa", "try")                                           # a recorded success in the history: no review can retrain it
            self.assertTrue(os.path.exists(os.path.join(sp["record_dir"], "final_state_dict.pt")), name)
        d, run, sp = self._case("s_corrupt_then_start", [self.st, self.fn, self.st]); open(os.path.join(sp["record_dir"], "result.npz"), "wb").write(b"x"); self.assertEqual(self._state(d, sp), "blocked_contradictory")

    def test_restoration_note(self):
        d, run, sp = self._case("restore", [self.st, self.fn]); p = os.path.join(sp["record_dir"], "final_state_dict.pt"); orig = open(p, "rb").read(); open(p, "wb").write(b"damaged")
        self.assertEqual(self._state(d, sp), "blocked_corrupted_success")
        with self.assertRaises(ValueError): R.note_restoration(d, sp, "not yet restored")
        meta_before = open(os.path.join(sp["record_dir"], "run_meta.json"), "rb").read(); open(p, "wb").write(orig); self.assertEqual(self._state(d, sp), "done"); R.note_restoration(d, sp, "restored from backup"); self.assertEqual(self._state(d, sp), "done")
        self.assertEqual(open(os.path.join(sp["record_dir"], "run_meta.json"), "rb").read(), meta_before); evs = [json.loads(l) for l in open(R.life_path(d))]; self.assertEqual(evs[-1]["event"], "restored")
        with open(R.life_path(d), "a") as f: f.write(json.dumps({k: v for k, v in self.st.items() if k != "_line"}) + "\n")
        self.assertEqual(self._state(d, sp), "blocked_contradictory")

    def test_lineage_binds_old_to_current_and_appends(self):
        d = os.path.join(self.tmp, "lineage"); os.makedirs(d); saved = dict(R._CODE)
        try:
            R._CODE["id"] = dict(md5="v1", files={}, versions={}); cf.accept_code_lineage(d, "old", "approved for v1"); self.assertTrue(R.code_identity_accepted(d, dict(md5="old"))[0])
            R._CODE["id"] = dict(md5="v2", files={}, versions={}); self.assertFalse(R.code_identity_accepted(d, dict(md5="old"))[0])                                       # an unreviewed later version does not inherit the acceptance
            cf.accept_code_lineage(d, "old", "re-approved for v2"); self.assertTrue(R.code_identity_accepted(d, dict(md5="old"))[0]); ents = R.lineage_entries(d); self.assertEqual(len(ents), 2); self.assertEqual((ents[0]["from_md5"], ents[0]["to_md5"], ents[0]["reason"]), ("old", "v1", "approved for v1"))
            cf.accept_code_lineage(d, "old", "duplicate"); self.assertEqual(len(R.lineage_entries(d)), 3)                                                                        # append-only, never overwritten
        finally: R._CODE.clear(); R._CODE.update(saved)

    def test_unit_directory_names_unique(self):
        a, b = "../unit", "u_1306db5363a74438"; self.assertNotEqual(R.safe_unit_name(a), R.safe_unit_name(b)); self.assertEqual(len(R.unit_dir_map([a, b])), 2)
        orig = R.safe_unit_name
        try:
            R.safe_unit_name = lambda u: "same"
            with self.assertRaises(ValueError): R.unit_dir_map(["x", "y"])
            with self.assertRaises(ValueError): cf.CoSpaceFold(self.fi, workdir=os.path.join(self.tmp, "coll"), device="cpu", allow_reduced_budget=True, verbose=False, **SMALL)
        finally: R.safe_unit_name = orig

    def test_identity_degradation_is_reported(self):
        ok, fields, why = R.identity_match(dict(pid=5, starttime=None, boot_id=None), dict(pid=5, starttime=None, boot_id=None)); self.assertTrue(ok); self.assertEqual(fields, ["pid"]); self.assertIn("degraded", why)      # neither side has it: degraded, reported
        self.assertFalse(R.identity_match(dict(pid=5, starttime=None, boot_id=None), dict(pid=5, starttime=7, boot_id="b"))[0])                                                                                              # one side only: a mismatch (review 3)
        self.assertFalse(R.identity_match(dict(pid=5, starttime=1), dict(pid=5, starttime=2))[0]); self.assertFalse(R.identity_match(dict(pid=None), dict(pid=5))[0]); self.assertIn("source", cf.records.proc_identity())


if __name__ == "__main__": unittest.main()

"""Parallel execution of fit specs in worker subprocesses (a small, general version of the benchmark driver's queue): at most n_gpu_workers final-network fits on the GPU and
n_cpu_workers single-thread CPU fits at a time; one exclusive run lock per work directory; every attempt appended to logs/lifecycle.jsonl with the real pid, start time, argv,
cwd, start / finish time, exit code, verification result, record hashes and the worker identity found in the record.

Reuse follows records.lifecycle_states (the whole history of every task): only a record with a recorded exit 0, verified then and intact now, is reused. Any other existing
record halts the run before anything is launched. retry_failed=True moves aside ONLY clear failures (blocked_failed: non-zero exit without a valid artifact; blocked_no_lifecycle:
a lifecycle-less directory without a valid artifact). An unknown exit or contradictory evidence needs an explicit review (records.resolve_review, state resolved_retrain), after
which the runner moves the record aside and retrains. A recorded success (intact, damaged or of other code), a damaged log and a live worker are never touched. A failure during
the run stops new launches, awaits the running fits and raises FitError (records kept). The caller's CUDA_VISIBLE_DEVICES is inherited by GPU workers; CPU workers get an empty one."""
import os, sys, time, json, fcntl, shutil, subprocess
from . import records as R
from ._util import jdump, now_utc, now_local, proc_identity, FitError


def worker_env(kind, threads=2, device="cuda"):
    env = dict(os.environ); env["PYTHONDONTWRITEBYTECODE"] = "1"
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # the directory that contains the cospacefold package: workers import it from the same location as the parent (installed or source tree)
    env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    if kind == "rough": env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", CUDA_VISIBLE_DEVICES=""); env.pop("CUBLAS_WORKSPACE_CONFIG", None)
    else:
        env.update(OMP_NUM_THREADS=str(int(threads)), MKL_NUM_THREADS=str(int(threads)), OPENBLAS_NUM_THREADS=str(int(threads)))
        if device == "cuda": env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"                      # the caller's CUDA_VISIBLE_DEVICES (if any) is inherited unchanged
        else: env["CUDA_VISIBLE_DEVICES"] = ""; env.pop("CUBLAS_WORKSPACE_CONFIG", None)
    return env


class RunLock:
    """flock on <workdir>/logs/RUN.lock: one active runner per work directory."""
    def __init__(self, workdir): self.path = os.path.join(workdir, "logs", "RUN.lock"); self.fd = None
    def __enter__(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True); fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        try: fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            try: owner = json.loads(os.read(fd, 65536).decode() or "{}")
            except Exception: owner = {}
            os.close(fd); raise FitError(f"another CoSpaceFold run is active in this work directory (lock {self.path}, owner pid {owner.get('pid')} since {owner.get('started_utc')})")
        os.ftruncate(fd, 0); os.lseek(fd, 0, os.SEEK_SET); os.write(fd, json.dumps(dict(**proc_identity(), started_utc=now_utc(), argv=sys.argv, cwd=os.getcwd())).encode()); os.fsync(fd); self.fd = fd; return self
    def __exit__(self, *a):
        if self.fd is not None:
            try: os.ftruncate(self.fd, 0); fcntl.flock(self.fd, fcntl.LOCK_UN); os.close(self.fd)
            except Exception: pass
            self.fd = None


class Runner:
    def __init__(self, workdir, n_gpu_workers=6, n_cpu_workers=6, python=None, verbose=True):
        self.workdir = os.path.abspath(workdir); self.n_gpu = int(n_gpu_workers); self.n_cpu = int(n_cpu_workers); self.python = python or sys.executable; self.verbose = verbose
        if self.n_gpu < 1 or self.n_cpu < 1: raise ValueError("at least one worker of each kind")

    def log(self, m):
        if self.verbose: print(f"[{now_local()}] {m}", flush=True)

    def _spec_path(self, spec):
        d = os.path.join(self.workdir, "logs", "specs"); os.makedirs(d, exist_ok=True); p = os.path.join(d, spec["task"] + ".json"); jdump(spec, p); return p

    def _launch(self, spec):
        rd = spec["record_dir"]; os.makedirs(rd, exist_ok=True); lf = open(os.path.join(rd, "train.log"), "a"); lf.write(f"\n===== attempt {now_local()} ({now_utc()}) =====\n"); lf.flush()
        sp = self._spec_path(spec); argv = [self.python, "-m", "cospacefold._worker", sp]; cfg = spec["config"]; env = worker_env(spec["kind"], cfg.get("threads", 2), cfg.get("device", "cpu"))
        p = subprocess.Popen(argv, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=self.workdir, stdin=subprocess.DEVNULL); st = now_utc(); time.sleep(0.02)
        R.life_append(self.workdir, event="start", task=spec["task"], kind=spec["kind"], pid=p.pid, identity=proc_identity(p.pid), argv=argv, cwd=self.workdir, spec_file=os.path.relpath(sp, self.workdir), env={e: env.get(e) for e in R.ENV_KEYS}, device=spec["worker_device"], started_utc=st,
                      run_dir=os.path.relpath(rd, self.workdir), runner_pid=os.getpid(), code_identity_md5=spec["code_identity_md5"])
        return dict(p=p, lf=lf, spec=spec, argv=argv, started_utc=st, t0=time.time(), identity=proc_identity(p.pid))

    def states(self, specs): return R.lifecycle_states(self.workdir, specs)

    def run(self, specs, retry_failed=False):
        """Run every spec that has no reusable record. Returns {task: 'done' | 'reused'}; raises FitError on any failure (after awaiting the running fits)."""
        specs = list(specs); states = {}; pending = []; blocked = []
        with RunLock(self.workdir):
            st_all = self.states(specs)
            for s in specs:
                st, why = st_all[s["task"]]
                if st == "done": states[s["task"]] = "reused"; continue
                if st == "absent": pending.append(s); continue
                if st == "resolved_retrain" or (retry_failed and st in R.RETRYABLE):
                    dst = os.path.join(self.workdir, "_discarded", f"{s['task']}_{time.strftime('%Y%m%d-%H%M%S')}"); os.makedirs(os.path.dirname(dst), exist_ok=True)
                    if os.path.isdir(s["record_dir"]): shutil.move(s["record_dir"], dst)
                    R.life_append(self.workdir, event="discarded", task=s["task"], state=st, reason=why, moved_to=os.path.relpath(dst, self.workdir), by=("review decision" if st == "resolved_retrain" else "retry_failed=True")); self.log(f"{s['task']}: {st} -> record moved to {dst}, will be retrained"); pending.append(s); continue
                blocked.append((s["task"], st, why))
            if blocked:
                raise FitError("records that need review before anything is launched (nothing is overwritten; a recorded success - intact, damaged or of other code -, a contradictory record, an unknown exit, a damaged log or a live worker is never retrained automatically; "
                               "retry_failed=True moves aside only clear failures without a valid artifact; an unknown exit / contradiction needs cospacefold.records.resolve_review; otherwise restore the original bytes, accept the code lineage, or use a new work directory):\n" + "\n".join(f"  {t}: {st} - {why}" for t, st, why in blocked))
            n_total = len(pending); self.log(f"{len(specs)} fits requested: {len(states)} verified records reused, {n_total} to run (gpu workers {self.n_gpu}, cpu workers {self.n_cpu})")
            running = {}; failures = []; stop = False; n_done = 0; secs = []; last = time.time(); t_start = time.time()
            def n_run(dev): return sum(1 for r in running.values() if r["spec"]["worker_device"] == dev)
            def poll():
                nonlocal n_done, stop
                for k, r in list(running.items()):
                    rc = r["p"].poll()
                    if rc is None: continue
                    r["lf"].close(); del running[k]; ok, rs = R.verify_record(r["spec"]); wid = {}
                    try: wid = R.jload(os.path.join(r["spec"]["record_dir"], "run_meta.json")).get("identity") or {}
                    except Exception: pass
                    ident_ok = bool(wid.get("pid") == r["p"].pid and (r["identity"].get("starttime") is None or wid.get("starttime") == r["identity"].get("starttime")))
                    if ok and not ident_ok: ok = False; rs = rs + [f"worker identity in run_meta ({wid}) is not the launched process ({r['identity']})"]
                    dec = "done" if (rc == 0 and ok) else "halt_for_review"
                    R.life_append(self.workdir, event="finish", task=k, kind=r["spec"]["kind"], pid=r["p"].pid, identity=r["identity"], argv=r["argv"], cwd=self.workdir, started_utc=r["started_utc"], finished_utc=now_utc(), exit_code=rc, verified=ok, verify_reasons=rs, decision=dec,
                                  record_hashes=(R.record_hashes(r["spec"]) if ok else None), worker_identity=wid, run_dir=os.path.relpath(r["spec"]["record_dir"], self.workdir), runner_pid=os.getpid(), seconds=round(time.time() - r["t0"], 1))
                    if dec == "done": states[k] = "done"; n_done += 1; secs.append(time.time() - r["t0"])
                    else: failures.append(dict(task=k, exit_code=rc, verified=ok, reasons=rs[:5], log=os.path.join(r["spec"]["record_dir"], "train.log"))); stop = True; self.log(f"HALT {k}: exit code {rc}, verified {ok} {rs[:3]}")
            q = list(pending)
            while q or running:
                while q and not stop:
                    nxt = next((s for s in q if n_run(s["worker_device"]) < (self.n_gpu if s["worker_device"] == "gpu" else self.n_cpu)), None)
                    if nxt is None: break
                    q.remove(nxt); running[nxt["task"]] = self._launch(nxt)
                if stop and not running: break
                time.sleep(0.5); poll()
                if self.verbose and time.time() - last > 30:
                    last = time.time(); mean = (sum(secs) / len(secs)) if secs else float("nan"); self.log(f"progress: {n_done}/{n_total} done, {len(running)} running, {len(q)} queued; mean {mean:.1f} s per fit; elapsed {time.time() - t_start:.0f} s")
            if failures: raise FitError("fit(s) failed or left unverifiable records (kept for inspection; nothing was re-run):\n" + "\n".join(f"  {f['task']}: exit {f['exit_code']}, verified {f['verified']} {f['reasons']} (log: {f['log']})" for f in failures))
            if q: raise FitError(f"{len(q)} fits were not launched because of an earlier failure")
            self.log(f"{n_done} fits done in {time.time() - t_start:.0f} s" + (f" (mean {sum(secs) / len(secs):.1f} s per fit)" if secs else ""))
        return states

"""Fit records and the reuse rule (the benchmark's record discipline, bx_common.py, with the review additions of 2026-10-06, rounds 1 and 2).

One directory per fit holds the saved tensors, the result arrays and a run_meta.json written LAST with the md5 of every file, the configuration, the input fingerprint, the
identity of the code that ran (sha256 of the training-relevant modules + library versions) and the process identity (pid, start time, boot id). The worker's run_meta is the
worker's OWN claim. A record is REUSED only on the parent runner's evidence in <workdir>/logs/lifecycle.jsonl, read as a WHOLE history per task:

  done                      exactly one recorded success (a start and its matching finish with exit code 0 and verified=True) and nothing contradicting it afterwards; the record
                            verifies now with the hashes recorded at that finish; the worker identity in run_meta is the process the runner started (pid, start time and boot id
                            where the OS provides them); the recorded code identity is the current one or explicitly accepted for it (code_lineage.json).
  running                   an open attempt whose process is still alive.
  absent                    no record, no event.
  blocked_failed            the last attempt ended with a non-zero exit AND the record is not a complete valid artifact, and no success exists in the history  -> retryable (retry_failed=True)
  blocked_no_lifecycle      a record directory without any lifecycle event that is NOT a complete valid artifact                                                   -> retryable (retry_failed=True)
  blocked_unknown_exit      an open attempt whose process is dead: the exit code is unknown                                                                       -> needs an explicit review (resolve_review)
  blocked_contradictory     evidence that disagrees: a later attempt after a recorded success, a non-zero exit (or an unverified exit 0) with a complete valid
                            artifact, a finish that does not match its start, a valid artifact without lifecycle, incomplete evidence                             -> needs an explicit review; never after a success
  blocked_corrupted_success a recorded success whose files are now damaged or lost                                                                              -> never retrained; restore the original bytes
  blocked_code_changed      a recorded success of another code identity                                                                                         -> accept the lineage or use a new work directory
  blocked_log_damaged       the lifecycle log has an unparsable line: nothing in this work directory is trusted                                                  -> never automatic
  resolved_retrain          an explicit review (resolve_review) decided to retrain a failed / unknown-exit attempt that has no success in its history             -> the runner moves the record aside and retrains

Unit labels are never used as path components directly (safe_unit_name / unit_dir_map)."""
import os, re, sys, json, hashlib
from ._util import jload, jdump, md5_file, sha256_file, now_utc, now_local, proc_identity, pid_alive, sname, versions, fingerprint, ALGORITHM_VERSION, PACKAGE_VERSION

SD_FILES = ["init_state_dict.pt", "final_state_dict.pt", "model_def.json", "result.npz"]
ROUGH_FILES = ["init_state_dict.pt", "final_state_dict.pt", "result.npz"]
REQUIRED_FILES = {"sd": SD_FILES, "rough": ROUGH_FILES}
# modules whose source determines the numerics, the record format or the reuse rule (plotting / data loading / R bridge excluded)
CODE_FILES = ["_util.py", "_vendor/gaston_neural_net.py", "align.py", "features.py", "inputs.py", "network.py", "orient.py", "pipeline.py", "records.py", "rough.py", "runner.py", "select.py", "training.py", "tuning.py", "_worker.py"]
RETRYABLE = ("blocked_failed", "blocked_no_lifecycle")                 # with retry_failed=True the record is moved aside and the fit trained again
REVIEWABLE = ("blocked_unknown_exit", "blocked_contradictory", "blocked_failed", "blocked_no_lifecycle")   # resolve_review may decide 'retrain' (never when a success exists in the history)


class Refuse(Exception):
    """A fit process must stop before training: code 0 = the record is complete and verified (nothing to do); code 6 = refused (foreign / unverified record, lock held)."""
    def __init__(self, code, msg): super().__init__(msg); self.code = code; self.msg = msg


# ---------------------------------------------------------------- code identity and lineage
_CODE = {}
def code_identity():
    """sha256 of the training-relevant package modules + library versions, and one md5 of all of it. Computed once per process."""
    if "id" not in _CODE:
        root = os.path.dirname(os.path.abspath(__file__)); files = {f: sha256_file(os.path.join(root, f)) for f in CODE_FILES}; v = versions()
        _CODE["id"] = dict(files=files, versions=v, md5=fingerprint(dict(files=files, versions=v)))
    return dict(_CODE["id"])


def lineage_path(workdir): return os.path.join(workdir, "code_lineage.json")


def lineage_entries(workdir):
    p = lineage_path(workdir)
    if not os.path.exists(p): return []
    doc = jload(p); return list(doc.get("entries", []))


def code_identity_accepted(workdir, recorded):
    """(ok, why): the recorded identity equals the current one, or code_lineage.json holds an entry accepting exactly (recorded md5 -> CURRENT code md5). An acceptance made for
    an earlier current version does not carry over to a later version."""
    cur = code_identity()
    if not isinstance(recorded, dict) or not recorded.get("md5"): return False, "no code identity recorded"
    if recorded["md5"] == cur["md5"]: return True, "current code"
    for e in lineage_entries(workdir):
        if e.get("from_md5") == recorded["md5"] and e.get("to_md5") == cur["md5"]: return True, f"accepted by code_lineage.json ({recorded['md5']} -> {cur['md5']}): {e.get('reason')}"
    diff = sorted(f for f in set(cur["files"]) | set(recorded.get("files", {})) if cur["files"].get(f) != recorded.get("files", {}).get(f)); dv = sorted(k for k in set(cur["versions"]) | set(recorded.get("versions", {})) if cur["versions"].get(k) != recorded.get("versions", {}).get(k))
    return False, f"code identity {recorded['md5']} differs from the current package {cur['md5']} (files {diff[:6]}, versions {dv[:6]}); no lineage entry {recorded['md5']} -> {cur['md5']}"


def accept_code_lineage(workdir, identity_md5, reason, by=None):
    """Append (never overwrite) an entry declaring that records of the older code identity `identity_md5` may be reused by the CURRENT code identity. A later package version must be
    declared again. The reason is required and stored with the time and the current code identity."""
    if not reason or not str(reason).strip(): raise ValueError("a reason is required")
    p = lineage_path(workdir); doc = jload(p) if os.path.exists(p) else {}; entries = list(doc.get("entries", [])); cur = code_identity()
    entries.append(dict(from_md5=str(identity_md5), to_md5=cur["md5"], reason=str(reason), by=by, accepted_utc=now_utc(), to_versions=cur["versions"], n_prior_entries=len(entries))); jdump(dict(entries=entries, note="append-only; an entry binds one older code identity to one current code identity"), p); return p


# ---------------------------------------------------------------- naming (unit labels are never path components)
_SAFE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.+-]{0,63}$"); _ENCODED = re.compile(r"^u_[0-9a-f]{16}$")
def safe_unit_name(unit):
    """A path-safe directory / task name for a unit label: the label itself when it is plain (and does not look like an encoded name), else 'u_' + md5 prefix. unit_dir_map checks that
    the names of a unit set are unique before any training spec is created."""
    u = str(unit)
    if _SAFE.match(u) and u not in (".", "..") and not _ENCODED.match(u): return u
    return "u_" + hashlib.md5(u.encode("utf-8")).hexdigest()[:16]


def unit_dir_map(units):
    """{directory name: unit label} for a unit set; raises ValueError when two labels would share a directory name."""
    m = {}
    for u in units:
        n = safe_unit_name(u)
        if n in m and m[n] != str(u): raise ValueError(f"unit labels {m[n]!r} and {str(u)!r} would share the directory name {n!r}; rename one of them")
        m[n] = str(u)
    return m


def struct_name(enc, dec): return f"e{sname(enc)}__d{sname(dec)}"
def task_id_sd(enc, dec, kind, fold, seed): return f"sd__{struct_name(enc, dec)}__" + (f"cv_f{int(fold)}_s{int(seed)}" if kind == "cv" else f"full_s{int(seed)}")
def task_id_rough(unit, seed): return f"rough__{safe_unit_name(unit)}__s{int(seed)}"
def record_dir_sd(workdir, enc, dec, kind, fold, seed): return os.path.join(workdir, "fits", struct_name(enc, dec), (f"cv_f{int(fold)}_s{int(seed)}" if kind == "cv" else f"full_s{int(seed)}"))
def record_dir_rough(workdir, unit, seed): return os.path.join(workdir, "rough", safe_unit_name(unit), f"seed{int(seed)}")


# ---------------------------------------------------------------- specs (everything a worker needs; stored in the record and compared at verification)
def sd_spec(workdir, input_file, input_fingerprint, enc, dec, kind, fold, seed, updates_a, updates_b, lr, device, threads, folds_file=None, folds_sha256=None, benchmark_grade=True):
    if kind not in ("full", "cv"): raise ValueError(kind)
    if kind == "cv" and (fold is None or folds_file is None or folds_sha256 is None): raise ValueError("a CV fit needs fold, folds_file and folds_sha256")
    cfg = dict(encoder=[int(x) for x in enc], decoder=[int(x) for x in dec], fit_kind=kind, fold=(None if kind == "full" else int(fold)), seed=int(seed), updates_a=int(updates_a), updates_b=int(updates_b), lr=float(lr), device=str(device), threads=int(threads),
               folds_file=(None if kind == "full" else os.path.abspath(folds_file)), folds_sha256=(None if kind == "full" else folds_sha256), activation="ReLU", optimizer="Adam", weight_decay=0.0, batch="full batch", dtype="float32")
    return dict(kind="sd", task=task_id_sd(enc, dec, kind, fold, seed), record_dir=record_dir_sd(workdir, enc, dec, kind, fold, seed), workdir=os.path.abspath(workdir), input_file=os.path.abspath(input_file), input_fingerprint=input_fingerprint, config=cfg,
                worker_device=("gpu" if device == "cuda" else "cpu"), benchmark_grade=bool(benchmark_grade), algorithm_version=ALGORITHM_VERSION, package_version=PACKAGE_VERSION, code_identity_md5=code_identity()["md5"], required_files=list(SD_FILES))


def rough_spec(workdir, input_file, unit, unit_fingerprint, seed, epochs, S_hidden_list, A_hidden_list, lr, benchmark_grade=True):
    cfg = dict(unit=str(unit), seed=int(seed), epochs=int(epochs), S_hidden_list=[int(x) for x in S_hidden_list], A_hidden_list=[int(x) for x in A_hidden_list], lr=float(lr), optim="adam", activation="ReLU", device="cpu", threads=1, dtype="float32")
    return dict(kind="rough", task=task_id_rough(unit, seed), record_dir=record_dir_rough(workdir, unit, seed), workdir=os.path.abspath(workdir), input_file=os.path.abspath(input_file), input_fingerprint=unit_fingerprint, config=cfg, worker_device="cpu",
                benchmark_grade=bool(benchmark_grade), algorithm_version=ALGORITHM_VERSION, package_version=PACKAGE_VERSION, code_identity_md5=code_identity()["md5"], required_files=list(ROUGH_FILES))


def expected_steps(spec):
    c = spec["config"]; return int(c["epochs"]) if spec["kind"] == "rough" else int(c["updates_a"]) + int(c["updates_b"])


def _same_config(a, b): return json.loads(json.dumps(a, sort_keys=True, default=str)) == json.loads(json.dumps(b, sort_keys=True, default=str))


# ---------------------------------------------------------------- verification of the record content (the worker's claim, checked against the spec)
def verify_record(spec):
    """(ok, reasons). The record verifies only if run_meta says ok for THIS task, input fingerprint, configuration and algorithm version, the code identity is the current one (or
    accepted by lineage), EVERY required file of the kind exists with the md5 the training process wrote, the recorded number of optimizer updates is the required budget, the
    reload check passed, the finiteness flags are consistent, a worker process identity is present and no FIT.lock is left. This is content verification; reuse additionally needs
    the lifecycle evidence (lifecycle_states)."""
    rd = spec["record_dir"]; mp = os.path.join(rd, "run_meta.json"); rs = []
    if not os.path.exists(mp): return False, ["run_meta.json missing"]
    try: m = jload(mp)
    except Exception as e: return False, [f"run_meta unreadable {e!r}"]
    if m.get("status") != "ok": rs.append(f"status={m.get('status')}")
    if m.get("task") != spec["task"] or m.get("kind") != spec["kind"]: rs.append("identity mismatch")
    if m.get("input_fingerprint") != spec["input_fingerprint"]: rs.append("input fingerprint differs (other training arrays, row order or unit order)")
    if not _same_config(m.get("config"), spec["config"]): rs.append("configuration differs from the recorded one")
    if m.get("algorithm_version") != spec["algorithm_version"]: rs.append(f"algorithm version {m.get('algorithm_version')} != {spec['algorithm_version']}")
    ok_code, why = code_identity_accepted(spec["workdir"], m.get("code_identity"))
    if not ok_code: rs.append("code identity: " + why)
    fl = m.get("files") or {}; req = REQUIRED_FILES[spec["kind"]]
    missing = [f for f in req if f not in fl]
    if missing: rs.append(f"required files not recorded: {missing}")
    for f in req:
        fp = os.path.join(rd, f)
        if f not in fl: continue
        if not os.path.exists(fp): rs.append(f"{f} missing")
        elif md5_file(fp) != fl[f]: rs.append(f"{f} hash differs from the recorded one")
    for f, h in fl.items():
        if f in req: continue
        fp = os.path.join(rd, f)
        if not os.path.exists(fp) or md5_file(fp) != h: rs.append(f"{f} missing or hash differs")
    es = expected_steps(spec); ns = m.get("n_optimizer_steps")
    if ns != es: rs.append(f"optimizer updates {ns} != required {es}")
    if not m.get("reload_ok"): rs.append("reload_ok false")
    if spec["kind"] == "sd":
        if not (m.get("finite_ok") or (spec["config"]["fit_kind"] == "cv" and m.get("diverged") is True)): rs.append("neither finite nor recorded as diverged")
        if m.get("anchor_used") is not True or m.get("single_optimizer_across_phases") is not True: rs.append("warm-up flags missing")
    else:
        if not (m.get("finite_ok") or m.get("eligible_for_selection") is False): rs.append("neither finite nor recorded as ineligible")
    if not (isinstance(m.get("identity"), dict) and m["identity"].get("pid")): rs.append("worker process identity missing")
    if os.path.exists(os.path.join(rd, "FIT.lock")): rs.append("FIT.lock present")
    return len(rs) == 0, rs


def record_hashes(spec):
    rd = spec["record_dir"]; m = jload(os.path.join(rd, "run_meta.json")); return dict({f: md5_file(os.path.join(rd, f)) for f in m.get("files", {}) if os.path.exists(os.path.join(rd, f))}, **{"run_meta.json": md5_file(os.path.join(rd, "run_meta.json"))})


def _dir_nonempty(rd): return os.path.isdir(rd) and bool(set(os.listdir(rd)) - {"train.log"})


def _meta_identity(rd):
    try: return jload(os.path.join(rd, "run_meta.json")).get("identity") or {}
    except Exception: return {}


# ---------------------------------------------------------------- lifecycle evidence (append-only) and the reuse rule
def life_path(workdir): return os.path.join(workdir, "logs", "lifecycle.jsonl")


def life_append(workdir, **ev):
    p = life_path(workdir); os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "a", encoding="utf-8") as f: f.write(json.dumps(dict(t_utc=now_utc(), writer_pid=os.getpid(), **ev), default=str) + "\n"); f.flush(); os.fsync(f.fileno())


def read_lifecycle(workdir):
    """All parsable events (with their line number) and the number of unparsable lines (a damaged log)."""
    p = life_path(workdir); evs = []; bad = 0
    if not os.path.exists(p): return evs, bad
    for i, l in enumerate(open(p, encoding="utf-8")):
        if not l.strip(): continue
        try: e = json.loads(l); e["_line"] = i + 1; evs.append(e)
        except Exception: bad += 1
    return evs, bad


def identity_match(a, b):
    """Compare two process identities field by field: pid always; starttime and boot_id must agree when present. A field present on ONE side only is a mismatch (evidence that
    disagrees); a field missing on BOTH sides is accepted as a degraded comparison (an OS without /proc provides none) and reported, never faked. Returns (match, compared fields, reason)."""
    a = a or {}; b = b or {}
    if a.get("pid") is None or b.get("pid") is None: return False, [], "pid missing"
    if a["pid"] != b["pid"]: return False, ["pid"], f"pid {a['pid']} != {b['pid']}"
    fields = ["pid"]; degraded = []
    for k in ("starttime", "boot_id"):
        av, bv = a.get(k), b.get(k)
        if av is None and bv is None: degraded.append(k); continue
        if av is None or bv is None: return False, fields, f"{k} present on one side only"
        fields.append(k)
        if av != bv: return False, fields, f"{k} {av} != {bv}"
    return True, fields, ("" if not degraded else f"degraded comparison: {', '.join(degraded)} not provided by the OS on either side")


_EVENT_FIELDS = ("task", "pid", "identity", "argv", "cwd", "run_dir")
def _event_complete(ev):
    """A start / finish event must carry task, pid, identity (with pid), a non-empty argv list, cwd and run_dir; otherwise the evidence is incomplete."""
    for k in _EVENT_FIELDS:
        v = ev.get(k)
        if v is None or v == "" or v == [] or v == {}: return False, f"{ev.get('event')} event lacks {k}"
    if not isinstance(ev["argv"], list) or not isinstance(ev["identity"], dict) or ev["identity"].get("pid") is None: return False, f"{ev.get('event')} event has an invalid argv / identity"
    return True, ""


def _finish_matches_start(st, fn):
    """A finish event belongs to a start event only if both are complete and task, pid / identity (start time and boot id where present), argv, cwd and run_dir agree. Returns (ok, note)."""
    for ev in (st, fn):
        c, why = _event_complete(ev)
        if not c: return False, why
    ok, fields, why = identity_match(st["identity"], fn["identity"])
    if not ok or fn["pid"] != st["pid"] or st["identity"].get("pid") != st["pid"] or fn["identity"].get("pid") != fn["pid"]: return False, f"finish does not belong to the start: {why or 'pid differs'}"
    for k in ("task", "argv", "cwd", "run_dir"):
        if st[k] != fn[k]: return False, f"finish does not belong to the start: {k} differs"
    return True, why


def task_history(workdir, task):
    """The attempts of one task in order: [dict(start, finish, discarded)]; plus the review / restoration events and the damaged-line count."""
    evs, bad = read_lifecycle(workdir); attempts = []; reviews = []; restores = []; problems = []
    for e in evs:
        if e.get("task") != task: continue
        kind = e.get("event")
        if kind == "start":
            c, why = _event_complete(e)
            if not c: problems.append(f"line {e['_line']}: {why}")
            attempts.append(dict(start=e, finish=None, discarded=None, problem=(None if c else why), note=""))
        elif kind == "finish":
            open_ = [a for a in attempts if a["finish"] is None and a["discarded"] is None]
            if not open_: problems.append(f"finish at line {e['_line']} without an open start"); continue
            a = open_[-1]; ok, why = _finish_matches_start(a["start"], e)
            if not ok: problems.append(f"line {e['_line']}: {why}"); a["problem"] = why
            else: a["note"] = why
            a["finish"] = e
        elif kind == "discarded":
            for a in attempts:
                if a["discarded"] is None: a["discarded"] = e
        elif kind == "review_resolved": reviews.append(e)
        elif kind == "restored": restores.append(e)
    return dict(attempts=attempts, reviews=reviews, restores=restores, problems=problems, damaged_lines=bad, n_events=len([e for e in evs if e.get("task") == task]))


def _is_success(a):
    f = a["finish"]; return bool(f is not None and a["problem"] is None and f.get("exit_code") == 0 and f.get("verified") is True and f.get("record_hashes"))


def lifecycle_states(workdir, specs):
    """{task: (state, why)} for the given specs (see the module docstring for the states)."""
    _, bad = read_lifecycle(workdir); out = {}
    for spec in specs:
        k = spec["task"]; rd = spec["record_dir"]; present = _dir_nonempty(rd)
        if bad: out[k] = ("blocked_log_damaged", f"{bad} unparsable line(s) in logs/lifecycle.jsonl: the evidence of this work directory is not trusted"); continue
        h = task_history(workdir, k); att = h["attempts"]; live = [a for a in att if a["discarded"] is None]
        if h["problems"]: out[k] = ("blocked_contradictory", "; ".join(h["problems"][:3])); continue
        disc_succ = [a for a in att if a["discarded"] is not None and _is_success(a)]
        if disc_succ: out[k] = ("blocked_contradictory", f"a recorded success (finish at line {disc_succ[0]['finish']['_line']}) was moved aside by a 'discarded' event at line {disc_succ[0]['discarded']['_line']}: a success is never discarded; the history stands and nothing is retrained"); continue
        successes = [a for a in live if _is_success(a)]
        if successes:
            s = successes[-1]; later = [a for a in live if a["start"]["_line"] > s["finish"]["_line"]]
            if len(successes) > 1: out[k] = ("blocked_contradictory", f"{len(successes)} recorded successes for one task"); continue
            if later: out[k] = ("blocked_contradictory", f"a new attempt was started at line {later[0]['start']['_line']} after the recorded success (line {s['finish']['_line']}); a success is never retrained and later events must be reviewed"); continue
            if not present: out[k] = ("blocked_corrupted_success", "a recorded success whose record directory is now missing or empty"); continue
            ok, rs = verify_record(spec)
            if not ok:
                only_code = all(r.startswith("code identity") for r in rs)
                out[k] = ("blocked_code_changed", rs[0]) if only_code else ("blocked_corrupted_success", f"a recorded success no longer verifies: {rs[:3]}"); continue
            if s["finish"].get("record_hashes") != record_hashes(spec): out[k] = ("blocked_corrupted_success", "file hashes differ from those recorded at the successful finish"); continue
            m_ok, fields, why = identity_match(s["start"]["identity"], _meta_identity(rd))
            if not m_ok: out[k] = ("blocked_contradictory", f"the worker identity in run_meta is not the process the runner started ({why})"); continue
            wid = s["finish"].get("worker_identity")
            if wid and not identity_match(wid, _meta_identity(rd))[0]: out[k] = ("blocked_contradictory", "the worker identity recorded at finish differs from run_meta"); continue
            notes = [x for x in (s["note"], why) if x]
            out[k] = ("done", "exit 0, verified at finish, record intact, worker identity matches" + (f" [{'; '.join(notes)}]" if notes else "") + (f" [restored: {len(h['restores'])} note(s)]" if h["restores"] else "")); continue
        if not live:
            if not present: out[k] = ("absent", "no record, no live attempt"); continue
            v_ok, _ = verify_record(spec)
            if v_ok: out[k] = ("blocked_contradictory", "a complete valid record without lifecycle evidence of a run in this work directory"); continue
            out[k] = ("blocked_no_lifecycle", "a record directory without lifecycle evidence that is not a complete valid record"); continue
        last = live[-1]; resolved = [r for r in h["reviews"] if r.get("decision") == "retrain" and r["_line"] > last["start"]["_line"]]
        if last["finish"] is None:
            ident = last["start"].get("identity") or {}; alive = pid_alive(last["start"].get("pid", -1)) and (ident.get("starttime") is None or proc_identity(last["start"]["pid"]).get("starttime") == ident.get("starttime"))
            if alive: out[k] = ("running", f"pid {last['start'].get('pid')} still alive"); continue
            if resolved: out[k] = ("resolved_retrain", f"unknown exit reviewed by {resolved[-1].get('reviewer')}: {resolved[-1].get('note')}"); continue
            out[k] = ("blocked_unknown_exit", "a start without a finish event and no live process: the exit code of the worker is unknown; an explicit review (resolve_review) is needed before anything is retrained"); continue
        f = last["finish"]; v_ok, _ = verify_record(spec)
        if resolved: out[k] = ("resolved_retrain", f"reviewed by {resolved[-1].get('reviewer')}: {resolved[-1].get('note')}"); continue
        if f.get("exit_code") == 0 and f.get("verified") is True and not f.get("record_hashes"): out[k] = ("blocked_contradictory", "a finish with exit 0 and verified=True but no record hashes (incomplete evidence)"); continue
        if v_ok: out[k] = ("blocked_contradictory", f"exit code {f.get('exit_code')} (verified at finish: {f.get('verified')}) but the record is a complete valid artifact: evidence disagrees, review needed"); continue
        if f.get("exit_code") == 0: out[k] = ("blocked_contradictory", f"exit 0 but the record did not verify at finish ({f.get('verify_reasons')}): review needed"); continue
        out[k] = ("blocked_failed", f"exit code {f.get('exit_code')}, record not a valid artifact (verified at finish: {f.get('verified')})")
    return out


def resolve_review(workdir, spec, reviewer, note, decision="retrain"):
    """Record an explicit review decision for a blocked task (append-only). 'retrain' is allowed only for blocked_unknown_exit / blocked_contradictory (without any success in the
    history) / blocked_failed / blocked_no_lifecycle with a dead process; a recorded success, a corrupted success, other code, a damaged log or a live worker are refused."""
    if decision != "retrain": raise ValueError("only decision='retrain' is supported")
    if not reviewer or not note: raise ValueError("reviewer and note are required")
    st, why = lifecycle_states(workdir, [spec])[spec["task"]]; h = task_history(workdir, spec["task"])
    if any(_is_success(a) for a in h["attempts"]): raise ValueError(f"{spec['task']}: a recorded success exists in the history (discarded or not); it is never retrained (state {st}: {why})")
    if st not in REVIEWABLE: raise ValueError(f"{spec['task']}: state {st} cannot be resolved by a review ({why})")
    life_append(workdir, event="review_resolved", task=spec["task"], decision=decision, reviewer=str(reviewer), note=str(note), state_before=[st, why], resolver=proc_identity(), resolver_argv=sys.argv); return st


def note_restoration(workdir, spec, note):
    """Append a restoration note for a recorded success whose files were restored to their original bytes (the state must already be 'done' again); the old run_meta is never modified."""
    st, why = lifecycle_states(workdir, [spec])[spec["task"]]
    if st != "done": raise ValueError(f"{spec['task']}: not a verified success now ({st}: {why}); restore the original bytes first")
    life_append(workdir, event="restored", task=spec["task"], note=str(note), record_hashes=record_hashes(spec), resolver=proc_identity()); return st


# ---------------------------------------------------------------- claim / finish (inside the fit process)
def claim(spec):
    """Exclusive claim of the record directory. Raises Refuse(0) when a verified record exists (never re-run) and Refuse(6) for a foreign / unverified record or a held lock."""
    tag = spec["task"]; rd = spec["record_dir"]; ok, rs = verify_record(spec)
    if ok: raise Refuse(0, f"[{tag}] complete and verified -> not re-run")
    if _dir_nonempty(rd): raise Refuse(6, f"[{tag}] the record directory is not empty and does not verify ({rs[:3]}): refusing to overwrite")
    os.makedirs(rd, exist_ok=True); lock = os.path.join(rd, "FIT.lock")
    try: fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError: raise Refuse(6, f"[{tag}] FIT.lock exists: another process owns this fit")
    os.write(fd, json.dumps(dict(**proc_identity(), started_utc=now_utc(), task=tag)).encode()); os.close(fd); return rd, lock


ENV_KEYS = ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "CUBLAS_WORKSPACE_CONFIG", "CUDA_VISIBLE_DEVICES", "PYTHONDONTWRITEBYTECODE"]


def meta_common(spec):
    import socket
    return dict(task=spec["task"], kind=spec["kind"], workdir=spec["workdir"], input_file=spec["input_file"], input_fingerprint=spec["input_fingerprint"], config=spec["config"], algorithm_version=spec["algorithm_version"], package_version=spec["package_version"],
                code_identity=code_identity(), benchmark_grade=spec.get("benchmark_grade", True), host=socket.gethostname(), pid=os.getpid(), identity=proc_identity(), argv=sys.argv, cwd=os.getcwd(), versions=versions(), env={k: os.environ.get(k) for k in ENV_KEYS},
                started=now_local(), started_utc=now_utc(), weights_loaded_before_training=False, optimizer_state_loaded=False)


def finish(spec, rd, lock, meta, files, good, line):
    """Write the record (file md5s first, run_meta last), release the lock. Returns the exit code 0 (usable) / 2 (trained, not usable)."""
    meta.update(status="ok" if good else "failed", files={f: md5_file(os.path.join(rd, f)) for f in files}, finished=now_local(), finished_utc=now_utc()); jdump(meta, os.path.join(rd, "run_meta.json")); os.remove(lock)
    print(f"[{spec['task']}] {meta['status']} {line}", flush=True); return 0 if good else 2


def fail(spec, rd, lock, meta, e):
    import traceback
    meta.update(status="failed", error=repr(e), traceback=traceback.format_exc(), finished=now_local(), finished_utc=now_utc(), reload_ok=False, finite_ok=False); jdump(meta, os.path.join(rd, "run_meta.json"))
    if os.path.exists(lock): os.remove(lock)
    print(f"[{spec['task']}] FAILED {e!r}", flush=True); traceback.print_exc(); return 1

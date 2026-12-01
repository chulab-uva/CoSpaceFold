"""CoSpaceFold - the orchestrator. One dataset in, one shared depth axis (isodepth) across all tissue units out. No reference cell type is needed (cospacefold 0.2).

    import cospacefold as cf
    run = cf.CoSpaceFold(data, workdir="runs/skin").fit()             # default: the fixed S1 procedure
    run = cf.CoSpaceFold(data, workdir="runs/skin").fit(tune=True)    # auto: + the staged 5-fold structure scan (S1 tuned)
    run.isodepth            # pandas Series on the barcodes: global rank (rank - 1) / (N - 1) of the oriented depth
    run.depth_oriented      # the raw depth after at most one whole-dataset flip (towards the run's own anchor)
    run.depth_raw           # the network output of the selected seed
    run.anchor              # the reference-free spectral anchor (rank-uniform) the warm-up used
    run.selected, run.seed_table, run.cv_table, run.folds, run.config, run.info, run.summary()

`data` is a SpatialData (raw counts + coordinates + cell-type fractions: the whole pipeline runs), a PreparedFeatures (stage 1 done elsewhere: rough axes, feature selection,
alignment and the final network run here) or a FinalInput (only the final network runs). Stages are cached in `workdir` and verified by content before reuse; results of
other inputs, another configuration or another algorithm version are never overwritten or reused (CacheMismatchError): use a new work directory.

Procedure (the budgets of the S1 row of the 2026-10-05 benchmark; alignment and orientation reference-free since 0.2): per-unit rough axis (GASTON network [20,20]/[10],
10000 Adam updates, seeds 0-2, best by the final training loss) -> lateral coordinate -> permutation-MI feature selection on the plain within-unit rank of the rough axis
(150 permutations, median advantage >= 0.10, vote >= floor(0.95 n_units)) -> exact spectral alignment (align.spectral_align: projection onto the per-unit affine span +
leading singular vector; signed per-unit slopes; global sign by the loading convention) -> final network (encoder [64,64,64] on coordinates + unit one-hot -> 1-D depth; pure
shared decoder [20,20]; 3000 anchor warm-up updates + 6000 joint updates with ONE Adam, lr 0.001, full batch, float32; seeds 0-29 from fresh random weights; selected seed =
minimum training MSE of the final weights, ties -> lowest seed) -> at most one whole-dataset flip so that the axis runs with the run's own anchor -> global rank.
`fit(tune=True)` replaces the fixed structure by the staged 5-fold scan of tuning.py (20 encoders x 15 decoders, stages A-D, seeds 0-2) and then trains the same 30 seeds at
the locked structure. The warm-up is mandatory. The global direction of every result is a mathematical convention (the anchor's loading sign), not an anatomical orientation."""
import os, sys, time, warnings
import numpy as np, pandas as pd
from . import features as _feat, select as _sel, align as _align, network as _net, rough as _rg, tuning as _tune, orient as _ori, records as R
from .runner import Runner
from .inputs import PreparedFeatures, FinalInput
from .data import SpatialData
from .training import unit_fingerprint
from ._util import (jload, jdump, sha256_file, md5_array, md5_state, now_utc, versions, uni, natural_sorted, fingerprint, CoSpaceFoldError, CacheMismatchError, ALGORITHM_VERSION, PACKAGE_VERSION,
                    LEGACY_ALGORITHM_VERSIONS, LegacyOrientationWarning)

S1_DEFAULTS = dict(
    encoder=[64, 64, 64], decoder=[20, 20], seeds=list(range(30)), warmup_updates=3000, joint_updates=6000, lr=0.001,
    rough_updates=10000, rough_seeds=[0, 1, 2], rough_S_hidden=[20, 20], rough_A_hidden=[10], rough_lr=0.001, n_gene_pc=5, n_cell_pc=5,
    mi_perm=150, mi_dfloor=0.10, mi_vote_frac=0.95,
    cv_folds=5, cv_seeds=[0, 1, 2], encoders=[list(e) for e in _tune.ENCODERS], decoders=[list(d) for d in _tune.DECODERS], scan_decoder=[20, 20],
    threads=2, n_gpu_workers=6, n_cpu_workers=6, mi_procs=6)
_EXEC_KEYS = ("n_gpu_workers", "n_cpu_workers", "mi_procs")          # execution settings: not part of the cache identity
_STRUCT_KEYS = ("encoder", "decoder")                                  # the final structure is part of each fit record and result directory, not of the work-directory identity
_BUDGET_KEYS = ("warmup_updates", "joint_updates", "rough_updates", "mi_perm", "cv_folds")
_REMOVED = {          # keywords of cospacefold 0.1 that 0.2 refuses explicitly (never ignored silently)
    "ref_celltype": "ref_celltype was removed in cospacefold 0.2.0: the alignment is reference-free (exact spectral solution, signed per-unit slopes) and the global direction of the axis is a "
                    "mathematical convention, not a biological orientation, so no cell type is needed or used",
    "ref_high": "ref_high was removed in cospacefold 0.2.0 together with ref_celltype: no reference cell type orients the per-unit axes, the anchor or the final axis",
    "als_iters": "als_iters was removed in cospacefold 0.2.0: the alignment is the exact spectral solution (no iteration, no initial value); the 0.1 iteration survives only as align.legacy_als_align for audits"}


def _lst(x): return [int(v) for v in x]


class CoSpaceFold:
    def __init__(self, data, workdir, unit_order=None, device=None, verbose=True, allow_reduced_budget=False, **options):
        removed = [k for k in _REMOVED if k in options]
        if removed: raise TypeError("; ".join(_REMOVED[k] for k in removed) + ". Results of cospacefold 0.1 are still read, as stored, by cospacefold.load_run. To orient the final OUTPUT by a reference cell type "
                                    "after fitting (output only; alignment and training unchanged), use run.orient_output(reference_celltype=<name>, reference_high=<True|False>). See MIGRATION_0.2_zh.md")
        bad = sorted(set(options) - set(S1_DEFAULTS))
        if bad: raise TypeError(f"unknown option(s) {bad}; valid: {sorted(S1_DEFAULTS)}")
        cfg = {k: (list(v) if isinstance(v, (list, tuple)) else v) for k, v in S1_DEFAULTS.items()}; cfg.update({k: (list(v) if isinstance(v, (list, tuple, range)) else v) for k, v in options.items()})
        for k in ("encoder", "decoder", "rough_S_hidden", "rough_A_hidden", "scan_decoder", "seeds", "rough_seeds", "cv_seeds"): cfg[k] = _lst(cfg[k])
        cfg["encoders"] = [_lst(e) for e in cfg["encoders"]]; cfg["decoders"] = [_lst(d) for d in cfg["decoders"]]
        for k in ("warmup_updates", "joint_updates", "rough_updates", "mi_perm", "cv_folds", "threads", "n_gene_pc", "n_cell_pc") + _EXEC_KEYS: cfg[k] = int(cfg[k])
        if cfg["warmup_updates"] < 1: raise ValueError(f"warmup_updates={cfg['warmup_updates']}: CoSpaceFold always warms up on the anchor (3000 updates in the reference procedure); a disabled or zero warm-up is not a supported variant")
        if cfg["joint_updates"] < 1 or cfg["rough_updates"] < 1 or cfg["mi_perm"] < 1: raise ValueError("joint_updates, rough_updates and mi_perm must be >= 1")
        if not cfg["seeds"] or len(set(cfg["seeds"])) != len(cfg["seeds"]) or not cfg["rough_seeds"] or len(set(cfg["rough_seeds"])) != len(cfg["rough_seeds"]) or not cfg["cv_seeds"]: raise ValueError("seeds, rough_seeds and cv_seeds must be non-empty lists of distinct integers")
        if not cfg["encoder"] or not cfg["rough_S_hidden"] or not cfg["rough_A_hidden"] or any(x < 1 for x in cfg["encoder"] + cfg["decoder"]): raise ValueError("encoder must have >= 1 hidden layer; hidden sizes must be positive (the empty decoder [] is a linear decoder)")
        if cfg["cv_folds"] < 2 or not cfg["encoders"] or not cfg["decoders"] or any(len(e) < 1 or len(e) > 3 for e in cfg["encoders"]) or any(len(d) > 3 for d in cfg["decoders"]): raise ValueError("cv_folds >= 2; candidate encoders need 1-3 hidden layers, decoders 0-3")
        if list(cfg["scan_decoder"]) not in cfg["decoders"]: raise ValueError("scan_decoder must be one of the candidate decoders")
        if not (0 < cfg["mi_vote_frac"] <= 1) or cfg["lr"] <= 0 or cfg["threads"] < 1: raise ValueError("mi_vote_frac in (0, 1], lr > 0, threads >= 1")
        reduced = any(cfg[k] < S1_DEFAULTS[k] for k in _BUDGET_KEYS) or len(cfg["seeds"]) < len(S1_DEFAULTS["seeds"]) or len(cfg["rough_seeds"]) < len(S1_DEFAULTS["rough_seeds"]) or len(cfg["cv_seeds"]) < len(S1_DEFAULTS["cv_seeds"])
        self.benchmark_grade = bool(all(cfg[k] == S1_DEFAULTS[k] for k in S1_DEFAULTS if k not in _EXEC_KEYS + ("threads",)))
        if reduced and not allow_reduced_budget: raise ValueError("a training budget below the reference procedure (3000 + 6000 updates, 10000 rough updates, 30 seeds, 3 rough seeds, 150 permutations, 5 folds x 3 seeds) needs allow_reduced_budget=True; such runs are not benchmark-grade and are marked so in every record")
        self.cfg = cfg; self.verbose = bool(verbose); self.workdir = os.path.abspath(workdir); os.makedirs(self.workdir, exist_ok=True)
        import torch
        if device is None: device = "cuda" if torch.cuda.is_available() else "cpu"
        if device not in ("cuda", "cpu"): raise ValueError("device must be 'cuda' or 'cpu'")
        if device == "cuda" and not torch.cuda.is_available(): raise ValueError("device='cuda' requested but CUDA is not available")
        if device == "cpu" and self.verbose: print("note: training on the CPU; results are deterministic on this machine but not bitwise comparable with GPU fits of the same seeds", flush=True)
        self.device = device
        # ---- data dispatch (no orientation reference in 0.2: cell-type fractions remain features, never an orientation rule)
        if isinstance(data, SpatialData): self.mode = "raw"; labels = data.unit
        elif isinstance(data, PreparedFeatures): self.mode = "features"; labels = data.unit
        elif isinstance(data, FinalInput): self.mode = "final"; labels = data.unit
        else: raise TypeError("data must be a SpatialData (raw), a PreparedFeatures or a FinalInput")
        self.data = data
        if self.mode == "final" and data.legacy_orientation is not None:
            lo = data.legacy_descriptor()
            warnings.warn(f"the final input carries cospacefold 0.1 orientation metadata (ref_celltype={lo['ref_celltype']!r}, ref_high={lo['ref_high']}); it is ignored: the final axis is oriented to the "
                          "input's own anchor zt (whose direction is whatever the program that produced the file gave it)", LegacyOrientationWarning, stacklevel=2)
        # ---- unit order
        if self.mode == "final":
            if unit_order is not None and [str(u) for u in unit_order] != data.unit_order: raise ValueError("unit_order differs from the one-hot column order of the final input")
            self.unit_order = list(data.unit_order)
        else:
            present = natural_sorted(labels)
            if unit_order is None: self.unit_order = present
            else:
                uo = [str(u) for u in unit_order]
                if len(set(uo)) != len(uo) or sorted(uo) != sorted(present): raise ValueError(f"unit_order must list every unit label exactly once; data has {present}, got {uo}")
                self.unit_order = uo
        for u in self.unit_order:
            if int((labels == u).sum()) < 2: raise ValueError(f"unit '{u}' has fewer than 2 spots")
        self.unit_dirs = R.unit_dir_map(self.unit_order)          # raises on a directory-name collision before any spec exists
        # the work-directory identity: the COMPLETE input identity (every array, incl. exported fields), unit order, device, configuration, algorithm and code identity, library versions.
        # A work directory of cospacefold 0.1 records another algorithm_version (and ref_celltype / ref_high): it is refused, never reused (results stay readable by load_run).
        self._manifest = dict(mode=self.mode, input_md5=data.md5s(), input_identity=(data.identity() if self.mode == "final" else fingerprint(data.md5s())), unit_order=self.unit_order, device=self.device,
                              config={k: v for k, v in cfg.items() if k not in _EXEC_KEYS + _STRUCT_KEYS}, alignment=_align.METHOD, orientation=_ori.RULE, algorithm_version=ALGORITHM_VERSION, versions=versions(), code_identity_md5=R.code_identity()["md5"])
        self.result = None; self.structure = None; self.tuned = None; self.final_input = None; self._results_dir = None

    # ------------------------------------------------------------------ helpers
    def _log(self, m):
        if self.verbose: print(f"[cospacefold] {m}", flush=True)
    def _p(self, *a): return os.path.join(self.workdir, *a)
    def _runner(self): return Runner(self.workdir, self.cfg["n_gpu_workers"], self.cfg["n_cpu_workers"], python=sys.executable, verbose=self.verbose)

    def _check_manifest(self):
        """The work directory belongs to exactly one input identity / configuration / code identity. Any difference refuses (CacheMismatchError); a different code identity or library
        version is accepted only when it is listed in <workdir>/code_lineage.json (accept_code_lineage) - never silently."""
        p = self._p("manifest.json")
        if os.path.exists(p):
            old = jload(p); cur = jload_roundtrip(self._manifest)
            diff = [k for k in cur if k not in ("code_identity_md5", "versions") and old.get(k) != cur[k]]
            if diff: raise CacheMismatchError(f"work directory {self.workdir} was created for other inputs / settings; differing fields: {diff}. Results are never overwritten: use a new work directory")
            if old.get("code_identity_md5") != cur["code_identity_md5"] or old.get("versions") != cur["versions"]:
                ok, why = R.code_identity_accepted(self.workdir, dict(md5=old.get("code_identity_md5"), files={}, versions=old.get("versions") or {}))
                if not ok: raise CacheMismatchError(f"work directory {self.workdir} was created by another version of the package code or of its libraries (recorded code identity {old.get('code_identity_md5')}, current {cur['code_identity_md5']}; recorded versions {old.get('versions')}). "
                                                    "Cached fits are not reused silently: use a new work directory, or - after checking that the training numerics are unchanged - cospacefold.accept_code_lineage(workdir, recorded_md5, reason)")
                self._log(f"manifest: code identity {old.get('code_identity_md5')} {why}")
        else: jdump(dict(self._manifest, created_utc=now_utc(), package_version=PACKAGE_VERSION, code_identity=R.code_identity()), p)

    # ------------------------------------------------------------------ upstream only
    def prepare(self, retry_failed=False):
        """Run (or reuse) everything before the final network - features (raw data), rough axes, feature selection, the reference-free spectral anchor - and return the FinalInput (also saved as <workdir>/final_input.npz)."""
        self._check_manifest()
        if self.mode == "raw": feats = self._stage_features()
        elif self.mode == "features": feats = self.data
        else: feats = None
        self.final_input = self._stage_upstream(feats, retry_failed) if feats is not None else self._stage_final_input(); return self.final_input

    def cv_fits(self, combos, seeds=None, folds=None, retry_failed=False):
        """Train (or reuse) the cross-validation fits of the given (encoder, decoder) pairs for the given seeds / folds (defaults: cv_seeds, all folds) and return their records
        [(encoder, decoder, seed, fold, run_meta dict)]. The fold rule and the fit procedure are those of fit(tune=True); this does not lock a structure."""
        fi = self.prepare(retry_failed); c = self.cfg; seeds = c["cv_seeds"] if seeds is None else [int(s) for s in seeds]; folds = list(range(c["cv_folds"])) if folds is None else [int(f) for f in folds]; fp, fsha, _ = self.folds_file(fi)
        specs = [self._sd_spec(fi, list(e), list(d), "cv", f, s, fp, fsha) for e, d in combos for s in seeds for f in folds]; states = self._runner().run(specs, retry_failed); out = []
        for sp in specs:
            if states.get(sp["task"]) not in ("done", "reused"): raise CoSpaceFoldError(f"{sp['task']}: no reusable record after the run")
            out.append((sp["config"]["encoder"], sp["config"]["decoder"], sp["config"]["seed"], sp["config"]["fold"], jload(os.path.join(sp["record_dir"], "run_meta.json"))))
        return out

    # ------------------------------------------------------------------ fit
    def fit(self, tune=False, retry_failed=False):
        """Run (or resume from verified caches) the whole procedure. tune=False: the fixed structure (encoder / decoder options; default [64,64,64] / [20,20]).
        tune=True: the staged 5-fold structure scan first, then the same 30 seeds at the locked structure. retry_failed=True moves incomplete fit records aside before retraining them."""
        t_all = time.time(); timing = {}; self._check_manifest()
        if self.mode == "raw": t0 = time.time(); feats = self._stage_features(); timing["features_s"] = round(time.time() - t0, 1)
        elif self.mode == "features": feats = self.data
        else: feats = None
        t0 = time.time(); fi = self._stage_upstream(feats, retry_failed) if feats is not None else self._stage_final_input(); timing["upstream_s"] = round(time.time() - t0, 1); self.final_input = fi
        if tune: t0 = time.time(); enc, dec, scan = self._stage_scan(fi, retry_failed); timing["scan_s"] = round(time.time() - t0, 1)
        else: enc, dec, scan = self.cfg["encoder"], self.cfg["decoder"], None
        t0 = time.time(); self._stage_final(fi, enc, dec, retry_failed, tuned=bool(tune), scan=scan, timing=timing); timing["final_s"] = round(time.time() - t0, 1); timing["total_s"] = round(time.time() - t_all, 1)
        ptr = jload(self._p("RESULT.json")) if os.path.exists(self._p("RESULT.json")) else {}
        ptr["tuned" if tune else "default"] = dict(structure=dict(encoder=enc, decoder=dec), results_dir=os.path.relpath(self._results_dir, self.workdir), written_utc=now_utc(), timing=timing); jdump(ptr, self._p("RESULT.json"))
        rj = jload(os.path.join(self._results_dir, "result.json")); rj["timing"] = timing; jdump(rj, os.path.join(self._results_dir, "result.json")); self._write_result_manifest(self._results_dir)
        self._load_result(self._results_dir); self._log(f"done: structure {enc} / {dec}, selected seed {self.selected['seed']} (criterion {self.selected['criterion']:.6f}), {timing}")
        return self

    # ------------------------------------------------------------------ stage 1: features (raw data only)
    def _stage_features(self):
        p = self._p("features.npz"); lock = self._p("features_lock.json"); d = self.data
        if os.path.exists(lock):
            lk = jload(lock)
            if lk["data_md5"] != d.md5s() or lk["unit_order"] != self.unit_order: raise CacheMismatchError("features in this work directory were computed from other data")
            if not os.path.exists(p) or sha256_file(p) != lk["file_sha256"]: raise CacheMismatchError("features.npz changed or vanished since its lock was written")
            feats = PreparedFeatures.from_npz(p, note="cached stage-1 features of this work directory")
            if feats.md5s() != lk["features_md5"]: raise CacheMismatchError("features.npz changed since it was written")
            self._log("features: reused the cached stage-1 features"); return feats
        t0 = time.time(); feats = _feat.compute_features(d, units=self.unit_order, verbose=self.verbose); feats.to_npz(p)
        jdump(dict(data_md5=d.md5s(), unit_order=self.unit_order, features_md5=feats.md5s(), provenance=feats.provenance, seconds=round(time.time() - t0, 1), created_utc=now_utc(), file_sha256=sha256_file(p)), lock); return feats

    # ------------------------------------------------------------------ stage 2 + 3: rough axes -> selection -> alignment -> FinalInput
    def _upstream_config(self):
        c = self.cfg; return dict(rough_updates=c["rough_updates"], rough_seeds=c["rough_seeds"], rough_S_hidden=c["rough_S_hidden"], rough_A_hidden=c["rough_A_hidden"], rough_lr=c["rough_lr"], n_gene_pc=c["n_gene_pc"], n_cell_pc=c["n_cell_pc"],
                                  mi_perm=c["mi_perm"], mi_dfloor=c["mi_dfloor"], mi_vote_frac=c["mi_vote_frac"], mi_rank="uni(z_raw) per unit, no reference flip", alignment=_align.METHOD, sign_rule=_align.SIGN_RULE,
                                  algorithm_version=ALGORITHM_VERSION, unit_order=self.unit_order)

    def _stage_upstream(self, feats, retry_failed):
        up = self._p("upstream"); os.makedirs(up, exist_ok=True); lock = os.path.join(up, "upstream_lock.json"); fi_path = self._p("final_input.npz"); ucfg = self._upstream_config(); c = self.cfg
        if os.path.exists(lock):
            lk = jload(lock)
            if lk["features_md5"] != feats.md5s() or jload_roundtrip(lk["config"]) != jload_roundtrip(ucfg): raise CacheMismatchError("the upstream (rough axes / selection / anchor) in this work directory belongs to other features or other upstream settings")
            bad = [f for f, h in lk["files"].items() if not os.path.exists(os.path.join(up, f)) or sha256_file(os.path.join(up, f)) != h]
            if bad or not os.path.exists(fi_path) or sha256_file(fi_path) != lk["final_input_sha256"]: raise CacheMismatchError(f"upstream files changed or vanished since the upstream lock was written: {bad + ([] if (os.path.exists(fi_path) and sha256_file(fi_path) == lk['final_input_sha256']) else ['final_input.npz'])}")
            fi = FinalInput.from_npz(fi_path, note="cached upstream of this work directory")
            if fi.identity() != lk["final_input_identity"]: raise CacheMismatchError("final_input.npz does not match the identity recorded in the upstream lock")
            rough_specs = [R.rough_spec(self.workdir, os.path.join(up, "rough_inputs.npz"), u, lk["unit_fingerprints"][u], s, c["rough_updates"], c["rough_S_hidden"], c["rough_A_hidden"], c["rough_lr"], self.benchmark_grade) for u in self.unit_order for s in c["rough_seeds"]]
            st = R.lifecycle_states(self.workdir, rough_specs); notdone = {k: v for k, v in st.items() if v[0] != "done"}
            if notdone: raise CacheMismatchError(f"the rough-axis records behind the cached upstream are not all reusable by lifecycle evidence: {dict(list(notdone.items())[:3])}")
            self._log("upstream: reused the cached rough axes, selection and anchor (files, final input and rough records verified)"); return fi
        t00 = time.time(); units = self.unit_order; unit = feats.unit; bc = feats.bc; xy = feats.xy; ctn = feats.ctnames; genePC = feats.genePC; cellPC = feats.cellPC; ctfrac = feats.ctfrac
        if genePC.shape[1] < c["n_gene_pc"] or cellPC.shape[1] < c["n_cell_pc"]: raise CoSpaceFoldError(f"the features have {genePC.shape[1]} gene PCs / {cellPC.shape[1]} cell-type PCs; the rough-axis input needs {c['n_gene_pc']} + {c['n_cell_pc']}")
        jdump(R.unit_dir_map(units), self._p("rough", "UNIT_DIRS.json"))          # unit labels are never used as path components directly; the map is unique (checked) or this raises
        zin = np.column_stack([genePC[:, :c["n_gene_pc"]], cellPC[:, :c["n_cell_pc"]]]).astype(np.float32)
        arr = {}
        for u in units:
            rows = np.where(unit == u)[0]; S, scl, feat = _rg.rough_input(xy[rows], zin[rows])
            arr.update({f"{u}__xy_raw": np.asarray(xy[rows], np.float64), f"{u}__S": S, f"{u}__scaler_mean": scl.mean_.astype(np.float64), f"{u}__scaler_scale": scl.scale_.astype(np.float64), f"{u}__feat": feat, f"{u}__rows": rows.astype(np.int64), f"{u}__bc": bc[rows]})
        ri_path = os.path.join(up, "rough_inputs.npz"); np.savez_compressed(ri_path, units=np.array(units), bc_upstream=bc, unit_upstream=unit, **arr); Z = np.load(ri_path, allow_pickle=True)
        specs = [R.rough_spec(self.workdir, ri_path, u, unit_fingerprint(Z, u), s, c["rough_updates"], c["rough_S_hidden"], c["rough_A_hidden"], c["rough_lr"], self.benchmark_grade) for u in units for s in c["rough_seeds"]]
        self._log(f"upstream: {len(specs)} rough-axis fits ({len(units)} units x seeds {c['rough_seeds']}, {c['rough_updates']} updates each, CPU)"); t0 = time.time(); rstates = self._runner().run(specs, retry_failed); t_rough = time.time() - t0
        Z3 = {}; W3 = {}; info = {}; ufp = {u: unit_fingerprint(Z, u) for u in units}
        for u in units:
            rows = []
            for s in c["rough_seeds"]:
                sp = R.rough_spec(self.workdir, ri_path, u, ufp[u], s, c["rough_updates"], c["rough_S_hidden"], c["rough_A_hidden"], c["rough_lr"], self.benchmark_grade)
                if rstates.get(sp["task"]) not in ("done", "reused"): raise CoSpaceFoldError(f"{sp['task']}: no reusable record after the run")
                m = jload(os.path.join(sp["record_dir"], "run_meta.json"))
                rows.append(dict(seed=int(s), criterion=(float(m["mse_criterion"]) if m["criterion_finite"] else float("nan")), eligible=bool(m["eligible_for_selection"]), final_state_md5=m["final_state_md5"], init_state_md5=m["init_state_md5"], n_optimizer_steps=int(m["n_optimizer_steps"]), train_seconds=m["train_seconds"], record_dir=os.path.relpath(sp["record_dir"], self.workdir)))
            s3, c3, t3 = _sel.best_seed(rows, c["rough_seeds"]); r = np.load(os.path.join(R.record_dir_rough(self.workdir, u, s3), "result.npz"), allow_pickle=True); z_raw = r["z_raw"]; grad = r["grad_xy"]          # z_raw stays float32 (its stored dtype): float32 ranks, as in the benchmark
            if not np.array_equal(r["bc"].astype(str), Z[f"{u}__bc"].astype(str)): raise CoSpaceFoldError(f"{u}: rough record rows differ from the rough input")
            xyu = Z[f"{u}__xy_raw"]; w = _sel.lateral_w(xyu, grad)
            z3 = _sel.rank_axis(z_raw)                                                              # 0.2: the plain rank of the raw rough axis; no per-unit reference flip
            Z3[u] = z3; W3[u] = w; info[u] = dict(candidates=rows, n_eligible=int(sum(x["eligible"] for x in rows)), selected_seed=int(s3), criterion=c3, n_tied=int(t3), n_spots=int(len(z_raw)), rank_dtype=str(z3.dtype))
        fv, fnames = _sel.universe(genePC, ctfrac, ctn); t0 = time.time(); SEL = _sel.mi_select(fv, fnames, unit, units, Z3, W3, c["mi_perm"], c["mi_dfloor"], c["mi_vote_frac"], c["mi_procs"]); t_mi = time.time() - t0
        nsel = len(SEL["selPC"]) + len(SEL["selCT"]); self._log(f"upstream: MI selection kept {len(SEL['selPC'])} gene PCs + {len(SEL['selCT'])} cell types (vote threshold {int(SEL['thr'])}/{len(units)}, {t_mi:.0f} s)")
        if nsel < 2: raise CoSpaceFoldError(f"only {nsel} feature(s) passed the MI selection; at least 2 are needed (check the rough axes and the unit definitions)")
        A, Fm, names = _sel.build_targets(genePC, ctfrac, ctn, SEL["selPC"], SEL["selCT"]); z3 = _sel.unit_standardise(Z3, unit, units)
        with warnings.catch_warnings(record=True) as aw:
            warnings.simplefilter("always"); AL = _align.spectral_align(Fm, z3, unit, units, feature_names=names)
        for x in aw: warnings.warn_explicit(x.message, x.category, x.filename, x.lineno)          # re-emitted to the caller and recorded in upstream.json
        iso, alpha, beta, a, b, mse, dg = AL["iso"], AL["alpha"], AL["beta"], AL["a"], AL["b"], AL["mse"], AL["diagnostics"]; zt = np.ascontiguousarray(AL["zt"], np.float32); A = np.ascontiguousarray(A, np.float32)
        co, Bm, ctr, scl = _align.unit_coords(xy, unit, units)
        fi = FinalInput(A=A, zt=zt, co=co, Bm=Bm, bc=bc, unit=unit, unit_order=units, xy=xy, slide=feats.slide, feature_names=names, iso_anchor=iso, block=["genePC"] * len(SEL["selPC"]) + ["ctfrac"] * len(SEL["selCT"]),
                        provenance=dict(kind="computed by cospacefold (rough axes -> MI selection -> reference-free spectral anchor)", features=feats.provenance, features_md5=feats.md5s(), upstream_config=ucfg, algorithm_version=ALGORITHM_VERSION, package_version=PACKAGE_VERSION))
        fi.to_npz(fi_path); np.savez_compressed(os.path.join(up, "selection.npz"), **SEL, **{f"z_{u}": Z3[u] for u in units}, **{f"w_{u}": W3[u] for u in units})
        np.savez_compressed(os.path.join(up, "anchor.npz"), iso_anchor=iso, zt=zt, d=AL["d"], alpha=np.array([alpha[u] for u in units]), beta=np.array([beta[u] for u in units]), a=a, b=b, mse=mse, singular_values=np.array(dg["singular_values"]),
                            sign_feature_index=np.int64(dg["sign_feature_index"]), bc=bc, units=np.array(units), z_unit_standardised=z3, feature_names=np.array(names), method=np.array(_align.METHOD), algorithm_version=np.array(ALGORITHM_VERSION))
        doc = dict(config=ucfg, units=info, rough=dict(rule="per unit the best of the rough seeds by the final-weight training loss, exact ties -> lowest seed", seconds=round(t_rough, 1), n_fits=len(specs)),
                   selection=dict(vote_threshold_units=int(SEL["thr"]), perm=int(SEL["perm"]), dfloor=float(SEL["dfloor"]), vote_frac=float(SEL["vote_frac"]), selPC=[str(x) for x in SEL["selPC"]], selCT=[str(x) for x in SEL["selCT"]], seconds=round(t_mi, 1), universe=fnames,
                                  rank="uni(z_raw) per unit (float32 ranks of the raw rough axis), no reference flip"),
                   anchor=dict(method=_align.METHOD, sign_rule=_align.SIGN_RULE, mse=float(mse), alpha={u: float(alpha[u]) for u in units}, beta={u: float(beta[u]) for u in units}, n_negative_beta=int(sum(beta[u] < 0 for u in units)),
                               diagnostics=dg, alignment_warnings=[str(x.message) for x in aw], zt_mean=float(zt.mean()), zt_sd=float(zt.std()),
                               note="d = alpha_u + beta_u * z exactly; (a, b) are the least-squares loadings of that d; the global direction is the loading-sign convention, not an anatomical orientation"),
                   coordinates=dict(rule="per unit: subtract the centre, multiply by 1 / RMS radius; one-hot over unit_order", ctr={u: [float(x) for x in ctr[u]] for u in units}, scl={u: float(scl[u]) for u in units}), n_features=int(A.shape[1]), feature_names=names, n_spots=int(len(bc)), seconds=round(time.time() - t00, 1), versions=versions(), created_utc=now_utc())
        jdump(doc, os.path.join(up, "upstream.json"))
        jdump(dict(features_md5=feats.md5s(), config=ucfg, final_input_fingerprint=fi.fingerprint(), final_input_identity=fi.identity(), unit_fingerprints=ufp, unit_dirs=R.unit_dir_map(units), files={f: sha256_file(os.path.join(up, f)) for f in ("rough_inputs.npz", "selection.npz", "anchor.npz", "upstream.json")},
                   final_input_sha256=sha256_file(fi_path), code_identity_md5=R.code_identity()["md5"], locked_at_utc=now_utc()), lock)
        self._log(f"upstream: {A.shape[1]} target features, spectral anchor mse {mse:.4f} (lambda2/lambda1 {dg['lambda2_over_lambda1']:.4f}, sign by '{dg['sign_feature_name']}'), selected rough seeds {[info[u]['selected_seed'] for u in units]} ({time.time() - t00:.0f} s)"); return fi

    def _stage_final_input(self):
        p = self._p("final_input.npz"); lock = self._p("final_input_lock.json"); d = self.data
        if os.path.exists(lock):
            lk = jload(lock)
            if lk["identity"] != d.identity(): raise CacheMismatchError("final_input.npz in this work directory belongs to another input (training arrays, row order, coordinates, labels or names differ)")
            if not os.path.exists(p) or sha256_file(p) != lk["file_sha256"]: raise CacheMismatchError("final_input.npz changed or vanished since it was written")
            fi = FinalInput.from_npz(p, note="cached final input of this work directory")
            if fi.identity() != lk["identity"]: raise CacheMismatchError("final_input.npz does not match the identity recorded in its lock")
            return d
        d.to_npz(p); jdump(dict(identity=d.identity(), fingerprint=d.fingerprint(), md5=d.md5s(), provenance=d.provenance, file_sha256=sha256_file(p), created_utc=now_utc()), lock); return d

    # ------------------------------------------------------------------ specs of final-network fits
    def _sd_spec(self, fi, enc, dec, kind, fold, seed, folds_file=None, folds_sha256=None):
        c = self.cfg; return R.sd_spec(self.workdir, self._p("final_input.npz"), fi.fingerprint(), enc, dec, kind, fold, seed, c["warmup_updates"], c["joint_updates"], c["lr"], self.device, c["threads"], folds_file, folds_sha256, self.benchmark_grade)

    # ------------------------------------------------------------------ tune=True: the staged scan
    def _scan_config(self):
        c = self.cfg; return dict(cv_folds=c["cv_folds"], cv_seeds=c["cv_seeds"], encoders=c["encoders"], decoders=c["decoders"], scan_decoder=c["scan_decoder"], default_encoder=c["encoder"], default_decoder=c["decoder"], warmup_updates=c["warmup_updates"], joint_updates=c["joint_updates"], lr=c["lr"], device=self.device, threads=c["threads"])

    def folds_file(self, fi):
        """Write (or re-check) the fold assignment of the CV: units in unit_order, barcodes sorted within the unit, one RandomState(0), array_split into cv_folds chunks."""
        fp = self._p("folds.csv"); fold = _tune.make_folds(fi.bc, fi.unit, fi.unit_order, self.cfg["cv_folds"], seed=0); _tune.check_folds(fold, fi.unit, fi.unit_order, self.cfg["cv_folds"])
        if os.path.exists(fp):
            d = pd.read_csv(fp)
            if not (np.array_equal(d.barcode.values.astype(str), fi.bc) and np.array_equal(d.fold_id.values.astype(int), fold)): raise CacheMismatchError("folds.csv in this work directory differs from the fold rule applied to the current input")
        else: pd.DataFrame(dict(barcode=fi.bc, unit=fi.unit, fold_id=fold)).to_csv(fp, index=False)
        return fp, sha256_file(fp), fold

    def _stage_scan(self, fi, retry_failed):
        tdir = self._p("tuning"); os.makedirs(tdir, exist_ok=True); lock = os.path.join(tdir, "structure_lock.json"); scfg = self._scan_config(); c = self.cfg; fp, fsha, fold = self.folds_file(fi); nU, P = fi.n_units, fi.n_features
        def spec_cv(enc, dec, s, f): return self._sd_spec(fi, enc, dec, "cv", f, s, fp, fsha)
        def get_values(enc, dec):
            """Validation errors of the CV fits of one structure; only records reusable by lifecycle evidence provide a value (anything else counts as missing -> score +inf, listed, never selected)."""
            sps = {(s, f): spec_cv(enc, dec, s, f) for s in c["cv_seeds"] for f in range(c["cv_folds"])}; st = R.lifecycle_states(self.workdir, list(sps.values())); vals = {}
            for (s, f), sp in sps.items():
                if st[sp["task"]][0] == "done": m = jload(os.path.join(sp["record_dir"], "run_meta.json")); vals[(s, f)] = (float(m["val_mse"]) if (m.get("finite_ok") and m.get("val_mse") is not None) else None)
                else: vals[(s, f)] = None
            return vals
        def ensure_fits(combos):
            specs = [spec_cv(e, d, s, f) for e, d in combos for s in c["cv_seeds"] for f in range(c["cv_folds"])]; self._log(f"scan: {len(specs)} CV fits for {len(combos)} structure(s)"); self._runner().run(specs, retry_failed)
        def on_decision(st, doc):
            doc = dict(doc, decided_at_utc=now_utc(), input_fingerprint=fi.fingerprint(), config=scfg, folds_sha256=fsha); p = os.path.join(tdir, f"stage_{st}.json"); key = {"A": "selected_encoder", "B": "selected_decoder", "C": "combos", "D": "locked_encoder"}[st]
            if os.path.exists(p):
                old = jload(p); same = jload_roundtrip(old.get(key)) == jload_roundtrip(doc[key]) and (st != "D" or old["locked_decoder"] == doc["locked_decoder"]) and jload_roundtrip(old.get("table")) == jload_roundtrip(doc.get("table"))
                if not same: raise CoSpaceFoldError(f"the stored decision of stage {st} ({p}) differs from the one recomputed from the fit records; review the work directory")
            else: jdump(doc, p)
            msg = {"A": f"E* = {doc.get('selected_encoder')}", "B": f"D* = {doc.get('selected_decoder')}", "C": f"back-check {doc.get('combos')}", "D": f"LOCKED {doc.get('locked_encoder')} / {doc.get('locked_decoder')} (cv {doc.get('locked_cv_score')})"}[st]
            if doc.get("n_non_finite"): msg += f"  [{doc['n_non_finite']} candidate(s) with missing / non-finite validation error: listed with score +inf, never selected]"
            self._log(f"scan stage {st}: {msg}")
        if os.path.exists(lock):
            lk = jload(lock)
            if lk["input_fingerprint"] != fi.fingerprint() or jload_roundtrip(lk["config"]) != jload_roundtrip(scfg): raise CacheMismatchError("the structure lock in this work directory belongs to another input or other scan settings")
            if any(sha256_file(os.path.join(tdir, f"stage_{x}.json")) != lk["stage_files_sha256"][x] for x in "ABCD"): raise CacheMismatchError("stage decision files changed since the structure lock was written")
            res = _tune.run_scan(get_values, lambda combos: None, nU, P, c["encoders"], c["decoders"], c["encoder"], c["scan_decoder"], c["cv_seeds"], c["cv_folds"], on_decision=on_decision)   # recomputes every decision from the records and compares
            if list(res["locked"][0]) != lk["locked_encoder"] or list(res["locked"][1]) != lk["locked_decoder"]: raise CoSpaceFoldError("the locked structure differs from the decisions recomputed from the records")
            self._log(f"scan: reused the locked structure {lk['locked_encoder']} / {lk['locked_decoder']} (decisions re-derived from the records)"); return lk["locked_encoder"], lk["locked_decoder"], lk
        t0 = time.time(); res = _tune.run_scan(get_values, ensure_fits, nU, P, c["encoders"], c["decoders"], c["encoder"], c["scan_decoder"], c["cv_seeds"], c["cv_folds"], on_decision=on_decision); D_ = res["stages"]["D"]
        lk = dict(locked_encoder=list(res["locked"][0]), locked_decoder=list(res["locked"][1]), cv_score=D_["locked_cv_score"], equals_default_structure=D_["equals_fixed_structure"], default_structure_rank=D_["fixed_structure_rank"], n_structures_tested=D_["n_structures_tested"], n_cv_fits=D_["n_cv_fits_used"],
                  n_non_finite_candidates=D_["n_non_finite"], stage_files_sha256={x: sha256_file(os.path.join(tdir, f"stage_{x}.json")) for x in "ABCD"}, config=scfg, input_fingerprint=fi.fingerprint(), folds_sha256=fsha, rule=_tune.RULE, seconds=round(time.time() - t0, 1), locked_at_utc=now_utc(),
                  note="given-upstream cross-validation of the network structure: features, rough axes, selection and anchor are computed once on the whole cohort; the validation error is an internal selection criterion, not a measure of anatomical accuracy")
        jdump(lk, lock); return lk["locked_encoder"], lk["locked_decoder"], lk

    # ------------------------------------------------------------------ final fits -> selection -> orientation -> rank
    def _stage_final(self, fi, enc, dec, retry_failed, tuned, scan, timing):
        import torch
        c = self.cfg; specs = [self._sd_spec(fi, enc, dec, "full", None, s) for s in c["seeds"]]; self._log(f"final network {enc} / {dec}: {len(specs)} seeds x ({c['warmup_updates']} warm-up + {c['joint_updates']} joint updates) on {self.device}")
        t0 = time.time(); states = self._runner().run(specs, retry_failed); t_fit = time.time() - t0; rdir = self._p("results", ("tuned" if tuned else "default") + "__" + R.struct_name(enc, dec)); os.makedirs(rdir, exist_ok=True)   # default and tuned results never share a directory, even for the same structure (the fit records are shared)
        A, co, Bm = fi.A, fi.co, fi.Bm; nU, P = fi.n_units, fi.n_features; old_threads = torch.get_num_threads(); torch.set_num_threads(4); rows = []; raws = []
        try:
            for sp, s in zip(specs, c["seeds"]):
                if states.get(sp["task"]) not in ("done", "reused"): raise CoSpaceFoldError(f"{sp['task']}: no reusable record after the run")
                rd = sp["record_dir"]; m = jload(os.path.join(rd, "run_meta.json")); net = _net.make_model(nU, P, enc, dec); sd = torch.load(os.path.join(rd, "final_state_dict.pt"), map_location="cpu", weights_only=True); net.load_state_dict(sd)
                if md5_state(sd) != m["final_state_md5"]: raise CoSpaceFoldError(f"{sp['task']}: final weights differ from the recorded hash")
                pred, zz = _net.forward_cpu(net, co, Bm); tr = _net.mse64(pred, A); r = np.load(os.path.join(rd, "result.npz"), allow_pickle=True)
                if not np.array_equal(r["bc"].astype(str), fi.bc): raise CoSpaceFoldError(f"{sp['task']}: record rows differ from the input rows")
                if not np.array_equal(r["depth_raw"].astype(np.float32), zz.astype(np.float32)): raise CoSpaceFoldError(f"{sp['task']}: the saved depth differs from the forward pass of the saved weights")
                rows.append(dict(seed=int(s), criterion=tr, criterion_recorded=float(m["train_mse"]), recompute_diff=abs(tr - float(m["train_mse"])), n_optimizer_steps=int(m["n_optimizer_steps"]), init_state_md5=m["init_state_md5"], final_state_md5=m["final_state_md5"], depth_sd=float(zz.std()), train_seconds=m["train_seconds"],
                                 task=sp["task"], record_dir=os.path.relpath(rd, self.workdir), trained_now=(states.get(sp["task"]) == "done"))); raws.append(r["depth_raw"].astype(np.float64))
        finally: torch.set_num_threads(old_threads)
        d = pd.DataFrame(rows)
        if d.recompute_diff.max() > 1e-9: raise CoSpaceFoldError(f"recomputed training MSE differs from the recorded value (max {d.recompute_diff.max():.3e})")
        best_seed, mn, _ = pick_min_seed(dict(zip(d.seed.values.tolist(), d.criterion.values.tolist()))); b = d[d.seed == best_seed].iloc[0]; j = int(np.where(d.seed.values == best_seed)[0][0]); raws = np.column_stack(raws)
        with warnings.catch_warnings(record=True) as ow:
            warnings.simplefilter("always"); oo = [_ori.orient_to_anchor(raws[:, k], fi.zt) for k in range(raws.shape[1])]          # (oriented, rho, flipped, constant, undetermined) per seed
        if oo[j][4]: warnings.warn(f"the selected seed's axis could not be oriented to the anchor (rho = {oo[j][1]}, constant = {oo[j][3]}): it is kept as computed", UserWarning, stacklevel=2)
        oris = np.column_stack([x[0] for x in oo]); rnks = np.column_stack([_ori.grank(oris[:, k]) for k in range(oris.shape[1])])
        sel = dict(seed=int(b.seed), encoder=list(enc), decoder=list(dec), n_params=_net.n_params(nU, P, enc, dec)[0], criterion=mn, n_tied=int((d.criterion == mn).sum()), n_candidates=int(len(d)), criterion_median=float(d.criterion.median()), criterion_max=float(d.criterion.max()),
                   orientation_rho=oo[j][1], flipped=oo[j][2], constant=oo[j][3], orientation_undetermined=oo[j][4], n_candidates_flipped=int(sum(bool(x[2]) for x in oo)), n_constant_candidates=int(sum(x[3] for x in oo)), n_undetermined_candidates=int(sum(x[4] for x in oo)),
                   task=b.task, record_dir=b.record_dir, final_state_md5=b.final_state_md5, init_state_md5=b.init_state_md5,
                   rule="minimum training MSE of the FINAL weights over the seeds (CPU float32 forward pass, float64 MSE over all rows and features); exact ties -> lowest seed; no benchmark number is used",
                   orientation_rule=_ori.RULE, orientation_reference="zt of the final input (the run's own anchor)", rank_rule="(average rank - 1) / (N - 1) over the whole dataset",
                   global_direction="a mathematical convention (the anchor's loading sign), not an anatomical orientation",
                   structure_source=("staged 5-fold scan (tuning/structure_lock.json)" if tuned else ("the reference procedure's fixed structure" if (list(enc) == S1_DEFAULTS["encoder"] and list(dec) == S1_DEFAULTS["decoder"]) else "user-given structure")))
        d.to_csv(os.path.join(rdir, "seeds.csv"), index=False, float_format="%.17g"); jdump(sel, os.path.join(rdir, "selection.json"))
        np.savez_compressed(os.path.join(rdir, "axis.npz"), bc=fi.bc, unit=fi.unit, slide=fi.slide, xy=(fi.xy if fi.xy is not None else np.full((len(fi.bc), 2), np.nan)), co=co, depth_raw=raws[:, j], depth_oriented=oris[:, j], isodepth=rnks[:, j], iso_anchor=(fi.iso_anchor if fi.iso_anchor is not None else np.full(len(fi.bc), np.nan)), zt=fi.zt,
                            unit_order=np.array(fi.unit_order))
        np.savez_compressed(os.path.join(rdir, "seed_pools.npz"), seeds=d.seed.values.astype(int), raw=raws, oriented=oris, rank=rnks, criterion=d.criterion.values.astype(float), flipped=np.array([bool(x[2]) for x in oo]), undetermined=np.array([bool(x[4]) for x in oo]), selected_index=np.int64(j))
        jdump(dict(structure=dict(encoder=list(enc), decoder=list(dec)), tuned=bool(tuned), selected=sel, n_fits_trained_now=int(sum(states.get(sp["task"]) == "done" for sp in specs)), n_fits_reused=int(sum(states.get(sp["task"]) == "reused" for sp in specs)), fit_seconds=round(t_fit, 1), timing=timing,
                   device=self.device, versions=versions(), algorithm_version=ALGORITHM_VERSION, package_version=PACKAGE_VERSION, benchmark_grade=self.benchmark_grade, config={k: v for k, v in c.items() if k not in _EXEC_KEYS}, input_fingerprint=fi.fingerprint(), input_provenance=fi.provenance,
                   input_legacy_orientation=fi.legacy_descriptor(), orientation_warnings=[str(x.message) for x in ow], unit_order=fi.unit_order,
                   n_spots=int(fi.n_spots), n_units=nU, n_features=P, feature_names=fi.feature_names, scan=({k: scan[k] for k in ("locked_encoder", "locked_decoder", "cv_score", "equals_default_structure", "default_structure_rank", "n_structures_tested", "n_cv_fits", "n_non_finite_candidates")} if scan else None),
                   mode=self.mode, created_utc=now_utc()), os.path.join(rdir, "result.json"))
        self._results_dir = rdir; return rdir

    # ------------------------------------------------------------------ results
    RESULT_FILES = ("result.json", "axis.npz", "seeds.csv", "selection.json", "seed_pools.npz")

    def _write_result_manifest(self, rdir):
        jdump(dict(files={f: sha256_file(os.path.join(rdir, f)) for f in self.RESULT_FILES}, written_utc=now_utc(), code_identity_md5=R.code_identity()["md5"]), os.path.join(rdir, "RESULT_MANIFEST.json"))

    def _load_result(self, rdir):
        mp = os.path.join(rdir, "RESULT_MANIFEST.json")
        if not os.path.exists(mp): raise CoSpaceFoldError(f"{rdir}: no RESULT_MANIFEST.json (incomplete or foreign results)")
        man = jload(mp)["files"]; bad = [f for f in self.RESULT_FILES if f not in man or not os.path.exists(os.path.join(rdir, f)) or sha256_file(os.path.join(rdir, f)) != man[f]]
        if bad: raise CoSpaceFoldError(f"{rdir}: result files damaged or missing since they were written: {bad}")
        rj = jload(os.path.join(rdir, "result.json")); ax = np.load(os.path.join(rdir, "axis.npz"), allow_pickle=True); self._results_dir = rdir
        self.result = dict(rj, bc=ax["bc"].astype(str), unit=ax["unit"].astype(str), slide=ax["slide"].astype(str), xy=ax["xy"], co=ax["co"], depth_raw=ax["depth_raw"], depth_oriented=ax["depth_oriented"], isodepth=ax["isodepth"], iso_anchor=ax["iso_anchor"], zt=ax["zt"])
        algo = rj.get("algorithm_version") or (rj.get("versions") or {}).get("algorithm"); legacy = bool(algo in LEGACY_ALGORITHM_VERSIONS or "ref_celltype" in rj or "orient_ref" in ax.files)
        if "orient_ref" in ax.files: self.result["orient_ref"] = ax["orient_ref"]          # a cospacefold 0.1 result: the reference fraction its axis was oriented by (provenance; the arrays are read as stored, never re-oriented)
        self.structure = (rj["structure"]["encoder"], rj["structure"]["decoder"]); self.tuned = rj["tuned"]; self.selected = rj["selected"]; self.seed_table = pd.read_csv(os.path.join(rdir, "seeds.csv"), float_precision="round_trip")
        tp = self._p("tuning", "stage_D.json"); self.cv_table = (pd.DataFrame(jload(tp)["table"]).drop(columns=["values", "per_seed_mean"], errors="ignore") if (self.tuned and os.path.exists(tp)) else None)
        fp = self._p("folds.csv"); self.folds = (pd.read_csv(fp).set_index("barcode")["fold_id"] if (self.tuned and os.path.exists(fp)) else None); self.config = rj["config"]
        self.info = dict(versions=rj["versions"], device=rj["device"], benchmark_grade=rj["benchmark_grade"], timing=rj.get("timing"), n_fits_trained_now=rj["n_fits_trained_now"], n_fits_reused=rj["n_fits_reused"], results_dir=rdir, workdir=self.workdir, unit_order=rj["unit_order"],
                         n_spots=rj["n_spots"], n_units=rj["n_units"], n_features=rj["n_features"], mode=rj["mode"], scan=rj.get("scan"), algorithm_version=algo, legacy_result=legacy,
                         orientation=(self.selected.get("orientation_rule")), legacy_orientation=(dict(ref_celltype=rj.get("ref_celltype"), ref_high=rj.get("ref_high")) if legacy else None))
        if legacy: self.info.update(ref_celltype=rj.get("ref_celltype"), ref_high=rj.get("ref_high"))          # the 0.1 keys, as stored

    def _need(self):
        if self.result is None: raise CoSpaceFoldError("no result yet: call fit() or load_run()")
    def _series(self, k): self._need(); return pd.Series(self.result[k], index=self.result["bc"], name=k)
    @property
    def isodepth(self): return self._series("isodepth")
    @property
    def depth_oriented(self): return self._series("depth_oriented")
    @property
    def depth_raw(self): return self._series("depth_raw")
    @property
    def anchor(self): return self._series("iso_anchor")
    @property
    def anchor_target(self): return self._series("zt")
    @property
    def barcodes(self): self._need(); return self.result["bc"]
    @property
    def coords(self):
        self._need(); r = self.result; return pd.DataFrame(dict(barcode=r["bc"], slide=r["slide"], unit=r["unit"], x=r["xy"][:, 0], y=r["xy"][:, 1], co_x=r["co"][:, 0], co_y=r["co"][:, 1]))

    def summary(self):
        self._need(); s = self.selected; return dict(structure=dict(encoder=self.structure[0], decoder=self.structure[1]), tuned=self.tuned, selected_seed=s["seed"], criterion=s["criterion"], n_seeds=s["n_candidates"], n_tied=s["n_tied"], flipped=s["flipped"], orientation_rho=s["orientation_rho"], constant=s["constant"],
                                                     orientation_undetermined=s.get("orientation_undetermined"), orientation_rule=s.get("orientation_rule"), n_spots=self.info["n_spots"], n_units=self.info["n_units"], n_features=self.info["n_features"], device=self.info["device"],
                                                     benchmark_grade=self.info["benchmark_grade"], scan=self.info["scan"], timing=self.info["timing"], algorithm_version=self.info.get("algorithm_version"), legacy_result=self.info.get("legacy_result"))

    def to_csv(self, path):
        self._need(); r = self.result; df = pd.DataFrame(dict(barcode=r["bc"], slide=r["slide"], unit=r["unit"], x=r["xy"][:, 0], y=r["xy"][:, 1], isodepth=r["isodepth"], depth_oriented=r["depth_oriented"], depth_raw=r["depth_raw"], anchor=r["iso_anchor"])); df.to_csv(path, index=False); return df

    def orient_output(self, reference_celltype=None, reference=None, *, reference_high):
        """Optional post-fit orientation of the final OUTPUT (0.2.1); returns a detached cospacefold.output.OrientedOutput and changes nothing in the run.
        Exactly one of: reference_celltype=<name> (fractions of the attached SpatialData.theta or PreparedFeatures.ctfrac) or reference=<pandas Series indexed by the run's barcodes>.
        reference_high (bool, required): True = larger reference value at the larger coordinate, False = at the smaller one. One pooled Spearman correlation of the default
        isodepth with the reference decides; when its sign disagrees the whole cohort is reversed (isodepth -> 1 - isodepth, depth_oriented -> -depth_oriented); a constant
        reference / axis or a zero / undefined correlation is reported as undetermined (OrientationWarning, not reversed). depth_raw is the model output, unchanged; the warm-up
        anchor is not part of the view. See cospacefold/output.py and README "Optional: orient the final output"."""
        from . import output as _out
        return _out.orient_view(self, reference_celltype=reference_celltype, reference=reference, reference_high=reference_high)

    def model(self):
        """The selected network (CPU, eval mode) rebuilt from its saved final weights."""
        import torch
        self._need(); rd = self._p(self.selected["record_dir"]); sd = torch.load(os.path.join(rd, "final_state_dict.pt"), map_location="cpu", weights_only=True)
        if md5_state(sd) != self.selected["final_state_md5"]: raise CoSpaceFoldError("the saved final weights differ from the recorded hash")
        m = _net.make_model(self.info["n_units"], self.info["n_features"], *self.structure); m.load_state_dict(sd); m.eval(); return m

    def recompute_depth(self):
        """Forward pass of the saved selected weights on the saved coordinates -> raw depth; equals depth_raw exactly (checked)."""
        self._need(); _, z = _net.forward_cpu(self.model(), np.ascontiguousarray(self.result["co"], np.float32), self._onehot())
        if not np.array_equal(z.astype(np.float32), self.result["depth_raw"].astype(np.float32)): raise CoSpaceFoldError("the recomputed depth differs from the saved one")
        return z

    def _onehot(self):
        r = self.result; uo = [str(u) for u in np.load(os.path.join(self._results_dir, "axis.npz"), allow_pickle=True)["unit_order"]]; B = np.zeros((len(r["bc"]), len(uo)), np.float32); B[np.arange(len(r["bc"])), [uo.index(u) for u in r["unit"]]] = 1; return B

    # ------------------------------------------------------------------ figures (need the raw data: constructed from SpatialData, or attach(data))
    def attach(self, data):
        """Attach the SpatialData behind a loaded run (barcodes must match the result rows exactly, in order)."""
        self._need()
        if not isinstance(data, SpatialData): raise TypeError("attach() needs a SpatialData")
        if not np.array_equal(data.barcode, self.result["bc"]): raise ValueError("the barcodes of the data do not match the result rows (same spots, same order required)")
        self.data = data; self.mode = "raw"; return self

    def _plot_data(self):
        self._need()
        if not isinstance(self.data, SpatialData): raise CoSpaceFoldError("figures need the raw SpatialData: build the run from a SpatialData or call attach(data)")
        return self.data

    def _axis(self, iso, kw):
        """The axis a figure uses: the run's default isodepth, or an explicit one - an OrientedOutput of this run (run.orient_output) or a pandas Series indexed by exactly the
        run's barcodes. Anything else, or a Series with missing / extra / duplicate barcodes or non-finite values, raises."""
        self._need(); bc = self.result["bc"]
        if iso is None: return self.isodepth
        from .output import OrientedOutput
        if isinstance(iso, OrientedOutput):
            m = iso.metadata; kw.setdefault("axis_label", f"isodepth oriented by {m['reference']['name']} (rank 0 -> 1)" if not m["undetermined"] else "isodepth (orientation undetermined; rank 0 -> 1)"); iso = iso.isodepth
        if not isinstance(iso, pd.Series): raise TypeError("iso must be an OrientedOutput (run.orient_output(...)) or a pandas Series indexed by the run's barcodes")
        idx = pd.Index(iso.index.astype(str))
        if idx.has_duplicates or len(idx) != len(bc) or set(idx) != set(bc): raise ValueError(f"iso must hold exactly the run's {len(bc)} barcodes once each (got {len(idx)} values, {int(idx.duplicated().sum())} duplicate, {len(set(bc) - set(idx))} missing)")
        v = pd.Series(iso.to_numpy(dtype=float), index=idx).reindex(pd.Index(bc))
        if not np.isfinite(v.to_numpy()).all(): raise ValueError("iso has non-finite values")
        return v.rename(iso.name or "isodepth")

    def plot_spatial(self, iso=None, **kw):
        """The axis on the tissue (cospacefold.plotting.plot_spatial) from the run's saved coordinates - no raw data needed, so it works after load_run. iso: None (run.isodepth),
        an OrientedOutput of this run or a barcode-indexed Series. Returns a matplotlib Figure; path= also saves it."""
        from . import plotting as _plot
        ax = self._axis(iso, kw); return _plot.plot_spatial(self.coords, ax, **kw)

    def plot_celltype_fraction(self, groups=None, tag="run", compare=None, compare_label="comparison axis", outdir=None, iso=None, **kw):
        from . import plotting as _plot
        ax = self._axis(iso, kw); return _plot.plot_celltype_fraction(self._plot_data(), ax, groups=groups, tag=tag, compare=compare, compare_label=compare_label, outdir=outdir or self._results_dir, **kw)
    def plot_gene_expression(self, genes, tag="run", compare=None, compare_label="comparison axis", outdir=None, iso=None, **kw):
        from . import plotting as _plot
        ax = self._axis(iso, kw); return _plot.plot_gene_expression(self._plot_data(), ax, genes, tag=tag, compare=compare, compare_label=compare_label, outdir=outdir or self._results_dir, **kw)
    def plot_gene_celltype(self, gene, zsource, tag="run", groups=None, stacked=False, outdir=None, iso=None, **kw):
        from . import plotting as _plot
        f = _plot.plot_gene_celltype_stacked if stacked else _plot.plot_gene_celltype; ax = self._axis(iso, kw)
        return f(gene, ax, zsource, data=self._plot_data(), groups=(_plot.PRESET_SPLIT if groups is None else groups), tag=tag, outdir=outdir or self._results_dir, **kw)
    def plot_celltype_gene_matrix(self, genes=None, zsource=None, tag="run", groups=None, outdir=None, iso=None, **kw):
        from . import plotting as _plot
        ax = self._axis(iso, kw); kw.pop("axis_label", None)          # the matrix figure has no axis_label argument
        return _plot.plot_celltype_gene_matrix(genes=genes, iso=ax, zsource=zsource, data=self._plot_data(), groups=(_plot.PRESET_SPLIT if groups is None else groups), tag=tag, outdir=outdir or self._results_dir, **kw)

def jload_roundtrip(o):
    import json
    from ._util import _jd
    return json.loads(json.dumps(o, sort_keys=True, default=_jd))


def accept_code_lineage(workdir, identity_md5, reason, by=None):
    """Declare (append-only, with a stored reason) that fit records and caches of `workdir` carrying the older code identity `identity_md5` may be reused by the CURRENT package code
    identity; a later package version needs a new declaration. Use only after checking that the training numerics did not change between the two versions."""
    return R.accept_code_lineage(os.path.abspath(workdir), identity_md5, reason, by)


def resolve_review(workdir, task, reviewer, note):
    """Explicit review of a blocked fit (unknown exit, contradictory evidence, clear failure): decision 'retrain'. Refused when the task has a recorded success in its history, a live
    process, a damaged log or another code identity. `task` is the task id (e.g. 'sd__e64-64-64__d20-20__full_s3'); the spec is reloaded from logs/specs/."""
    workdir = os.path.abspath(workdir); sp = os.path.join(workdir, "logs", "specs", f"{task}.json")
    if not os.path.exists(sp): raise FileNotFoundError(f"no spec for task {task} in {workdir}")
    return R.resolve_review(workdir, jload(sp), reviewer, note)


def pick_min_seed(criteria):
    """The seed-selection rule: {seed: training MSE of the final weights} -> (seed, value, n_tied). Minimum value; exactly equal values -> the lowest seed. Non-finite values never win;
    all non-finite -> CoSpaceFoldError."""
    fin = {int(s): float(v) for s, v in criteria.items() if v is not None and np.isfinite(v)}
    if not fin: raise CoSpaceFoldError("no seed has a finite training MSE; nothing can be selected")
    mn = min(fin.values()); tied = sorted(s for s, v in fin.items() if v == mn); return tied[0], mn, len(tied)


def load_run(workdir, tuned=None, verbose=True):
    """Reload a finished run from its work directory (results only; no data needed). tuned=None picks the only result present, or the default one when both exist.
    Results of cospacefold 0.1 are read exactly as stored (their axis was oriented by a reference cell type; it is NOT re-oriented); run.info['legacy_result'] tells them
    apart and a LegacyOrientationWarning is issued. Such a work directory cannot be continued by 0.2 (CacheMismatchError): fitting again needs a new work directory."""
    workdir = os.path.abspath(workdir); p = os.path.join(workdir, "RESULT.json")
    if not os.path.exists(p): raise FileNotFoundError(f"{workdir}: no RESULT.json (no finished fit)")
    ptr = jload(p); keys = [k for k in ("default", "tuned") if k in ptr]
    if tuned is None: key = keys[0] if len(keys) == 1 else "default"
    else: key = "tuned" if tuned else "default"
    if key not in ptr: raise FileNotFoundError(f"{workdir}: no {key} result (available: {keys})")
    run = CoSpaceFold.__new__(CoSpaceFold); run.workdir = workdir; run.verbose = verbose; run.data = None; run.mode = "loaded"; run.cfg = None; run.result = None; run.final_input = None
    man = jload(os.path.join(workdir, "manifest.json")) if os.path.exists(os.path.join(workdir, "manifest.json")) else {}
    run.unit_order = man.get("unit_order"); run.device = man.get("device"); run.benchmark_grade = None
    run._load_result(os.path.join(workdir, ptr[key]["results_dir"]))
    if run.info["legacy_result"] or man.get("algorithm_version") in LEGACY_ALGORITHM_VERSIONS:
        warnings.warn(f"{workdir}: a cospacefold 0.1 result (algorithm {run.info['algorithm_version'] or man.get('algorithm_version')}; reference cell type {run.info['legacy_orientation']}); its axis was oriented by that "
                      "reference cell type and is loaded exactly as stored, not re-oriented", LegacyOrientationWarning, stacklevel=2)
    rec = (man.get("versions") or {}).get("torch")
    if man and rec != versions()["torch"]: warnings.warn(f"this run was trained with torch {rec}; the current torch is {versions()['torch']}")
    if man and man.get("code_identity_md5") != R.code_identity()["md5"]: warnings.warn(f"this run was produced by another version of the package code (recorded {man.get('code_identity_md5')}, current {R.code_identity()['md5']}); results are loaded as stored")
    return run

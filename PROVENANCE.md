# Provenance of the cospacefold modules

## 0.2.0 (2026-10-17): reference-free alignment

The table below records the origin of the **0.1.0** modules. The paths are those of the project's research tree, which is not distributed; the machine-readable record with full source paths and module hashes is kept with the project's records, not in this repository. Version 0.2.0 changes, in the task `cospacefold_reference_free_20261017` (full source diff and before / after file hashes there):

| module | 0.2.0 change |
|---|---|
| `align.py` | new `spectral_align` (exact projection onto the per-unit affine span + leading singular vector; loading-sign convention; explicit failure handling); the 0.1 `als_align` kept verbatim as `legacy_als_align`, not used by the pipeline; `als_align` now raises with a pointer |
| `orient.py` | new `orient_to_anchor` (one whole-dataset flip towards the run's own anchor); the reference-fraction rule of build_axes.py removed |
| `select.py` | `orient_rank` (reference flip of benchmark upstream_lib.py) replaced by `rank_axis` (plain rank); MI estimator, thresholds and every other function unchanged |
| `inputs.py` | `FinalInput` without orient_ref / ref_celltype / ref_high; 0.1 files read into `legacy_orientation` (provenance only); training fingerprint without orientation |
| `pipeline.py` | no reference cell type; removed keywords refused explicitly; spectral anchor and its diagnostics; final orientation to the anchor; 0.1 results read as stored |
| `_util.py`, `__init__.py`, `records.py` | version 0.2.0, new algorithm identifier, warning classes; one message text |

All other modules (rough axes, features, network, training, tuning, runner, records' reuse rules, plotting, data loading) are byte-identical to 0.1.0 except where listed.

## 0.1.0

Recorded 2026-10-06T00:39:57+00:00. Sources are read-only files of the research tree; their sha256 is recorded here. Where a module is an adapted copy of one file, a unified diff (module vs source) is stored in the task's audit/provenance_diffs/.

| module | adapted from (sha256 prefix) | diff lines | note |
|---|---|---|---|
| `_vendor/gaston_neural_net.py` | `GASTON/src/gaston/neural_net.py` (3014a70c31da) | 7 | verbatim copy of GASTON neural_net.py (BSD-3-Clause, Princeton University) with a provenance header; used for the per-unit rough axis exactly as the benchmark's fit_rough.py did |
| `data.py` | `skindepth/skindepth/io.py` (75d5f5ff0a7e) | 223 | skindepth io.py: SkinData -> SpatialData (validation added, natural unit order, subset / select_units, md5s); loaders unchanged; R bridge through rdata.py; no hard-coded paths |
| `rdata.py` | `skindepth/skindepth/rutils.py` (f2aa55777be0) | 131 | skindepth rutils.py: the same embedded R code; Rscript lookup by argument / COSPACEFOLD_RSCRIPT / PATH instead of a hard-coded micromamba path |
| `features.py` | `skindepth/skindepth/features.py` (51a0c6e86fa6) | 111 | skindepth features.py: algorithm unchanged (spark_unit, acat, bh, pearson_residuals, PCA(K) x 2); returns a PreparedFeatures; units in a given order; union genes checked |
| `select.py` | `skindepth/skindepth/select.py` (29f08502c680); `benchmark_10000_exclude_b134_20261005/scripts/upstream_lib.py` (7adb8b188ce7) | 159 | skindepth select.py (_mi, lateral_w, the MI loop) + benchmark upstream_lib.py (orient_rank with ref_high, best_seed, mi_unit / mi_select with a process pool, universe, build_targets, unit_standardise); rough_z_unit moved to rough.py; the rank map keeps the float32 dtype of the rough axis as skindepth._uni did |
| `align.py` | `skin_s1_nowarmup_comparison_20261003/scripts/si_pre30_lib.py` (bcba405b228b); `skindepth/skindepth/align.py` (7fa28e75772a); `benchmark_10000_exclude_b134_20261005/scripts/upstream_lib.py` (7adb8b188ce7) | 144 | als_align verbatim from si_pre30_lib.py (= scripts/unified_lib.py; ref_low=True is skindepth align.py), with an `iters` argument and ref=None meaning no orientation; unit_coords from benchmark upstream_lib.py |
| `network.py` | `benchmark_10000_exclude_b134_20261005/scripts/sdnet.py` (002526d88bdb); `benchmark_10000_exclude_b134_20261005/scripts/warmup_fn.py` (be38c11cdd90); `skindepth/skindepth/model.py` (57ae559c1b43) | 108 | benchmark sdnet.py + warmup_fn.py (train_two_phase verbatim numerics, ONE Adam across the phases) + skindepth model.py::mlp; warm-up < 1 update rejected; precision flags reported |
| `rough.py` | `benchmark_10000_exclude_b134_20261005/scripts/fit_rough.py` (566d1dda3298); `skindepth/skindepth/select.py` (29f08502c680) | 87 | benchmark fit_rough.py (= skindepth select.rough_z_unit with 10000 updates) as a function: StandardScaler on raw pixels, GASTON train(), get_loss criterion, exact gradient |
| `training.py` | `benchmark_10000_exclude_b134_20261005/scripts/fit_sd.py` (cd01bad66f86); `benchmark_10000_exclude_b134_20261005/scripts/fit_rough.py` (566d1dda3298) | 174 | benchmark fit_sd.py / fit_rough.py as worker functions driven by a spec: same checks (regenerated initial weights, hook-counted updates, CPU float32 forward, float64 MSE, reload check) |
| `records.py` | `benchmark_10000_exclude_b134_20261005/scripts/bx_common.py` (75173cc133e8) | - | benchmark bx_common.py record discipline (verify by content, claim / finish / fail, lifecycle evidence) generalised: required file sets per kind, code identity + lineage, lifecycle-based reuse rule, safe unit names |
| `runner.py` | `benchmark_10000_exclude_b134_20261005/scripts/driver.py` (143a407d37d1) | - | a small general version of the benchmark driver's queue: worker limits per device, run lock, lifecycle start / finish events with real exit codes, fail-closed reuse |
| `tuning.py` | `benchmark_10000_exclude_b134_20261005/scripts/bx_common.py` (75173cc133e8); `benchmark_10000_exclude_b134_20261005/scripts/driver.py` (143a407d37d1) | - | benchmark bx_common.py (ENCODERS, DECODERS, make_folds, combo_score, rank_key) + driver.py (score_table, stage decisions A-D) as pure functions |
| `orient.py` | `benchmark_10000_exclude_b134_20261005/scripts/build_axes.py` (5c2c63882668) | - | benchmark build_axes.py orientation / rank rule (one whole-dataset flip by Spearman with the reference fraction; global average rank) |
| `pipeline.py` | `skindepth/skindepth/pipeline.py` (b61057bd8d03); `benchmark_10000_exclude_b134_20261005/scripts/build_upstream.py` (4351733dde52); `benchmark_10000_exclude_b134_20261005/scripts/select_all.py` (9088bd465833); `benchmark_10000_exclude_b134_20261005/scripts/build_axes.py` (5c2c63882668) | 580 | the orchestrator: skindepth pipeline.py's shape (one class, cached stages) with the benchmark's upstream (build_upstream.py), selection (select_all.py) and axes (build_axes.py) rules; the old 4-seed / 2000-update / separate CV defaults are gone |
| `plotting.py` | `skindepth/skindepth/plotting.py` (8c335a6032a7); `skindepth/skindepth/benchmark.py` (d0471d2817e7) | 766 | skindepth plotting.py with smooth_profile from benchmark.py; the SpaceFold overlay became an optional `compare` axis with a caller-given label; scanpy dependency replaced by the numpy normalize_total(1e4)+log1p; SpaceFoldZ -> CellTypeZ (alias kept) |
| `inputs.py` | new | - | new: PreparedFeatures / FinalInput containers with validation, md5s, training fingerprint and complete identity |
| `_util.py` | `benchmark_10000_exclude_b134_20261005/scripts/bx_common.py` (75173cc133e8) | - | hash / json / version helpers of bx_common.py; uni() keeps the input dtype like skindepth.select._uni |
| `_worker.py` | `benchmark_10000_exclude_b134_20261005/scripts/fit_sd.py` (cd01bad66f86); `benchmark_10000_exclude_b134_20261005/scripts/fit_rough.py` (566d1dda3298) | - | process entry: the environment settings fit_sd.py / fit_rough.py applied before importing torch |

## Licenses

GASTON's `neural_net.py` is BSD-3-Clause (Copyright (c) 2023, Princeton University): the license text is in `THIRD_PARTY_NOTICES.md` (package root and inside the package). The `skindepth` sources and the benchmark scripts belong to the same research project and declare no license text; none is invented here.

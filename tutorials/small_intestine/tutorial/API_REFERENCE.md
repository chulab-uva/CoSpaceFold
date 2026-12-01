# API reference for the small-intestine tutorial

This reference lists every call used in `CoSpaceFold_small_intestine_auto.ipynb` (cospacefold 0.2.3), with all of its arguments and defaults. Arguments that the notebook leaves out take the defaults given here.

Contents:

1. [Loading data](#1-loading-data)
2. [The model: `cf.CoSpaceFold`](#2-the-model-cfcospacefold)
3. [Fitting and reloading](#3-fitting-and-reloading)
4. [What a fitted run holds](#4-what-a-fitted-run-holds)
5. [Orienting the output](#5-orienting-the-output)
6. [Figures](#6-figures)
7. [Tutorial helpers (this dataset only)](#7-tutorial-helpers-this-dataset-only)

---

## 1. Loading data

### `cf.load_slides(slides, rscript=None)`

Loads several Space Ranger slides into one `cf.SpatialData`.

| argument | default | meaning |
|---|---|---|
| `slides` | required | a list with one dictionary per slide; each dictionary holds the arguments of `cf.load_visium` below (all except `rscript`) |
| `rscript` | `None` | the R executable, needed only when a `theta` is an `.RData` file; `None` uses `COSPACEFOLD_RSCRIPT` or `Rscript` |

Only the genes present on every slide are kept.

### `cf.load_visium(counts, positions, theta, units=None, slide=None, keep_units=None, rscript=None)`

Loads one slide. Use it directly for a single slide, or through `load_slides` for several.

| argument | default | meaning |
|---|---|---|
| `counts` | required | path (a `str`) to `*_filtered_feature_bc_matrix.h5` or to an `.h5ad` file |
| `positions` | required | path to the spot positions CSV with a header. The barcode is the `barcode` column or the first column; x is `pxl_col_in_fullres` (or `x`, `imagecol`, `px`); y is `pxl_row_in_fullres` (or `y`, `imagerow`, `py`) |
| `theta` | required | cell-type fractions, spots × cell types: a DataFrame, a CSV path (barcode index), or a BayesPrism / PrismST `.RData` path (read through R) |
| `units` | `None` | the unit of each spot: a CSV (a barcode column `Barcode` / `barcode` or the first column, plus one unit column) or a dict barcode → unit. Spots without a unit get `unit`; `None` puts the whole slide into one unit |
| `slide` | `None` | slide label; `None` takes the file-name prefix of `counts` up to the first `_` |
| `keep_units` | `None` | list of unit labels (as named in the unit file) to keep; `None` keeps all |
| `rscript` | `None` | as above |

What the loader does:

- Barcodes become `slide|barcode`, so they are unique across slides.
- A unit label gets the slide label in front (`A1_<unit>`) unless it already starts with it.
- Only spots present in the counts, the positions and the fractions are kept.

### `cf.load_csv(counts, coords, theta, units=None, slide="S", genes_are_columns=True, rscript=None)`

The same, for spot tables that are not Space Ranger output.

| argument | default | meaning |
|---|---|---|
| `counts` | required | CSV of raw counts, barcode in the first column |
| `coords` | required | CSV with barcode and x / y columns (same column names as `positions` above) |
| `theta` | required | as for `load_visium` |
| `units` | `None` | as for `load_visium` |
| `slide` | `"S"` | slide label |
| `genes_are_columns` | `True` | `True`: spots × genes; `False`: genes × spots |
| `rscript` | `None` | as above |

### `cf.SpatialData`

The container returned by the loaders.

| field | content |
|---|---|
| `counts` | array, spots × genes, raw counts |
| `genes` | gene names |
| `xy` | array, spots × 2, spot positions in input units |
| `unit`, `slide`, `barcode` | one label per spot |
| `theta` | DataFrame, spots × cell types, the fractions (rows sum to about 1) |
| `n_spots`, `celltypes`, `units`, `slides` | summaries |
| `subset(mask)`, `select_units(units)` | a new `SpatialData` with fewer spots |

### `cf.compute_features(data, union=None, n_pc=None, units=None, verbose=True, **spark_kw)`

Runs the first step of the pipeline (spatial gene test, gene and cell-type PCA) separately and returns a `PreparedFeatures`. Passing that object to `cf.CoSpaceFold` in place of the `SpatialData` is the way to change the spatial gene test, which is not a setting of `cf.CoSpaceFold`.

| argument | default | meaning |
|---|---|---|
| `data` | required | a `SpatialData` |
| `union` | `None` | a gene list to use instead of the spatial gene test |
| `n_pc` | `None` | number of PCs. Leave `None` to use K, the number of cell types; any value given must equal K, because feature selection compares K gene PCs with K cell-type fractions |
| `units` | `None` | order in which the units are tested; `None`: natural order |
| `verbose` | `True` | print progress |
| `min_spots` (via `spark_kw`) | `10` | a gene is tested in a unit only if it is detected in at least this many spots there; mitochondrial and ribosomal genes are excluded |
| `q_thresh` (via `spark_kw`) | `0.05` | Benjamini–Hochberg q-value below which a gene is spatially variable in a unit |

The genes kept are the union over units. Gene PCs come from the Pearson residuals of these genes; cell-type PCs come from a separate PCA of the standardized fractions.

---

## 2. The model: `cf.CoSpaceFold`

```python
cf.CoSpaceFold(data, workdir, unit_order=None, device=None, verbose=True, allow_reduced_budget=False, **options)
```

### Named arguments

| argument | default | meaning |
|---|---|---|
| `data` | required | a `SpatialData` (raw data), a `PreparedFeatures` (from `cf.compute_features`) or a `FinalInput` (a saved final input) |
| `workdir` | required | folder for every fit record. Repeating the same call reuses finished records. The folder belongs to one input, one setting and one package version: change any of them and use a new folder (otherwise the call stops with `CacheMismatchError`) |
| `unit_order` | `None` | order of the units in the model; `None`: natural sort of the labels. If given, it must list every unit exactly once |
| `device` | `None` | `None`: CUDA GPU when PyTorch finds one, else CPU. `"cuda"` or `"cpu"` forces one. CPU fits are deterministic on one machine but not bitwise identical to GPU fits with the same seeds |
| `verbose` | `True` | print progress |
| `allow_reduced_budget` | `False` | must be `True` to run below the default budget (fewer updates, seeds, permutations or folds). Such runs are marked `benchmark_grade=False` in every record |

### Options (`**options`)

All defaults are in `cf.S1_DEFAULTS`. An unknown name raises `TypeError`; the version 0.1 names `ref_celltype`, `ref_high` and `als_iters` were removed and also raise.

**Final network** (the step that produces the isodepth)

| option | default | meaning |
|---|---|---|
| `encoder` | `[64, 64, 64]` | hidden layer sizes of the encoder (spot position and unit → depth) for `fit(tune=False)`. With `tune=True` it is only reported for comparison: the search records where this structure ranks |
| `decoder` | `[20, 20]` | hidden layer sizes of the decoder (depth → selected features) for `fit(tune=False)`; `[]` is a linear decoder. Not used with `tune=True` |
| `seeds` | `0 … 29` | seeds of the final fits; the fit with the lowest training error is kept (ties: lowest seed) |
| `warmup_updates` | `3000` | warm-up updates: the encoder is fitted to the anchor while the decoder reconstructs the features from it. Must be ≥ 1 |
| `joint_updates` | `6000` | joint updates: encoder and decoder together reconstruct the features |
| `lr` | `0.001` | Adam learning rate of both phases |

**Rough axes** (one small network per unit)

| option | default | meaning |
|---|---|---|
| `rough_updates` | `10000` | training updates of each rough network |
| `rough_seeds` | `[0, 1, 2]` | seeds per unit; the lowest final training loss wins |
| `rough_S_hidden` | `[20, 20]` | hidden layers of the part that maps the unit's standardized spot coordinates (the input) to the rough axis |
| `rough_A_hidden` | `[10]` | hidden layers of the part that maps the rough axis to the targets |
| `rough_lr` | `0.001` | learning rate |
| `n_gene_pc` | `5` | number of leading gene PCs the rough network reconstructs (its targets) |
| `n_cell_pc` | `5` | number of leading cell-type PCs the rough network reconstructs (its targets) |

**Feature selection** (which features the final network reconstructs)

The candidates are all K gene PCs and all K standardized cell-type fractions (K = number of cell types). For each unit and candidate, the mutual information with the rough axis is compared with that with the lateral direction (along the contours of the rough axis).

| option | default | meaning |
|---|---|---|
| `mi_perm` | `150` | permutations of the null in each unit |
| `mi_vote_frac` | `0.95` | a feature must beat the null in at least floor(`mi_vote_frac` × number of units) units (11 of 12 here) |
| `mi_dfloor` | `0.10` | and its median advantage (rough-axis MI minus lateral MI) over the units must be at least this |

The number of selected features comes from the data; it is not a setting.

**Network-size search** (`fit(tune=True)` only)

| option | default | meaning |
|---|---|---|
| `cv_folds` | `5` | folds; must be ≥ 2 |
| `cv_seeds` | `[0, 1, 2]` | seeds per structure and fold |
| `encoders` | 20 candidates (below) | candidate encoders, 1–3 hidden layers |
| `decoders` | 15 candidates (below) | candidate decoders, 0–3 hidden layers |
| `scan_decoder` | `[20, 20]` | the decoder used while encoders are compared (stage A); must be one of `decoders` |

**Execution** (speed only)

| option | default | meaning |
|---|---|---|
| `threads` | `2` | CPU threads per final or cross-validation fit (rough fits use 1). Part of the work-folder identity, but not of `benchmark_grade` |
| `n_gpu_workers` | `6` | final or cross-validation fits run at the same time on the GPU |
| `n_cpu_workers` | `6` | fits run at the same time on the CPU (the rough fits, and the final or cross-validation fits when `device` is the CPU) |
| `mi_procs` | `6` | processes for the feature selection |

`n_gpu_workers`, `n_cpu_workers` and `mi_procs` can change without a new work folder. `encoder` and `decoder` are stored with each fit record rather than with the folder.

### The network-size search of CoSpaceFold auto

```
encoders: [32] [64] [128] [256] [20,20] [32,32] [64,64] [128,128] [256,256] [32,32,32] [64,64,64] [128,128,128]
          [256,256,256] [64,32] [128,64] [256,128] [64,32,16] [128,64,32] [256,128,64] [512,512,512]
decoders: [] [3] [5] [10] [20] [40] [80] [10,10] [20,20] [40,40] [80,80] [40,20] [20,40] [20,20,20] [40,40,40]
```

| stage | structures fitted |
|---|---|
| A | every candidate encoder, with `scan_decoder` |
| B | every candidate decoder, with the best encoder from A |
| C | if the best decoder from B is not `scan_decoder`: the next two encoders from A with that decoder |
| D | the structure with the lowest score over all fitted pairs is locked |

Details of the search:

- **Score.** Each cross-validation fit is a complete fit (warm-up and joint updates) on the training spots of one fold. It is scored by the reconstruction error on the held-out spots. A structure's score is the mean over folds, then over seeds.
- **Ties.** Exactly equal scores are broken by fewer parameters, then by list order.
- **Folds.** Every unit is split in the same fixed way, so every candidate uses the same folds.
- **What the search compares.** The features, rough axes, feature selection and anchor are computed once on the whole cohort and are the same in every fold. The search therefore compares network structures given these inputs.

After the search, the locked structure is fitted with all `seeds`, as in CoSpaceFold default.

---

## 3. Fitting and reloading

### `run.fit(tune=False, retry_failed=False)`

| argument | default | meaning |
|---|---|---|
| `tune` | `False` | `False`: CoSpaceFold default (structure from `encoder` / `decoder`). `True`: CoSpaceFold auto (the search above, then the final fits) |
| `retry_failed` | `False` | `True` moves incomplete fit records aside and trains them again |

Returns the run itself.

### `cf.load_run(workdir, tuned=None, verbose=True)`

Reads a finished result; no data or training is needed. It checks the saved result files against their recorded sha256 values, and it warns (without changing anything) when the current torch version or code identity differs from the recorded one; the code identity covers the package's training modules and the versions of python, numpy, scipy, scikit-learn, pandas, torch and its CUDA build.

| argument | default | meaning |
|---|---|---|
| `workdir` | required | work folder of a finished fit |
| `tuned` | `None` | `True`: the auto result; `False`: the default result; `None`: the only result present, or the default one when both exist |
| `verbose` | `True` | print progress |

### `run.attach(data)`

Adds the `SpatialData` behind a loaded run, needed by the profile figures and by `orient_output(reference_celltype=…)`. The barcodes must equal the saved result rows, in the same order. Returns the run.

---

## 4. What a fitted run holds

| member | content |
|---|---|
| `run.isodepth` | Series, barcode → rank in [0, 1] over all spots of all units |
| `run.depth_raw` | Series, the network output of the selected seed |
| `run.depth_oriented` | Series, `depth_raw` after at most one whole-cohort sign flip so that it runs with the anchor; `isodepth` is its rank |
| `run.anchor` | Series, the anchor (the aligned rough axes) as a rank in [0, 1] |
| `run.anchor_target` | Series, the standardized anchor `zt`: the actual warm-up target |
| `run.barcodes` | array of the barcodes, in result order |
| `run.coords` | DataFrame: barcode, slide, unit, raw `x` / `y`, normalized `co_x` / `co_y` |
| `run.selected` | dict: the chosen seed, its training error and the selection rule |
| `run.seed_table` | DataFrame: the training error of every final seed |
| `run.cv_table` | DataFrame: the score of every structure fitted in the search (auto only; otherwise `None`) |
| `run.folds` | Series, barcode → fold (auto only) |
| `run.config` | dict: the settings of the fit, without the execution settings |
| `run.info` | dict: spots, units, features, device, timing, versions |
| `run.summary()` | dict: the main facts above |
| `run.to_csv(path)` | writes barcode, slide, unit, x, y, isodepth, depth_oriented, depth_raw, anchor. **Replaces an existing file** |
| `run.model()` | the selected network, rebuilt from its saved weights |
| `run.recompute_depth()` | runs the saved network again on the saved coordinates and checks that the result equals `depth_raw` |

---

## 5. Orienting the output

### `run.orient_output(reference_celltype=None, reference=None, *, reference_high)`

The direction of the fitted coordinate is a mathematical convention. This sets it **after fitting**, from a reference with a known direction, and does not change the fit.

| argument | default | meaning |
|---|---|---|
| `reference_celltype` | `None` | a cell-type name from `data.celltypes`; its fractions are the reference (needs attached data) |
| `reference` | `None` | instead: a numeric pandas Series indexed by exactly the run's barcodes |
| `reference_high` | required, keyword only | `True`: larger reference values toward 1; `False`: toward 0 |

Give exactly one of `reference_celltype` and `reference`. The rule:

1. Compute one Spearman correlation between `run.isodepth` and the reference over all spots.
2. If its sign disagrees with `reference_high`, reverse the whole cohort: `isodepth` → 1 − `isodepth` and `depth_oriented` → −`depth_oriented`.
3. If the correlation is zero or undefined (for example a constant reference), nothing is reversed, the output is marked undetermined and an `OrientationWarning` is issued.

The reference only chooses the direction; its fraction may still be one of the features the model used.

### `OrientedOutput`

The value returned; the run itself is not changed.

| member | content |
|---|---|
| `out.isodepth` | Series, the oriented rank in [0, 1] |
| `out.depth_oriented` | Series, `run.depth_oriented`, negated if the cohort was reversed |
| `out.depth_raw` | Series, `run.depth_raw`, unchanged |
| `out.reference` | Series, the reference values used |
| `out.flipped`, `out.undetermined` | bool |
| `out.metadata` | dict: the reference, `reference_high`, correlation before and after, whether reversed or undetermined, and the source result |
| `out.to_frame()` | DataFrame: barcode, slide, unit, x, y, isodepth, depth_oriented, depth_raw, reference_value |
| `out.to_csv(path, overwrite=False)` | writes the frame and a `<path>.json` file with the metadata. **Refuses to replace existing files** unless `overwrite=True` |

---

## 6. Figures

All figure functions take the coordinate as `iso`: a pandas Series indexed by barcode (`out.isodepth`, `run.isodepth`). The `run.plot_…` methods take the same arguments as the functions in `cf.plotting`, without `data`; there `iso=None` means `run.isodepth`, and an `OrientedOutput` is also accepted.

### `run.plot_spatial(iso=None, **kw)` → `cf.plotting.plot_spatial`

```python
plot_spatial(data, iso, slides=None, ncol=4, s=6.0, cmap="viridis", vmin=None, vmax=None, invert_y=True,
             um_per_px=None, axis_label="isodepth (rank 0 -> 1)", title=None, panel_size=4.0, path=None, dpi=160)
```

The coordinate on the tissue: one panel per slide at the raw spot positions. All panels share one length scale and one colour scale.

| argument | default | meaning |
|---|---|---|
| `data` | required | a `SpatialData`, or a table with barcode, slide, x, y (the run method passes `run.coords`, so it works without attached data) |
| `iso` | required | the coordinate; values are coloured as given |
| `slides` | `None` | subset and order of slides; `None`: all |
| `ncol` | `4` | panels per row |
| `s` | `6.0` | dot size |
| `cmap` | `"viridis"` | colour map |
| `vmin`, `vmax` | `None` | colour limits; `None`: minimum and maximum over all plotted spots |
| `invert_y` | `True` | `True` for image pixel coordinates (row 0 at the top), as written by Space Ranger |
| `um_per_px` | `None` | micrometres per coordinate unit (one number or `{slide: number}`); `None` keeps input units |
| `axis_label` | `"isodepth (rank 0 -> 1)"` | colour-bar label |
| `title` | `None` | figure title |
| `panel_size` | `4.0` | panel size in inches |
| `path` | `None` | also save the figure here (`.png`, `.pdf` or `.svg`) |
| `dpi` | `160` | resolution of a saved raster image |

Returns a matplotlib figure.

### `cf.plotting.plot_celltype_fraction`

```python
plot_celltype_fraction(data, iso, groups=None, tag="run", compare=None, compare_label="comparison axis",
                       outdir=".", show=False, ncol=5, axis_label="isodepth (rank 0 -> 1)")
```

One panel per cell type: its fraction along the coordinate over all spots, as a smoothed average with a standard-error band. Panels are sorted by mean fraction.

| argument | default | meaning |
|---|---|---|
| `data` | required | `SpatialData` with the fractions |
| `iso` | required | the coordinate; it is ranked before plotting (a rank coordinate is unchanged) |
| `groups` | `None` | `{name: [cell types]}`: sum these cell types into one panel |
| `tag` | `"run"` | file-name prefix |
| `compare`, `compare_label` | `None`, `"comparison axis"` | a second coordinate drawn in orange, and its legend label |
| `outdir` | `"."` | output folder (the run method uses the result folder) |
| `show` | `False` | also display the figure; otherwise it is only saved |
| `ncol` | `5` | panels per row |
| `axis_label` | `"isodepth (rank 0 -> 1)"` | x-axis label |

Writes `<outdir>/<tag>_celltype_fraction.png` and returns its path. `plot_gene_expression(data, iso, genes, …, ncol=6, …)` has the same arguments plus `genes`, for total expression.

### `cf.plotting.CellTypeZ(z_dir, tag, sf_files=None, classes="", rscript=None, ez=None)`

Reads per-gene cell-type-specific expression: one table per gene, one row per spot, one column per cell type, with the estimated reads of the deconvolution.

| argument | default | meaning |
|---|---|---|
| `z_dir` | required | folder holding `<GENE>_Z_raw_<tag>.csv` |
| `tag` | required | the tag in those file names |
| `sf_files` | `None` | SpaceFold `.RData` objects from which a missing gene is extracted through R |
| `classes` | `""` | path to SpaceFold's `R/classes.R`, needed with `sf_files` |
| `rscript` | `None` | the R executable |
| `ez` | `None` | settings to estimate genes absent from the deconvolution from the reference profiles instead; such genes are flagged in the figures |

`zsource.get(gene)` returns the table of one gene (a DataFrame with barcode, one column per cell type and a matching key).

### `cf.plotting.plot_gene_celltype_stacked`

```python
plot_gene_celltype_stacked(gene, iso, zsource, data=None, groups=PRESET_SPLIT, normalize=True,
                           tag="run", outdir=".", show=False, axis_label="isodepth (rank 0 -> 1)")
```

How a gene's estimated expression is shared among cell types along the coordinate (stacked areas over all spots).

| argument | default | meaning |
|---|---|---|
| `gene` | required | gene name (matched case-insensitively) |
| `iso` | required | the coordinate |
| `zsource` | required | a `CellTypeZ` |
| `data` | `None` | needed only when `iso` is an array instead of a barcode-indexed Series |
| `groups` | `PRESET_SPLIT` | `{name: [cell types]}` summed into one band; the default names skin cell types and has no effect on other tissues |
| `normalize` | `True` | `True`: shares (0–1); `False`: stacked estimated reads |
| `tag`, `outdir`, `show`, `axis_label` | as above | |

Writes `<outdir>/<tag>_<GENE>_stacked_frac.png` (or `_abs.png`) and returns its path.

---

## 7. Tutorial helpers (this dataset only)

These live in `tutorials/small_intestine/scripts/` and are not part of cospacefold. The notebook imports them after adding that folder to `sys.path`.

### `scripts/fetch_data.py` (command line)

Downloads the tutorial data from the GitHub release (address and sha256 in `tutorials/small_intestine/DATA_ASSET.json`), checks the archive's sha256, unpacks it into `tutorials/small_intestine/` and checks the input files against `inputs/INPUT_LOCK.json`. Python standard library only.

| option | meaning |
|---|---|
| (none) | download (if the archive is not already in `tutorials/small_intestine/`), verify, unpack, check |
| `--archive <file>` | use an archive downloaded by other means |
| `--check` | only check an unpacked copy |

It stops without writing anything when the sha256 differs, when an archive member would land outside `inputs/`, `runs/`, `results/`, `source_data/` or `official_spacefold/` (or is a link), or when one of these folders already exists.

### `si_native.prepare_native_figures(task, axis, out_dir, rscript="Rscript", bp_file=None, sf_dir=None)`

Draws SpaceFold's own R figures on a given coordinate, or reuses figures already drawn for exactly this coordinate.

| argument | default | meaning |
|---|---|---|
| `task` | required | the `tutorials/small_intestine` folder (it holds `inputs/`; the notebook passes `TASK`) |
| `axis` | required | the coordinate, a barcode-indexed Series |
| `out_dir` | required | figure folder |
| `rscript` | `"Rscript"` | the R executable |
| `bp_file` | `None` | the BayesPrism object; needed only to draw new figures |
| `sf_dir` | `None` | SpaceFold's R code; needed only to draw new figures |

Reuse and failure handling:

- Finished figures are reused only if their recorded coordinate equals `axis` for every spot and every PDF still matches its rendered pages.
- A failed attempt is moved to `<out_dir>.failed_<time>`, so the same call can be run again after fixing the cause.

Returns `out_dir`.

### `si_native.show_figure(out_dir, prefix, ncol=1, width=900)`

Displays the pages of one SpaceFold figure. `prefix` is the figure name, `ncol` the number of pages per row, `width` the display width in pixels.

### `si_benchmark`

`si_benchmark` scores a coordinate against this dataset's frozen zone reference (`inputs/benchmark/reference.npz`, sha256 checked).

| function | content |
|---|---|
| `evaluate(frame, reference="inputs/benchmark/reference.npz")` | the default `reference` is relative to the current folder; the notebook passes the full path `REFERENCE`. `frame` needs barcode, slide, unit and isodepth for exactly the reference's 4,269 spots. The coordinate is used as given. Returns the eight metrics (pooled and mean within-unit Spearman with the continuous zone, four adjacent-zone AUROCs and their mean, mean W1 between units) and their coverage |
| `report(res)` | the metrics as text |
| `adjacent_roc(frame, reference=…)` | the ROC curves of the four adjacent zone pairs (the higher zone is the positive class) |
| `plot_adjacent_roc(roc, metrics, path_stem=None)` | one panel with the four curves; with `path_stem`, also writes `.png`, `.pdf` and `.csv` |

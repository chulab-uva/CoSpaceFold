# CoSpaceFold reference

This page collects the details behind the [README](../README.md) and the [small-intestine tutorial](../tutorials/small_intestine/README.md). Read the README first; come here when you need a specific detail. The tutorial has its own [API reference](../tutorials/small_intestine/tutorial/API_REFERENCE.md) with every argument and default of the calls it uses.

Contents:

1. [Installation](#installation)
2. [Input files](#input-files)
3. [Loading data](#loading-data)
4. [Fitting](#fitting)
5. [Results and output files](#results-and-output-files)
6. [Orienting the coordinate by a cell type](#orienting-the-coordinate-by-a-cell-type)
7. [Figures](#figures)
8. [Starting from prepared inputs (advanced)](#starting-from-prepared-inputs-advanced)
9. [How the coordinate is computed](#how-the-coordinate-is-computed)
10. [Which end of the coordinate is 0](#which-end-of-the-coordinate-is-0)
11. [How CoSpaceFold auto chooses the network size](#how-cospacefold-auto-chooses-the-network-size)
12. [The work folder and saved fits](#the-work-folder-and-saved-fits)
13. [Versions, reproduction and migration](#versions-reproduction-and-migration)

## Installation

CoSpaceFold needs Python 3.10 or newer on Linux or macOS. It is installed from its source code; it is not available from the public Python package index, so `pip install cospacefold` without a path does not work.

**Platforms.** The fits in this repository were made on Linux. On macOS, importing the package and loading saved results have been checked; macOS has no `/proc`, so the process identity recorded with each fit is reduced to the process id, and this is reported in the fit records. Native Windows is not supported: `cospacefold.runner` imports the POSIX-only `fcntl` module, so `import cospacefold` fails. On Windows, use WSL (Windows Subsystem for Linux).

The packages it needs are installed automatically: numpy, pandas, scipy, scikit-learn, PyTorch, matplotlib. Adding `[io]` to the install command also installs scanpy and anndata, which read Space Ranger `.h5` files and `.h5ad` files.

### Recommended: from a clone of the repository

This is the route described in the README. Clone the public repository (no GitHub account is needed) and install from its top folder, the one that contains `pyproject.toml`, written as `.`:

```
git clone https://github.com/chulab-uva/CoSpaceFold.git
cd CoSpaceFold
python -m pip install ".[io]"
```

`git checkout v0.2.3-review.1` before the install pins the reviewed release. To open the tutorial notebooks as well, add Jupyter: `python -m pip install ".[io]" jupyter`.

Without git, pip can install the package directly from the release tag (this installs the package only, without the tutorials):

```
python -m pip install "cospacefold[io] @ https://github.com/chulab-uva/CoSpaceFold/archive/refs/tags/v0.2.3-review.1.zip"
```

### From a wheel file

A wheel is a single prebuilt package file, useful for installing on a machine without the source folder. Build it in the source folder:

```
python -m pip wheel . --no-deps -w dist
```

This writes `dist/cospacefold-0.2.3-py3-none-any.whl`. Install that file:

```
python -m pip install dist/cospacefold-0.2.3-py3-none-any.whl
```

Then install the two packages that read `.h5` and `.h5ad` files:

```
python -m pip install scanpy anndata
```

### Using a GPU

CoSpaceFold uses an NVIDIA GPU (CUDA) when PyTorch can see one. If the PyTorch that pip installs does not support your GPU, first install the right PyTorch build following the instructions on pytorch.org, then install CoSpaceFold as above; pip keeps the PyTorch that is already installed.

### Reading BayesPrism `.RData` files

Cell-type fractions can also be read directly from a BayesPrism or PrismST `.RData` file. This uses R, which must be installed separately; CoSpaceFold calls `Rscript`. If `Rscript` is not on your path, set the environment variable `COSPACEFOLD_RSCRIPT` to its location or pass `rscript=` to the loading function.

## Input files

For each slide you provide four files. Spots are matched across the files by their Visium barcode.

**Counts.** The `filtered_feature_bc_matrix.h5` file from Space Ranger, or an `.h5ad` file with spots as rows. Duplicate gene names are made unique.

**Positions.** A CSV file with a header row. The barcode column is `barcode` (otherwise the first column is used). The horizontal position is read from `pxl_col_in_fullres` (or a column named `x`, `imagecol` or `px`) and the vertical position from `pxl_row_in_fullres` (or `y`, `imagerow`, `py`). The `tissue_positions.csv` file of Space Ranger 2.0 and later has this form. The older `tissue_positions_list.csv` has no header row; add one before use.

**Cell-type fractions** (called `theta` in the code). A CSV file whose first column holds the spot barcodes and whose other columns are the cell types, one value per spot and cell type; each row should sum to 1. Barcodes can be written plainly (`AAACAAGTATCTCCCA-1`) or with the slide name in front (`A1|AAACAAGTATCTCCCA-1`). Instead of a file you can pass a pandas DataFrame of the same shape, or a BayesPrism / PrismST `.RData` file (see [Installation](#reading-bayesprism-rdata-files)).

**Tissue units.** A CSV file with a barcode column (`barcode` or `Barcode`; otherwise the first column) and one more column with the unit label of each spot. Instead of a file you can pass a Python dictionary from barcode to unit label. A tissue unit is one continuous piece of tissue with its own depth direction; one slide can hold several units.

**How spots are matched and named.**

- A spot is kept if it appears in the counts and the positions and has cell-type fractions. Spots without fractions are dropped without an error, so compare the number of loaded spots with what you expect.
- A spot that is missing from the units file is put into a unit called `unit`.
- Unit labels get the slide name in front (`1` on slide `A1` becomes `A1_1`), unless they already start with it. A spot missing from the units file therefore ends up in `A1_unit`.
- Inside CoSpaceFold each spot is named `slide|barcode`, for example `A1|AAACAAGTATCTCCCA-1`, so that barcodes stay unique across slides.
- When several slides are loaded together, only the genes present on all slides are kept.

## Loading data

| function | use |
|---|---|
| `cf.load_slides([dict(...), dict(...)])` | several Space Ranger slides; each dictionary holds `counts`, `positions`, `theta`, `units` and `slide` |
| `cf.load_visium(counts, positions, theta, units=None, slide=None, keep_units=None)` | one Space Ranger slide |
| `cf.load_csv(counts, coords, theta, units=None, slide="S", genes_are_columns=True)` | one slide from a counts CSV (spots as rows; `genes_are_columns=False` if genes are rows) and a positions CSV |
| `data.select_units([...])` | keep only the listed units, using the names printed by `pd.Series(data.unit).value_counts()` |

File paths are given as text (for example `"data/A1_theta.csv"`).

`load_visium` also accepts `keep_units=`. It compares the labels exactly as they are read from the units file, before the slide name is added, so a numeric label must be given as a number. `select_units` after loading avoids this.

The loaded object (a `SpatialData`) holds `counts` (spots × genes), `genes`, `xy` (positions), `unit`, `slide`, `barcode` and `theta` (the fractions as a DataFrame), all in the same spot order. `data.celltypes` lists the cell-type names and `data.units` the unit names.

## Fitting

```python
run = cf.CoSpaceFold(data, workdir="runs/my_tissue").fit()            # CoSpaceFold default
run = cf.CoSpaceFold(data, workdir="runs/my_tissue").fit(tune=True)   # CoSpaceFold auto
```

| method | what it does |
|---|---|
| **CoSpaceFold default**, `.fit()` | fits a rough axis within each unit, selects the informative features, aligns the units, then trains the final network 30 times from different random starting points (seeds 0 to 29) with a fixed size (encoder layers [64, 64, 64], decoder layers [20, 20]) and keeps the one with the lowest training error |
| **CoSpaceFold auto**, `.fit(tune=True)` | first chooses the encoder and decoder sizes by five-fold cross-validation, then trains the same 30 final networks with the chosen size |

Both save everything in `workdir`, and the default and the auto result can live in the same `workdir`. The steps are described in [How the coordinate is computed](#how-the-coordinate-is-computed).

**Training time.** Measured once, for CoSpaceFold auto on the small-intestine tutorial data (4,269 spots, 12 units, 26 cell types, 35 selected features) on one NVIDIA GB10 GPU: features 5 s, rough axes and feature selection 67 s, cross-validation 2,956 s (36 network sizes × 5 folds × 3 seeds = 540 fits), 30 final networks 168 s; 3,196 s (53 min) in total. CoSpaceFold default runs the same steps without the cross-validation. `run.summary()["timing"]` reports these times for your own fit. CPU-only fits were not timed.

**Settings.** All settings are keyword arguments of `cf.CoSpaceFold(...)`. Their defaults are the training budgets and network sizes of the project's 2026-10-05 benchmark (the alignment step differs from that benchmark; see [Versions](#versions-reproduction-and-migration)). Settings that control how the work is executed (`device`, `threads`, `n_gpu_workers`, `n_cpu_workers`, `mi_procs`) do not change the model or the training procedure; numbers computed on a CPU and on a GPU can still differ slightly (see below).

| setting | default | meaning |
|---|---|---|
| `encoder`, `decoder` | `[64, 64, 64]`, `[20, 20]` | layer sizes of the final network; `[]` is a linear decoder |
| `seeds` | `0..29` | random starting points of the final network |
| `warmup_updates`, `joint_updates`, `lr` | 3000, 6000, 0.001 | training updates of the two training phases and the learning rate; `warmup_updates` must be at least 1 |
| `rough_updates`, `rough_seeds`, `rough_S_hidden`, `rough_A_hidden`, `rough_lr` | 10000, `[0, 1, 2]`, `[20, 20]`, `[10]`, 0.001 | the per-unit rough axes (run on the CPU, 1 thread) |
| `n_gene_pc`, `n_cell_pc` | 5, 5 | gene and cell-type components used for the rough axes |
| `mi_perm`, `mi_dfloor`, `mi_vote_frac` | 150, 0.10, 0.95 | the feature selection test |
| `cv_folds`, `cv_seeds`, `encoders`, `decoders`, `scan_decoder` | 5, `[0, 1, 2]`, 20 encoders, 15 decoders, `[20, 20]` | the size search of `fit(tune=True)` |
| `device`, `threads`, `n_gpu_workers`, `n_cpu_workers`, `mi_procs` | `"cuda"` if available, 2, 6, 6, 6 | execution only |
| `allow_reduced_budget` | `False` | must be `True` to use fewer updates, seeds, permutations or folds than the defaults (for quick tests); such results are marked `benchmark_grade: false` |

`benchmark_grade: true` means only that the default amounts of training were used; it does not mean that the numbers equal the benchmark.

On the CPU, results are reproducible on the same machine but not identical, bit for bit, to results on a GPU for the same seeds; the device of every fit is recorded.

## Results and output files

| attribute | content |
|---|---|
| `run.isodepth` | the result: a pandas Series with one value between 0 and 1 per spot (index: spot names). The values are ranks over all units together |
| `run.coords` | spot name, slide, unit, original x and y, and the per-unit centred and scaled coordinates used by the network |
| `run.summary()` | a short overview: chosen seed and network size, training error, direction, numbers of spots, units and features, device, timing |
| `run.depth_raw` | the output of the chosen network before ranking |
| `run.depth_oriented` | `depth_raw` after the direction step (see [Which end of the coordinate is 0](#which-end-of-the-coordinate-is-0)), before ranking |
| `run.anchor`, `run.anchor_target` | the aligned coordinate that the network training starts from (ranked, and its standardized form) |
| `run.selected`, `run.seed_table` | the chosen seed and the training error of every seed |
| `run.cv_table`, `run.folds` | the size-search table and the cross-validation fold of each spot (auto only) |
| `run.config`, `run.info` | settings, software versions and the run's bookkeeping |
| `run.model()`, `run.recompute_depth()` | the chosen network rebuilt from its saved weights, and a check that it reproduces `depth_raw` |

**`run.to_csv(path)`** writes one row per spot with the columns `barcode` (spot name), `slide`, `unit`, `x`, `y`, `isodepth`, `depth_oriented`, `depth_raw` and `anchor`. It overwrites an existing file.

**Reloading.** `cf.load_run(workdir, tuned=False)` reloads the default result, `tuned=True` the auto result; nothing is refitted. A reloaded run can draw `run.plot_spatial()` directly. Profile plots need the data: `run.attach(data)` adds it, and the spots must be the same and in the same order as when fitting.

## Orienting the coordinate by a cell type

The fitted coordinate has no built-in anatomical direction. `orient_output` reverses it, if needed, so that a cell type you name lies at the end you choose:

```python
out = run.orient_output(reference_celltype="Suprabasal", reference_high=False)
```

- `reference_celltype` is one of your cell-type names (`data.celltypes`). The run must hold the fractions: a run fitted from loaded data does; a run reloaded with `load_run` needs `run.attach(data)` first.
- Instead of a cell type you can give any number per spot as a pandas Series whose index is exactly the run's spot names: `run.orient_output(reference=values, reference_high=True)`. Missing, extra or duplicated spot names and missing values are rejected.
- `reference_high=True` means: the reference should tend to increase toward isodepth 1. `reference_high=False`: toward 0. It must be `True` or `False`. Only the direction of the coordinate is chosen: a reference that peaks in the middle of the tissue still peaks in the middle.

**How the decision is made.** CoSpaceFold computes one Spearman correlation between the isodepth and the reference over all spots of all units. If its sign disagrees with `reference_high`, every value is reversed: isodepth becomes 1 − isodepth (and `depth_oriented` changes sign). Nothing is changed unit by unit and nothing is re-ranked. If the reference or the coordinate is constant, or the correlation is zero, the direction cannot be decided: you get an `OrientationWarning` and the coordinate is left as it was.

**What you get.** `out` is a separate copy: `out.isodepth`, `out.depth_oriented`, `out.depth_raw`, `out.reference` and `out.metadata` (the reference used, the correlation before and after, whether it was reversed). The fitted run, its saved files and `run.isodepth` stay as they were; calling `orient_output` again starts from the fitted coordinate. Use the copy in figures with `run.plot_spatial(out)` or `iso=out`, and save it with `out.to_csv(path)`. This writes the CSV (columns `barcode`, `slide`, `unit`, `x`, `y`, `isodepth`, `depth_oriented`, `depth_raw`, `reference_value`) and a file `path + ".json"` that records how the orientation was decided. It does not overwrite existing files unless you pass `overwrite=True`.

**What a reversal changes.** The distance between two spots on the coordinate, and the Wasserstein (W1) distance between the coordinate distributions of two units, do not change. Correlations with any fixed quantity change sign, and an AUROC computed for a fixed direction becomes 1 − AUROC. When you report a number, say whether it was computed on the fitted or on the oriented coordinate (and with which reference).

The [small-intestine notebook](../tutorials/small_intestine/tutorial/CoSpaceFold_small_intestine_auto.ipynb) shows how to orient a fitted coordinate using a cell-type fraction.

## Figures

| function | what it draws |
|---|---|
| `run.plot_spatial()` or `cf.plotting.plot_spatial(data, axis)` | the coordinate on the tissue: spots at their original positions, one panel per slide, the same length scale and colour scale in all panels. `um_per_px=` converts positions to µm. Returns the figure; `path=` also saves it |
| `run.plot_celltype_fraction()` or `cf.plotting.plot_celltype_fraction(data, axis)` | each cell-type fraction along the coordinate |
| `run.plot_gene_expression(genes)` or `cf.plotting.plot_gene_expression(data, axis, genes)` | the normalized total expression of each gene along the coordinate |
| `run.plot_gene_celltype(gene, zsource)` | cell-type-specific expression of one gene along the coordinate (see below) |
| `run.plot_celltype_gene_matrix(genes, zsource)` | several genes × cell types in one figure |

**Which coordinate is plotted.** The `run.` methods use `run.isodepth` unless you pass `iso=`: either the result of `run.orient_output(...)` or a pandas Series indexed by exactly the run's spot names. The `cf.plotting.` functions take the coordinate as their second argument. Spot names are matched; duplicated names raise an error and spots without a value are reported.

**How the profiles are computed.** The horizontal axis is the coordinate from 0 to 1. The line is a smoothed average: at each position, spots are weighted by their distance on the coordinate with a Gaussian weight whose width adapts to the local density of spots. The shaded band is the standard error of that weighted average. Gene expression is normalized per spot: the gene's count is divided by the spot's total count, multiplied by 10,000 and transformed as log(1 + x). `plot_celltype_fraction`, `plot_gene_expression` and `plot_gene_celltype` first convert the given coordinate to ranks between 0 and 1. `plot_celltype_gene_matrix` and `plot_stacked_compare` use the values as given, so give them a coordinate between 0 and 1 such as `run.isodepth`. `plot_spatial` colours the values as given.

**Profile plots need the data.** They use the counts and fractions, so a reloaded run needs `run.attach(data)`. `plot_spatial` uses the positions saved with the run and works without the data.

**Cell-type-specific expression.** These figures need, for each gene, an estimate of the gene's expression in each cell type of each spot, produced by a deconvolution method that estimates it. It cannot be derived from the fractions and the total expression. Save one CSV file per gene in one folder, named `<GENE>_Z_raw_<tag>.csv` with the gene symbol in capital letters (for example `KRT14_Z_raw_my_tissue.csv`). Each file has a `barcode` column with the spot names in the `slide|barcode` form and one column per cell type. Badly formed or duplicated spot names raise an error; if only some spots match, the numbers are reported.

```python
zsource = cf.plotting.CellTypeZ("celltype_expression", tag="my_tissue")
run.plot_gene_celltype("Krt14", zsource, groups={}, outdir="results", show=True)
```

`groups={}` plots every cell type separately. Without it (`groups=None`), `plot_gene_celltype` and `plot_celltype_gene_matrix` merge skin cell types into "epidermis" and "hair follicle"; names that do not occur in your data are ignored. In `plot_celltype_gene_matrix`, a gene without a file is shown as a single row of total expression, labelled "(total)". Spot names of the form `A1Dec2024_...|barcode`, used in an earlier project, are also accepted. The optional `ez=` argument of `CellTypeZ` computes an analytic estimate for genes outside the deconvolution; those genes are listed in `EZ_derived_<tag>.txt` and labelled `E[Z]` in the matrix figures.

## Starting from prepared inputs (advanced)

Besides loaded Space Ranger data (`SpatialData`), `cf.CoSpaceFold` accepts two kinds of prepared input. Use them only when earlier steps were computed elsewhere.

| input | what you provide | what CoSpaceFold computes |
|---|---|---|
| `SpatialData` (from `load_slides`, `load_visium`, `load_csv`) | counts (spots × genes), gene names, positions, unit and slide per spot, spot names, cell-type fractions (spots × cell types) | everything |
| `cf.PreparedFeatures` | the first-step features: `genePC` and `cellPC` (spots × cell types each), `ctfrac` (spots × cell types), `ctnames`, `xy`, `unit`, `bc`; `PreparedFeatures.from_npz` reads the benchmark feature files | the rough axes, the feature selection, the alignment and the final network |
| `cf.FinalInput` | the input of the final network: targets `A` (spots × features, float32), the aligned coordinate `zt`, per-unit coordinates `co`, the unit indicator matrix `Bm`, `bc`, `unit`, `unit_order`; `FinalInput.from_npz` reads the benchmark `S1_inputs.npz` | the final network only |

`SpatialData` and `PreparedFeatures` always compute a new alignment in this version. `FinalInput` starts after the alignment and uses its `zt` exactly as given. A `FinalInput` file written by version 0.1 (or the benchmark's `S1_inputs.npz`) therefore keeps the old alignment, which was oriented by a reference cell type; fitting it does not give a current result. To get the current alignment for such data, start from `PreparedFeatures` or `SpatialData`, in a new work folder.

Every input checks that its rows line up (one row per spot, unique spot names, unit labels consistent with `Bm`) and refuses inputs that do not. Units are only removed when you ask for it. When a run starts from prepared input, `run.info["mode"]` and `run.result["input_provenance"]` record which steps came from elsewhere; say so when you report results.

A `FinalInput` file written by version 0.1 may contain `ref_celltype`, `ref_high` or `orient_ref`. They are kept only as a record (`FinalInput.legacy_orientation`, with a `LegacyOrientationWarning`); nothing uses them.

## How the coordinate is computed

In short: CoSpaceFold first fits a rough depth axis inside each unit, then finds the features (gene components and cell-type fractions) that change along these axes, aligns the units' axes with one another, and finally trains one network for all units, started from that alignment. The details:

1. **Features** (from loaded data only): per unit, a spatial test of each gene that does not depend on the orientation of the tissue; the union of the spatially variable genes; analytic Pearson residuals of their raw counts; K gene principal components (K = number of cell types). Also K principal components of the standardized cell-type fractions.
2. **Rough axis per unit**: a GASTON network (hidden layers [20, 20] for space, [10] for expression; ReLU; Adam, learning rate 1e-3) maps the unit's standardized positions to the first 5 gene components and the first 5 cell-type components. 10,000 full-batch updates on the CPU (1 thread), seeds 0, 1 and 2; the seed with the lowest final training loss is kept (ties: lowest seed). The gradient of the axis gives a second, lateral coordinate. The sign of a rough axis is arbitrary and is not corrected.
3. **Feature selection**: a symmetric permutation test of mutual information between each of the K gene components and K cell-type fractions and the within-unit rank of the rough axis (150 permutations). A feature is kept when the test is valid in at least floor(0.95 × number of units) units with a median mutual-information advantage of at least 0.10. Mutual information does not depend on the direction of an axis; the estimator's tiny tie-breaking noise can change its last digits (for the three benchmark datasets the selections are identical; see `../CHANGELOG_zh.md`).
4. **Alignment**: the units' rough axes are aligned on the selected features by an exact calculation (`cospacefold.align.spectral_align`). Model: every selected standardized feature is `F_j = a_j + b_j * d`, with `d = alpha_u + beta_u * z` inside unit u, where `z` is the unit's rough axis and `beta_u` may be negative. Solution: inside every unit each feature is replaced by its least-squares straight-line fit on the rough axis, the result is centred over all units, and `d` is its leading singular vector. There is no iteration and no starting value, and reversing or rescaling any unit's rough axis does not change the result. The ranked `d` and its standardized form `zt` are the starting coordinate of the final network.
   - An error is raised when the two largest singular values are numerically equal, when there is no shared signal, when a unit's rough axis is constant, or when the input contains non-finite values.
   - An `AlignmentWarning` is given when the two largest singular values are close, namely when the square of their ratio, (σ2 / σ1)², is at least 0.9, or when a unit is flat on the aligned coordinate. A unit is flat when `|beta_u| * sd(z_u) / sd(d)` is at most 1e-6; its spots then have no meaningful order within the unit. A separate warning says so when every unit is flat.
   - These checks never change the coordinate; they are written to `upstream/upstream.json` in the work folder.
5. **Final network**: an encoder [64, 64, 64] maps (per-unit centred and scaled positions + unit indicator) to a single depth value; a decoder [20, 20], shared by all units, maps that depth to the selected features. ReLU, float32, full batch, Adam with learning rate 0.001. First 3000 warm-up updates (loss = MSE(decoder(zt), A) + MSE(encoder(x), zt)), then 6000 joint updates (loss = MSE(decoder(encoder(x)), A)), with one Adam optimizer throughout. The warm-up cannot be switched off. Seeds 0 to 29, each from fresh random weights.
6. **Choice of seed**: the seed with the lowest training error of its final weights (float64 mean squared error over all spots and features); ties go to the lowest seed. No benchmark or marker value is used.
7. **Direction and ranking**: the output is reversed at most once, as a whole, so that it runs in the same direction as the starting coordinate `zt` (reversed when the Spearman correlation with `zt` is negative; when it is zero or undefined, nothing is reversed and this is reported). The values are then ranked over all spots: `(rank − 1) / (N − 1)`. No unit is reversed, shifted or rescaled on its own, and no cell type, marker or image is used.

## Which end of the coordinate is 0

`d` and `−d` explain the features equally well, and so do the final coordinate and its reverse: the data cannot tell which end is superficial or deep, crypt or villus. CoSpaceFold therefore fixes the direction by a rule that uses no reference: the selected feature with the largest absolute loading on the aligned coordinate increases along it (on exact ties, the first such feature). The final coordinate is then turned, if needed, to run with it. The feature that decided the sign is recorded in `upstream/upstream.json`. The rule is deterministic, but it is not an anatomical statement, and it can differ from the direction that version 0.1 reported for the same data. To fix a biological direction, use [orient_output](#orienting-the-coordinate-by-a-cell-type).

## How CoSpaceFold auto chooses the network size

Candidates: 20 encoders (from `[32]` to `[512, 512, 512]`, at most 3 hidden layers) and 15 decoders (`[]`, a linear decoder, and `[3]` to `[40, 40, 40]`), in a fixed order (`cospacefold.tuning`). The search has four stages:

- A: decoder `[20, 20]` with every encoder; the best encoder is kept.
- B: that encoder with every decoder; the best decoder is kept.
- C: if that decoder is not `[20, 20]`, the two next-best encoders of stage A are tried with it.
- D: the best of all tested pairs is chosen.

Each candidate is trained in full (3000 + 6000 updates) on the training spots of each fold. The held-out spots are used once, after training, to compute the reconstruction error. Folds: within each unit, spots are sorted by name, shuffled once with a fixed random seed and split into 5 parts; all candidates use the same folds. Score: for each of the seeds 0, 1 and 2 the mean over the 5 folds, then the mean over the seeds. A candidate with a missing or non-finite value is never chosen. Ties: fewer parameters, then the earlier encoder, then the earlier decoder. The chosen size is then trained with the same 30 seeds as the default.

The features, rough axes, selection and alignment are computed once from all spots, not separately per fold. The cross-validation error is used only to choose the network size; it does not measure anatomical accuracy.

## The work folder and saved fits

Each training run (each seed, fold or rough axis) runs in its own process and saves its initial and final weights, results and a `run_meta.json` file (settings, input fingerprint, versions, file checksums) in its own folder in the work folder. `logs/lifecycle.jsonl` records every start and finish.

- A saved fit is **reused** only when its log shows that it finished successfully, its files are intact, and it was made with the current method version and package code. Otherwise CoSpaceFold does not silently reuse it.
- A fit that clearly failed blocks the run; `fit(retry_failed=True)` moves it aside (to `_discarded/`) and trains it again.
- A fit whose outcome is unclear (started but never finished, or contradictory records) is not retried automatically. It needs an explicit decision, `cf.resolve_review(workdir, task_id, reviewer, note)`, which is refused if the fit ever succeeded. A damaged log blocks the whole work folder.
- A fit that succeeded but whose files were later damaged or lost is never retrained automatically: restore the original files (their checksums are in the log; `cospacefold.records.note_restoration` records the restoration) or use a new work folder.
- A work folder belongs to one dataset (every array, including positions, labels and names), one unit order, one device, one set of settings and one method version. Anything else raises a `CacheMismatchError`; nothing is overwritten.
- A work folder made with another version of the package code or of its libraries is also refused. If you have checked that the numbers are unchanged, `cf.accept_code_lineage(workdir, recorded_md5, reason)` declares it reusable for the current version. This must be declared again for each later version and cannot bridge different method versions.
- Results of versions 0.2.0 to 0.2.2 can still be loaded (`load_run`) and oriented (`orient_output`) with 0.2.3. To continue fitting in such a work folder, use a new work folder or declare it with `accept_code_lineage`. The same rule applied between earlier versions (0.2.0 → 0.2.1, 0.2.1 → 0.2.2); none of these version changes altered the numbers.
- A work folder of version 0.1 is never reused by 0.2, even for steps whose numbers did not change; start 0.2 analyses in a new work folder.
- The default and the auto results are stored in separate folders (`results/default__<size>`, `results/tuned__<size>`), even when they use the same network size; each has a checksum list that `load_run` verifies.
- Unit labels are never used directly as folder names; `rough/UNIT_DIRS.json` maps folder names to labels.

## Versions, reproduction and migration

**Version 0.1, the benchmark and this version.** The 2026-10-05 benchmark was computed with the procedure of version 0.1.0, which aligned the units with an iterative method oriented by a reference cell type. Version 0.2 replaces that step by the exact calculation and the direction rule described above, and trains its final networks from that alignment. It therefore does not claim numbers identical to 0.1.0 or to the benchmark. On the stored features and rough axes of the three benchmark datasets (without training networks), the 0.2 alignment equals the 0.1 alignment up to one reversal, with identical ranks at every spot, and the feature selection without the reference cell type selects the same features (`../CHANGELOG_zh.md`). The final networks of 0.2 were not rerun to reproduce the benchmark. The small-intestine tutorial contains one new 0.2.3 fit of one benchmark dataset; it is a tutorial result, not the benchmark result. The reported benchmark numbers are reproduced from the frozen predictions and references in [`../benchmarks/`](../benchmarks/).

**Tutorial.** [`../tutorials/small_intestine/`](../tutorials/small_intestine/README.md) contains the real-data example for version 0.2.3, including a saved CoSpaceFold auto fit and all notebook results.

**Examples.** `../examples/run_skin.py` and `../examples/run_small_intestine.py` run CoSpaceFold default or auto from the command line.

**Migration.**

- From 0.1: `../MIGRATION_0.2_zh.md` (in Chinese) lists the removed settings, the new alignment and orientation, the separation of saved results and how to read old results.
- From the project's earlier, unreleased `skindepth` package: its old defaults (4 seeds, 2000 updates, separate encoder and decoder cross-validation) are not available; the loading functions, the feature step and the selection use the same algorithms (`../PROVENANCE.md`); `SkinData` is another name for `SpatialData`; a second coordinate can be drawn in the profile plots with `compare=`.

# CoSpaceFold auto on mouse small intestine

[`tutorial/CoSpaceFold_small_intestine_auto.ipynb`](tutorial/CoSpaceFold_small_intestine_auto.ipynb) applies CoSpaceFold auto to two Visium slides of mouse small intestine from the SpaceFold study (12 tissue units, 4,269 spots, 26 cell types from an existing BayesPrism deconvolution). Along the new coordinate it draws:

- cell-type distributions;
- cell-type-specific gene expression, using SpaceFold's plotting code with the CoSpaceFold coordinate in place of SpaceFold's own.

**Reading only.** GitHub shows the notebook with all its results; nothing needs to be installed or downloaded for that.

**Running it** needs the repository, the package and the tutorial data, which are a separate download (below). [`tutorial/API_REFERENCE.md`](tutorial/API_REFERENCE.md) lists every argument and default of the calls the notebook uses, including the training budget and the candidate network sizes of CoSpaceFold auto.

## What this fit is, and what it is not

The saved fit was made with this package version (0.2.3, with the exact spectral alignment that needs no reference cell type), from the raw counts, with all default settings. It is a tutorial result. It is **not** the fit behind the small-intestine numbers of the project's benchmark, which used an earlier procedure: the network size, the selected seed and the metrics of section 8 are not expected to equal those numbers. The benchmark numbers are reproduced from frozen predictions in [`../../benchmarks/`](../../benchmarks/).

## Folder layout

| folder | content | where it comes from |
|---|---|---|
| `tutorial/` | the notebook, this tutorial's `API_REFERENCE.md` and a pointer README | this repository |
| `scripts/` | tutorial helpers (`si_native.py`, `si_benchmark.py`, `si_inputs.py`), `fetch_data.py`, and the scripts that prepared the inputs, fitted the model and drew the SpaceFold figures (see `scripts/RUN_ORDER.md`) | this repository |
| `DATA_ASSET.json` | name, address and sha256 of the data download | this repository |
| `DATA_NOTICE.md` | sources, licenses and changes of the data and third-party code in the download | this repository and the data download |
| `inputs/` | counts, positions, BayesPrism cell-type fractions, tissue units, the spot list (`cohort.csv`), the gene table (`features.tsv`), `INPUT_LOCK.json`; `inputs/benchmark/`: the frozen zone reference of section 8 | data download |
| `runs/si_auto/` | the selected model of the saved CoSpaceFold auto fit and all selection scores; the other trained networks are not included, so it can be loaded but not resumed (`TRAIN = True` starts a new fit in `runs/si_auto_refit`) | data download |
| `results/` | the coordinate tables, `RUN_SUMMARY.json`, the SpaceFold figures of the saved fit (`spacefold_cartography/si_auto/`); the notebook writes its own figures to `results/notebook/<run>/` | data download |
| `source_data/` | `SI.sig.bp.rdata`, the BayesPrism output of the SpaceFold tutorial (used only to draw new SpaceFold figures) | data download |
| `official_spacefold/` | SpaceFold's R plotting code with its `DESCRIPTION` and the GPL-2 and GPL-3 texts (used only to draw new SpaceFold figures) | data download |

## Setup

You need Python 3.10 or newer on Linux or macOS (on Windows, use WSL; see the main [README](../../README.md#installation)), preferably in a new Python environment, and about 1 GB of free disk space: the unpacked data are 248 files, 386 MB, plus the downloaded archive.

**Step 1. Install CoSpaceFold** from the top folder of the cloned repository (once; there is no separate package copy in this tutorial), together with Jupyter and PyMuPDF, which turns the SpaceFold PDF figures into images:

```
git clone https://github.com/chulab-uva/CoSpaceFold.git
cd CoSpaceFold
python -m pip install ".[io]" jupyter pymupdf
```

**Step 2. Download the tutorial data.** From the same top folder:

```
python tutorials/small_intestine/scripts/fetch_data.py
```

This downloads `cospacefold-small-intestine-data-v0.2.3.tar.gz` from the GitHub release `v0.2.3-review.1` (no account needed), checks its sha256 against `DATA_ASSET.json`, unpacks it into `tutorials/small_intestine/` and checks the input files against `inputs/INPUT_LOCK.json`. It never overwrites existing folders. To download the file yourself (browser, `curl -LO`), use the address in `DATA_ASSET.json`, then run `fetch_data.py --archive <file>`.

**Step 3 (only to draw new SpaceFold figures).** Install R and, in R, the packages mixtools, mclust, expm, beeswarm, RColorBrewer, msir and jsonlite:

```
Rscript -e 'install.packages(c("mixtools", "mclust", "expm", "beeswarm", "RColorBrewer", "msir", "jsonlite"))'
```

If `Rscript` is not on your path, set the environment variable `COSPACEFOLD_RSCRIPT` to its location. The figures of the saved fit are included, so this step is not needed to run the notebook as delivered. The SpaceFold and BayesPrism R packages are not needed.

## Run the notebook

From the top folder of the repository:

```
jupyter notebook tutorials/small_intestine/tutorial/CoSpaceFold_small_intestine_auto.ipynb
```

The notebook finds its data relative to its own folder (`..` = `tutorials/small_intestine`).

- **`TRAIN = False` (default, a few minutes).** Loads the saved fit and its SpaceFold figures. The figures are reused only after a spot-by-spot check that they were drawn on the same coordinate. The saved fit was made with Python 3.12.3 and torch 2.14.0 (CUDA 13.0); with other library versions, `cf.load_run` warns that the run was trained with another torch version and "produced by another version of the package code" (the recorded code identity includes the library versions). The saved results are still loaded exactly as stored; the warnings only matter if you continue training in that work folder.
- **`TRAIN = True`** (first code cell) fits CoSpaceFold auto again with the full default budget: the staged search of network sizes, each with 5 folds × 3 seeds, then 30 final seeds. The saved fit took 53 minutes on one NVIDIA GB10 GPU (details in `results/RUN_SUMMARY.json`). The new fit and its new SpaceFold figures go to separate `si_auto_refit` folders; new SpaceFold figures need step 3. A refit on other hardware is not expected to reproduce the saved fit bit for bit.

## Package API and tutorial helpers

- **Package API.** Calls written `cf.…`, and the methods of the objects they return (`run.…`, `out.…`), come from the CoSpaceFold package and work on any dataset:
  - `cf.load_slides` / `cf.load_visium` / `cf.load_csv`;
  - `cf.CoSpaceFold(...).fit(...)`, `cf.load_run`;
  - `run.orient_output`, `run.plot_spatial`, `cf.plotting.*`, `run.to_csv`.
- **Tutorial helpers.** The scripts in `scripts/` are written for this dataset:
  - `si_native.py` draws SpaceFold's R figures;
  - `si_benchmark.py` computes metrics against this dataset's zone reference;
  - `si_inputs.py`, `prepare_si_inputs.py`, `export_gene_table.py` and `train_si_auto.py` prepared the inputs and ran the saved fit (archival; you do not need to run them).
- **Your own data.** The last section of the notebook shows the minimal calls (not run).

## Default or auto

| mode | call | to load a saved result |
|---|---|---|
| CoSpaceFold default | `.fit(tune=False)` (fixed network size) | `cf.load_run(workdir, tuned=False)` |
| CoSpaceFold auto (this tutorial) | `.fit(tune=True)` (network size chosen by a staged five-fold cross-validation) | `cf.load_run(workdir, tuned=True)` |

All other settings are keyword arguments of `cf.CoSpaceFold`. Their defaults are in `cf.S1_DEFAULTS`; [`tutorial/API_REFERENCE.md`](tutorial/API_REFERENCE.md) lists and explains them.

## What to keep in mind

- The coordinate is oriented after fitting so that the top-zone enterocyte fraction tends to increase toward 1, which points it toward the villus tip. This step only chooses the direction; it does not change the fit. (Cell-type fractions, possibly including this one, are among the features the fit uses.) The values 0 and 1 are the ends of the ranking, not identified anatomical boundaries.
- The SpaceFold figures use SpaceFold's background selection and smoothing, recomputed on the new coordinate. They do not use the SpaceFold tutorial's final step, which keeps some cell types only on one half of the coordinate.
- Cell-type fractions and cell-type-specific expression come from the existing BayesPrism deconvolution of these slides; CoSpaceFold does not deconvolve. Cell-type-specific expression is not computed from fractions and total expression.

## Benchmark metrics of the tutorial fit

Section 8 of the notebook uses a tutorial helper. It scores the oriented coordinate against the project's frozen zone reference (`inputs/benchmark/reference.npz`) with `scripts/si_benchmark.py`: Spearman correlations with the continuous zone, adjacent-zone AUROCs and the mean W1 distance between units. It needs only numpy, scipy and pandas, and works for the saved fit and for a refit. The reference exists only for these 4,269 spots. From `tutorials/small_intestine/`:

```
python scripts/si_benchmark.py results/si_auto_isodepth_oriented.csv
```

These are metrics of the tutorial fit, not the benchmark's reported numbers (see above).

## Data sources and attribution

The Visium data and the BayesPrism output come from the SpaceFold study's figshare dataset (CC BY 4.0); the SpaceFold R plotting code is distributed under GPL-2 or GPL-3. [`DATA_NOTICE.md`](DATA_NOTICE.md) gives the citation, the licenses, the original files and every change made for this tutorial. The same notice is in the data download. The SpaceFold study is Niec, Chu et al., *Cell Stem Cell* 2022.

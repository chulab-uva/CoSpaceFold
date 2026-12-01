# CoSpaceFold

CoSpaceFold places the spots of several tissue units on one shared one-dimensional tissue axis. A tissue unit is a separately oriented piece of tissue, such as a strip of skin or a section of intestine; one slide can hold several.

From raw counts, spot positions, unit labels and cell-type fractions, CoSpaceFold gives every spot a value between 0 and 1, the *isodepth*. The shared axis is meant for comparing corresponding positions across units (for example along the crypt–villus direction) and for following composition and expression along them. The model uses spatially varying gene expression and cell-type fractions together; no reference cell type or marker gene is needed to fit it.

## How it works

1. **Features.** A rotation-invariant spatial gene test finds spatially variable genes in each unit. Principal components of the Pearson residuals of their union summarize gene expression. A separate PCA of the cell-type fractions gives cell-type components.
2. **Rough axes.** A small network from GASTON fits a rough axis in each unit, using the leading gene and cell-type components as its targets.
3. **Feature selection.** Gene components and the original cell-type fractions are kept when their mutual information with the rough axis exceeds that with the lateral direction, consistently across units. The kept features are what the final model reconstructs.
4. **Alignment.** An exact spectral solution, with no iteration, puts all rough axes on one scale; the result is the *anchor*.
5. **Final model.** An encoder maps spot position and unit to one depth value; a shared decoder maps it back to the selected features. Training has two phases:
   - a warm-up, in which the encoder is fitted to the anchor and the decoder reconstructs the features from it;
   - joint training, in which encoder and decoder together reconstruct the features.

   This runs from 30 seeds, and the lowest training error wins.
6. **Output.** The depth is ranked over all spots of all units.

**CoSpaceFold default** uses a fixed network size (encoder `[64, 64, 64]`, decoder `[20, 20]`). **CoSpaceFold auto** (`fit(tune=True)`) first chooses the size by a staged five-fold cross-validation over 20 encoders and 15 decoders; the steps before the final model are computed once and shared by all folds.

## Installation

CoSpaceFold requires Python 3.10 or newer on Linux or macOS and is installed from this repository (it is not on PyPI). No GitHub account is needed.

- **Platforms.** The fits in this repository were made on Linux. On macOS, importing the package and loading saved results have been checked. Native Windows is not supported: the package uses the POSIX-only `fcntl` module, so `import cospacefold` fails there. On Windows, use WSL (Windows Subsystem for Linux).

Install it, preferably in a new Python environment:

```
git clone https://github.com/chulab-uva/CoSpaceFold.git
cd CoSpaceFold
python -m pip install ".[io]"
```

To install exactly the reviewed release, run `git checkout v0.2.3-review.1` before the `pip install`. Without git, download and unpack the source archive of that release and run the same `pip install` inside the unpacked folder:

```
https://github.com/chulab-uva/CoSpaceFold/archive/refs/tags/v0.2.3-review.1.zip
```

- **Dependencies.** pip installs numpy, pandas, scipy, scikit-learn, PyTorch and matplotlib. `[io]` adds scanpy and anndata to read `.h5` / `.h5ad` files. Add `jupyter` for the notebooks.
- **GPU.** Training uses an NVIDIA GPU when PyTorch can use CUDA, otherwise the CPU; Apple GPUs are not used. If the PyTorch that pip installs does not support your GPU, install the right PyTorch build first (see pytorch.org); pip keeps it.
- **R.** R is optional. Fitting and the CSV workflow do not need it; it is used only for `.RData` inputs (BayesPrism or PrismST fractions, per-gene cell-type expression from SpaceFold objects), through `Rscript` or `COSPACEFOLD_RSCRIPT`.
- **Check.** `python -c "import cospacefold; print(cospacefold.__version__)"` prints `0.2.3`.

## Quick start

For each slide, CoSpaceFold reads four inputs:

- Space Ranger counts (`.h5` or `.h5ad`);
- spot positions, a CSV with a header in which `pxl_col_in_fullres` is x and `pxl_row_in_fullres` is y;
- cell-type fractions, spots × cell types with rows summing to about 1;
- the unit of each spot, a CSV with a barcode column and a unit column.

The inputs are matched by barcode, and only spots present in the counts, positions and fractions are kept, so check the number loaded. Barcodes become `slide|barcode`, units get the slide name in front, and spots missing from the unit file go into `<slide>_unit`.

```python
from pathlib import Path
import cospacefold as cf

data = cf.load_slides([
    dict(counts="A1_filtered_feature_bc_matrix.h5", positions="A1_tissue_positions.csv",
         theta="A1_theta.csv", units="A1_tissue_units.csv", slide="A1"),
    dict(counts="B1_filtered_feature_bc_matrix.h5", positions="B1_tissue_positions.csv",
         theta="B1_theta.csv", units="B1_tissue_units.csv", slide="B1"),
])
print(data)        # spots, genes, cell types, slides and units after matching

run = cf.CoSpaceFold(data, workdir="runs/default").fit()             # CoSpaceFold default
# run = cf.CoSpaceFold(data, workdir="runs/auto").fit(tune=True)     # CoSpaceFold auto

print(run.summary())                     # network size, selected seed, numbers of spots, units and features
Path("results").mkdir(exist_ok=True)
run.to_csv("results/isodepth.csv")       # one row per spot
run.plot_spatial(path="results/isodepth_map.png")
run.plot_celltype_fraction(outdir="results", show=True)
run.plot_gene_expression(["Gene1", "Gene2"], outdir="results", show=True)
```

Replace the file names and the slide labels (`A1`, `B1`) with your own, and `Gene1`, `Gene2` with names exactly as in `data.genes`.

**Work folder and settings.** A fit trains 30 final networks (auto adds several hundred cross-validation fits), all recorded in `workdir`; repeating the same call reuses them. Use a new `workdir` when the data, settings or package version change. Model and training settings are keyword arguments of `cf.CoSpaceFold` ([`docs/REFERENCE.md`](docs/REFERENCE.md) lists their defaults); `fit()` only takes the switches `tune` and `retry_failed`.

**Training time.** One measured example: CoSpaceFold auto on the small-intestine tutorial data (4,269 spots, 12 units, 26 cell types) took 53 minutes on one NVIDIA GB10 GPU. Of this, 49 minutes were the cross-validation (540 fits), 3 minutes the 30 final networks and about 1 minute the features, rough axes and feature selection. CoSpaceFold default skips the cross-validation. The time grows with the number of spots and units; CPU-only fits were not timed.

To reopen a finished fit, load the data the same way and run:

```python
run = cf.load_run("runs/default", tuned=False).attach(data)          # tuned=True for an auto fit
```

**Orienting the axis.** Which end of the fitted axis is 0 is a mathematical convention, not an anatomical one. To set it by a cell type of known position, give its exact name from `data.celltypes`:

```python
out = run.orient_output(reference_celltype="Cell type X", reference_high=True)   # True: larger fractions toward 1
run.plot_spatial(iso=out, path="results/isodepth_map_oriented.png")
out.to_csv("results/isodepth_oriented.csv")
```

If needed, every value becomes 1 minus the value: the order of the spots is reversed, their distances are kept and the fit is unchanged. The cell type only chooses the direction; its fraction may still be one of the model's features.

**Cell-type-specific expression.** The plots can also show a gene's expression within each cell type. This needs per-gene, spot × cell-type estimates from your deconvolution (for example BayesPrism); fractions and total counts are not enough. See [`docs/REFERENCE.md`](docs/REFERENCE.md#figures).

## Interpreting the isodepth

- The isodepth is a rank over all spots of all units, not a distance in micrometres; 0 and 1 are the ends of the ranking, not identified anatomical boundaries.
- CoSpaceFold assumes that the units share one one-dimensional organization (such as crypt–villus or epidermis–dermis) reflected in spatially varying expression and composition.
  - The coordinate is a nonlinear function of position, so it can follow curved tissue.
  - Branching organization, or units that do not share the same organization, fall outside this assumption.
- The fractions are an input; CoSpaceFold does not deconvolve.

## Documentation

- [`tutorials/current/`](tutorials/current/README.md): a notebook that loads data, fits, plots and saves. Without data, it demonstrates the figures on a simulated axis and does not fit a model.
- [`tutorials/small_intestine/`](tutorials/small_intestine/README.md): CoSpaceFold auto on two Visium slides of mouse small intestine, with a saved fit and SpaceFold figures drawn on the new coordinate. Its data are a separate download from the GitHub release (386 MB unpacked); the notebook is also readable on GitHub with all results.
- [`docs/REFERENCE.md`](docs/REFERENCE.md): input formats, settings, outputs, figures and the computation step by step.
- [`examples/`](examples/README.md): command-line scripts for CoSpaceFold default and auto.
- [`benchmarks/`](benchmarks/README.md): the frozen predictions, references and stored statistics behind the reported benchmark numbers (29 MB), with a read-only summary command and an optional check that recomputes the statistics from the frozen predictions. Supporting inputs and per-gene results (1.2 GB) are a separate download. The benchmark numbers are reproduced from these frozen predictions, not by fitting again with this package version.

## License

No software license has been chosen for CoSpaceFold yet. The repository is public so that it can be read, installed and run for review; terms for reuse have not been decided. Third-party code and data keep their own licenses, listed below.

## Third-party code and data

- The rough-axis network is a copy of the network code of [GASTON](https://github.com/raphael-group/GASTON), distributed under the BSD 3-Clause License.
- The small-intestine tutorial uses data and plotting code from [SpaceFold](https://github.com/dpeerlab/SpaceFold); they are in the tutorial's data download, not in this repository. See [`tutorials/small_intestine/DATA_NOTICE.md`](tutorials/small_intestine/DATA_NOTICE.md).

Details and license texts: [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

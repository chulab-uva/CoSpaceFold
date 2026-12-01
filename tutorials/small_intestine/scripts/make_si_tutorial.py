"""Writes tutorial/CoSpaceFold_small_intestine_auto.ipynb from the cells below.
Usage: python make_si_tutorial.py <tutorials/small_intestine folder> [--outputs-from <executed notebook>]

Without --outputs-from, every code cell has empty outputs (execute the notebook afterwards, see RUN_ORDER.md). With --outputs-from, the outputs and execution
counts of an executed copy are kept for each code cell whose source is exactly unchanged; a code cell whose source changed is written empty and listed, so the
notebook must then be executed again before it is published. Markdown cells never carry outputs."""
import argparse, json, os, sys

def md(s): return dict(cell_type="markdown", metadata={}, source=s.strip("\n").splitlines(keepends=True))
def code(s): return dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s.strip("\n").splitlines(keepends=True))

cells = [
md(r"""
# CoSpaceFold auto on mouse small intestine

**CoSpaceFold** places the spots of several tissue units (separate pieces of tissue, possibly on several slides) on one shared one-dimensional coordinate, the *isodepth*. It needs, for every spot, the raw counts, the spot position, the tissue unit and cell-type fractions from a deconvolution. It returns, for every spot, a rank between 0 and 1 along that coordinate. No cell type has to be named for the fit.

This tutorial uses two Visium capture areas of mouse small intestine from the SpaceFold tutorial (Niec, Chu et al., *Cell Stem Cell* 2022). They hold 12 tissue units and 4,269 spots, with 26 cell types from the existing BayesPrism deconvolution. Nothing is deconvolved again. After the fit, the coordinate is used to draw cell-type distributions and cell-type-specific gene expression along the crypt–villus direction.

The package has two modes:

| mode | call | network size |
|---|---|---|
| CoSpaceFold default | `.fit(tune=False)` | fixed: encoder `[64, 64, 64]`, decoder `[20, 20]` |
| CoSpaceFold auto (this tutorial) | `.fit(tune=True)` | chosen by a staged five-fold cross-validation |

The first code cell has a switch:

- **`TRAIN = False` (default, a few minutes)** loads the finished auto fit included in `runs/si_auto`.
- **`TRAIN = True`** runs the same auto fit again with the same full settings, into `runs/si_auto_refit`. The included fit took 53 minutes on one NVIDIA GB10 GPU, 49 of them for the cross-validation (details in `results/RUN_SUMMARY.json`).

The data of this notebook (`inputs/`, `runs/`, `results/`, `source_data/`, `official_spacefold/`) are not stored in the git repository. Download them once with `python tutorials/small_intestine/scripts/fetch_data.py` from the top folder of the repository, as described in [`../README.md`](../README.md).

The included fit was made with the current package (0.2.3) and its default settings. It is a tutorial result, not the fit behind the project's reported benchmark numbers, which used an earlier procedure; those numbers are reproduced from frozen predictions in the repository's `benchmarks/` folder.

Calls written `cf.…`, and the methods of the objects they return (`run.…`, `out.…`), belong to the CoSpaceFold package and work on any dataset. `si_native` (SpaceFold's R figures) and `si_benchmark` (metrics against this dataset's zone reference) are tutorial helpers in `scripts/`, written for this dataset. Upper-case names such as `TASK` and `WORKDIR` are paths and switches set in the first code cell.

Arguments not written in a call keep their package defaults; the [API reference](API_REFERENCE.md) next to this notebook lists all arguments and defaults of the calls used here.
"""),
code(r"""
from pathlib import Path
import os, sys, json
import numpy as np
import pandas as pd
import cospacefold as cf

TASK = Path("..").resolve()                 # holds inputs/, runs/, results/, scripts/, source_data/ and official_spacefold/
TRAIN = False                               # False: load the included auto fit; True: fit CoSpaceFold auto again (full settings)
INPUTS = TASK / "inputs"                    # input files of this example
WORKDIR = TASK / "runs" / ("si_auto_refit" if TRAIN else "si_auto")   # work folder of the fit
OUT = TASK / "results" / "notebook" / WORKDIR.name                    # figures and tables of this notebook
OUT.mkdir(parents=True, exist_ok=True)

RSCRIPT = os.environ.get("COSPACEFOLD_RSCRIPT", "Rscript")    # R for the SpaceFold figures (section 5)
BP_FILE = TASK / "source_data" / "SI.sig.bp.rdata"            # BayesPrism output of the SpaceFold tutorial
SF_SOURCE = TASK / "official_spacefold"                        # SpaceFold's R plotting code (revision 47374ecc)
NATIVE = TASK / "results" / "spacefold_cartography" / WORKDIR.name
REFERENCE = INPUTS / "benchmark" / "reference.npz"             # zone reference of this dataset (section 8)

sys.path.insert(0, str(TASK / "scripts"))
import si_native, si_benchmark                                 # tutorial helpers, not part of cospacefold
print("cospacefold", cf.__version__)
"""),
md(r"""
## 1. Load the data

Each capture area has four input files:

| file | content | matched by |
|---|---|---|
| `C1_filtered_feature_bc_matrix.h5` | Space Ranger raw counts, spots × genes | spot barcode |
| `C1_tissue_positions.csv` | spot positions in full-resolution pixels; needs a header row (`barcode`, `pxl_col_in_fullres` = x, `pxl_row_in_fullres` = y) | spot barcode |
| `C1_theta.csv` | cell-type fractions, spots × 26 cell types, rows sum to about 1 (stored rounding) | index `C1\|barcode` (a bare barcode also works) |
| `C1_tissue_units.csv` | the tissue unit of each spot (`barcode`, `unit`) | spot barcode |

The tissue units are supplied by the user; they are not inferred. A spot missing from the unit file gets the label `unit`.
"""),
code(r"""
SLIDES = ["C1", "D1"]                       # capture areas of this example

pos = pd.read_csv(INPUTS / "C1_tissue_positions.csv")
theta_c1 = pd.read_csv(INPUTS / "C1_theta.csv", index_col=0, float_precision="round_trip")
units_c1 = pd.read_csv(INPUTS / "C1_tissue_units.csv")
print("positions", pos.shape); display(pos.head(3))
print("cell-type fractions", theta_c1.shape); display(theta_c1.iloc[:3, :4])
print("tissue units", units_c1.shape); display(units_c1.head(3))
"""),
md(r"""
`cf.load_slides` takes one dictionary per slide; each dictionary holds the arguments of `cf.load_visium`. It turns every barcode into `slide|barcode` (unique across slides) and keeps spots present in the counts, the positions and the fractions. It keeps only the genes shared by all slides. The result is a `cf.SpatialData` with these fields:

| field | content |
|---|---|
| `counts` | spots × genes, raw counts (float32) |
| `genes` | gene names |
| `xy` | spots × 2, pixel coordinates |
| `unit` | tissue unit of each spot |
| `slide` | slide of each spot |
| `barcode` | `slide\|barcode` |
| `theta` | DataFrame of cell-type fractions, indexed by barcode |
"""),
code(r"""
slides = [
    dict(
        counts=str(INPUTS / f"{s}_filtered_feature_bc_matrix.h5"),   # counts: .h5 or .h5ad, given as a str path
        positions=str(INPUTS / f"{s}_tissue_positions.csv"),          # positions CSV with a header row
        theta=pd.read_csv(INPUTS / f"{s}_theta.csv", index_col=0, float_precision="round_trip"),  # fractions: CSV path, DataFrame or BayesPrism .RData
        units=str(INPUTS / f"{s}_tissue_units.csv"),                  # barcode -> unit (CSV or dict)
        slide=s,                                                      # slide label; prefixes barcodes ("C1|...") and unit labels
    )
    for s in SLIDES
]
data = cf.load_slides(slides)
print(data)
"""),
md(r"""
The next cell is **specific to this tutorial**. It puts the spots in the fixed order of `inputs/cohort.csv`, the row order of the included fit, so that the saved result can be attached to the data. It then checks that the data equal those the included fit was trained on (`INPUT_LOCK.json`). With your own data, skip this step. The helper `si_inputs.load_si_data`, used by `scripts/train_si_auto.py`, does both steps in one call.
"""),
code(r"""
cohort = pd.read_csv(INPUTS / "cohort.csv")                        # barcode, raw_barcode, slide, unit, x, y in the saved row order
row = {b: i for i, b in enumerate(data.barcode)}
idx = np.array([row[b] for b in cohort["barcode"]])                # KeyError if a cohort spot is missing
assert len(idx) == data.n_spots
data = cf.SpatialData(counts=data.counts[idx], genes=data.genes, xy=data.xy[idx], unit=data.unit[idx],
                      slide=data.slide[idx], barcode=data.barcode[idx], theta=data.theta.iloc[idx])
assert list(data.unit) == list(cohort["unit"]) and np.array_equal(data.xy, cohort[["x", "y"]].to_numpy(float))
assert data.md5s() == json.loads((INPUTS / "INPUT_LOCK.json").read_text())["checks"]["loaded"]["md5s"]
print(data)
print(pd.Series(data.unit).value_counts().sort_index().to_string())
"""),
md(r"""
## 2. Fit CoSpaceFold auto, or load the included fit

What `fit` does with a `SpatialData`:

1. **Features.** A spatial gene test in each unit finds spatially variable genes. A PCA of the Pearson residuals of their union gives K gene PCs (K = number of cell types, 26 here). A separate PCA of the standardized fractions gives K cell-type PCs.
2. **Rough axes.** A small network per unit maps the unit's standardized spot coordinates to one rough axis. Its reconstruction targets are the first 5 gene PCs and the first 5 cell-type PCs. It is trained from 3 seeds, and the lowest final training loss wins.
3. **Feature selection.** Each of the 26 gene PCs and 26 cell-type fractions is kept when its mutual information with the rough axis exceeds that with the lateral direction, beyond a permutation null, in at least 11 of the 12 units, with a median advantage of at least 0.10. The included fit kept 15 gene PCs and 20 standardized fractions, 35 targets in all; this number comes from the data, not from a setting.
4. **Anchor.** An exact spectral alignment puts the units' rough axes on one scale; the result is the anchor. No marker gene and no cell type orients it.
5. **Final network.** An encoder maps spot position + unit to one depth value; a shared decoder maps that depth back to the 35 targets. Training runs from 30 seeds, each in two phases with one Adam optimizer:
   - **Warm-up (3,000 updates).** Each update fits the encoder's output to the standardized anchor and, at the same time, the decoder's output from that anchor to the targets.
   - **Joint training (6,000 updates).** Encoder and decoder together reconstruct the targets.

   The seed with the lowest training error is kept, and its depth is ranked over all spots: this is the isodepth.

**CoSpaceFold auto** (`tune=True`) first chooses the network size by five-fold cross-validation, with folds that split the spots within each unit. The search runs in stages over 20 candidate encoders and 15 decoders rather than the full grid, and every fold-and-seed fit is a complete warm-up and joint fit. The features, rough axes, feature selection and anchor are computed once on the whole cohort and stay fixed in every fold, so the search compares network structures given these inputs. Here 36 structures × 5 folds × 3 seeds were fitted, and the search chose encoder `[128, 64, 32]` and decoder `[10, 10]`. The stages and candidate lists are in the [API reference](API_REFERENCE.md).

The call below uses the package defaults for everything else, which is the full budget described above. A work folder belongs to one input and one set of settings; if either changes, use a new `workdir`.

With `TRAIN = False`, `cf.load_run` reads the included auto result instead. `runs/si_auto` holds the selected model and all selection scores but not every trained network, so it can be loaded but not resumed. `attach(data)` adds the data the profile plots need; the barcodes must be in the saved row order.
"""),
code(r"""
if TRAIN:
    run = cf.CoSpaceFold(
        data=data,                 # SpatialData from section 1
        workdir=str(WORKDIR),      # new folder for all fit records; rerunning the same call resumes from it
        device=None,               # None: CUDA GPU if PyTorch finds one, else CPU ("cuda" / "cpu" to force)
    ).fit(tune=True)               # True = CoSpaceFold auto (chooses the network size); False = CoSpaceFold default
else:
    run = cf.load_run(
        workdir=str(WORKDIR),      # work folder of a finished fit
        tuned=True,                # the auto result (tuned=False: the default result)
    ).attach(data)                 # same spots, same order as the saved result
"""),
code(r"""
s = run.summary()
print({k: s[k] for k in ["structure", "tuned", "selected_seed", "criterion", "n_seeds", "n_spots", "n_units", "n_features", "benchmark_grade"]})
diff = {k: (v, cf.S1_DEFAULTS[k]) for k, v in run.config.items() if v != cf.S1_DEFAULTS[k]}
print("stored settings that differ from cf.S1_DEFAULTS:", diff or "none")
"""),
md(r"""
Main attributes of the fitted (or loaded) `run`:

| attribute | content |
|---|---|
| `run.isodepth` | Series, barcode → rank in [0, 1] over all spots |
| `run.depth_raw` | Series, the network output of the selected seed |
| `run.depth_oriented` | Series, `depth_raw` after at most one whole-cohort sign flip toward the anchor |
| `run.anchor` | Series, the anchor as a rank coordinate in [0, 1] |
| `run.anchor_target` | Series, the standardized anchor `zt`: the actual warm-up target |
| `run.coords` | DataFrame: barcode, slide, unit, raw `x`/`y`, normalized `co_x`/`co_y` |
| `run.selected` | dict: the chosen seed, its training error and the selection rule |
| `run.seed_table` | DataFrame: training error of every final seed |
| `run.cv_table` | DataFrame: cross-validation score of every tested structure (auto only) |
| `run.config` | dict: the settings of the fit, execution settings excluded |
| `run.summary()` | dict: the main facts above |
"""),
code(r"""
print(run.isodepth.head(3))
print(run.seed_table[["seed", "criterion"]].sort_values("criterion").head(3).to_string(index=False))
if run.cv_table is not None:
    print(run.cv_table[["rank", "encoder", "decoder", "n_params", "cv_score"]].head(3).to_string(index=False))
"""),
md(r"""
## 3. Orient the coordinate

The direction of the fitted coordinate is a mathematical convention, not an anatomical one. `orient_output` sets it **after fitting**:

- It computes one Spearman correlation between the isodepth and a reference over all spots.
- If the sign disagrees with `reference_high`, it reverses the whole cohort (each value becomes 1 minus the value).
- A reversal keeps the distance between every two spots on the coordinate but reverses their order: it only decides which end is 0 and which is 1. The fit is not changed.

Here the reference is the top-zone enterocyte fraction, with high values toward 1, which points the coordinate toward the villus tip. It is used only to choose the direction; the fraction may still be one of the cell-type fractions the fit used as features. The values 0 and 1 are the ends of the ranking, not identified anatomical boundaries.

The result `out` is a detached `OrientedOutput`:

| member | content |
|---|---|
| `out.isodepth` | Series, the oriented rank in [0, 1] |
| `out.depth_oriented` | Series, `run.depth_oriented`, negated when the cohort is reversed (as for this fit) |
| `out.depth_raw` | Series, `run.depth_raw`, unchanged |
| `out.reference` | Series, the reference values used |
| `out.metadata` | dict: correlation before / after, flipped, undetermined |
| `out.to_frame()` | DataFrame of all of these columns |
"""),
code(r"""
out = run.orient_output(
    reference_celltype="top zone enterocyte",   # a column of data.theta (needs attached data); or reference=<barcode-indexed Series>
    reference_high=True,                        # required: larger top-zone enterocyte fractions toward 1
)
print(out)
axis = out.isodepth                             # the coordinate used in every figure below
AXIS_LABEL = "CoSpaceFold auto coordinate (0–1)"
"""),
md(r"""
## 4. The coordinate on the tissue

Each dot is a spot at its original position, coloured by its isodepth. There is one panel per capture area, with the same length scale and colour scale. This plot uses the saved coordinates, so it also works without attached data.
"""),
code(r"""
run.plot_spatial(
    iso=out,                       # the oriented coordinate (None would draw run.isodepth)
    axis_label=AXIS_LABEL,
    path=OUT / "si_axis_map.png",  # also save the figure (png / pdf / svg)
)
"""),
md(r"""
## 5. Cell-type distributions along the coordinate

**Fractions along the coordinate (CoSpaceFold plot).** Each panel shows one cell type's BayesPrism fraction against the isodepth, over all spots of all units.

- The line is a smoothed average of the spots near each position; the band is its standard error.
- The function ranks the axis it receives, which leaves this rank-valued isodepth unchanged.
"""),
code(r"""
fractions_png = cf.plotting.plot_celltype_fraction(
    data=data,
    iso=axis,
    tag="si",
    outdir=OUT,
    show=True,                   # also display the figure (otherwise only saved)
    ncol=3,                      # panels per row
    axis_label=AXIS_LABEL,
)                                # groups={name: [cell types]} would sum cell types into one panel
"""),
md(r"""
**SpaceFold figures on the new coordinate (tutorial helper).** `si_native.prepare_native_figures` draws the next figures with SpaceFold's own R plotting code (`scripts/spacefold_cartography_new_axis.R`), with SpaceFold's coordinate replaced by the oriented isodepth above; SpaceFold's own coordinate is not fitted. Figures already drawn for this run are reused only after a spot-by-spot check that they belong to this coordinate. Drawing new figures, as after a refit, needs R and the packages listed in step 3 of [`../README.md`](../README.md); the [API reference](API_REFERENCE.md) describes reuse and failure handling.
"""),
code(r"""
figures = si_native.prepare_native_figures(
    task=TASK,
    axis=axis,
    out_dir=NATIVE,
    rscript=RSCRIPT,
    bp_file=BP_FILE,             # BayesPrism object (only to draw new figures)
    sf_dir=SF_SOURCE,            # SpaceFold R code (only to draw new figures)
)
"""),
md(r"""
**Where each cell type is found (SpaceFold beeswarm).** Every spot of a cell type is placed at its isodepth.

- Top panel: only spots where both the cell type's fraction and its total estimated reads are above that cell type's 95th percentile.
- Bottom panel: all spots, shaded by the cell type's fraction.
"""),
code(r"""
si_native.show_figure(out_dir=figures, prefix="SI_new_axis_spacefold_beeswarm")   # prefix: figure name
"""),
md(r"""
## 6. Cell-type-specific gene expression along the coordinate

BayesPrism estimates, for every spot, how many reads of each gene come from each cell type. This tutorial uses these estimates directly. They cannot be recovered from the cell-type fractions and the total expression.

The figures follow the SpaceFold tutorial and are drawn with its plotting code on the new coordinate:

- **Spots used.** For each cell type, SpaceFold keeps only spots where the cell type is above background.
  - It fits a two-component mixture model to the cell type's fractions over the 4,269 spots, and another to its total estimated reads. Spots are assigned to the higher component with a posterior cutoff; the cutoff starts at 0.7 and is lowered in steps of 0.05 when no spot passes.
  - The final cutoff is the larger of the model's threshold and the tutorial's minimum (fraction 0.001; 20 estimated reads).
  - The cutoffs and the number of spots kept are in `background_cutoffs.csv` in the figure folder.
- **Raw or normalized.**
  - *Raw* is the estimated number of reads of the gene that come from that cell type at the spot.
  - *Normalized* divides it by that cell type's estimated reads at the spot, summed over all 3,908 genes of the BayesPrism object: the gene's share of the cell type's estimated transcripts there.
  - Neither is divided by a number of cells.
- **Two versions.**
  - *v1* bins the spots along the coordinate and fits a LOESS curve.
  - *v2* first applies SpaceFold's diffusion smoothing (`denoise.cartography`, recomputed on the new coordinate).
  - The grey histogram behind each curve counts the above-background spots of that cell type: a count of selected spots, not a cell density.
- **Enterocytes.** The bottom-, mid- and top-zone enterocytes are summed into one group, as in the SpaceFold tutorial.
- **One step left out.** The SpaceFold tutorial's last step keeps Paneth and Lgr5+ stem spots only below 0.5, and top-zone enterocyte spots only above 0.5. That would impose the expected positions, so it is not applied.

The notebook shows v2 for a few genes; each panel is titled with the gene and the cell type. All vignette genes, in both versions, are in the figure folder (`SI.*.v1.pdf`, `SI.*.v2.pdf`). The genes shown here are the first two of each enterocyte list, Lyve1 (a lymphatic marker) and Rspo3 (`NB.*.v2.pdf`).

**Top-zone enterocyte markers** (raw expression in enterocytes):
"""),
code(r"""
si_native.show_figure(out_dir=figures, prefix="NB.topzone.v2", ncol=2)   # ncol: pages per row
"""),
md(r"""
**Bottom-zone enterocyte markers** (raw expression in enterocytes):
"""),
code(r"""
si_native.show_figure(out_dir=figures, prefix="NB.bottomzone.v2", ncol=2)
"""),
md(r"""
**Lymphatic and blood-endothelial genes** (normalized expression in lymphatic and blood endothelial cells):
"""),
code(r"""
si_native.show_figure(out_dir=figures, prefix="NB.endothelium.v2", ncol=2)
"""),
md(r"""
**Lyz1, Lgr5 and Sox9** in Paneth, Lgr5+ stem, Lgr5+ progenitor, TA cells and enterocytes (normalized expression):
"""),
code(r"""
si_native.show_figure(out_dir=figures, prefix="SI.Lyz1_Lgr5_Sox9.v2", ncol=3)
"""),
md(r"""
In all these figures the x-axis label reads "CoSpaceFold auto coordinate". It is the only change made to the SpaceFold plotting code; the original and the relabelled source files are kept in `spacefold_source/` inside the figure folder.

**The same estimates with the CoSpaceFold plotting function.** `cf.plotting.CellTypeZ` reads the exported per-gene tables: one row per spot, one column per cell type, holding estimated reads (raw). `cf.plotting.plot_gene_celltype_stacked` shows which share of a gene's estimated expression comes from each cell type along the coordinate. It uses all spots, with no background selection, and CoSpaceFold's own smoothing, so it is a different summary from the SpaceFold figures above.

We use S100a6 to illustrate how several cell types’ estimated contributions to one gene’s expression, as split by BayesPrism, can change along the coordinate.
"""),
code(r"""
zsource = cf.plotting.CellTypeZ(
    z_dir=Path(figures) / "celltype_expression",   # folder with {GENE}_Z_raw_{tag}.csv, exported by the SpaceFold step
    tag="si",
)
z = zsource.get(gene="S100a6")               # DataFrame: barcode, one column per cell type, key
print(z.shape); display(z.iloc[:3, :5])

enterocytes = {"enterocytes": ["bottom zone enterocyte", "mid zone enterocyte", "top zone enterocyte"]}
stacked_png = cf.plotting.plot_gene_celltype_stacked(
    gene="S100a6",
    iso=axis,
    zsource=zsource,
    data=data,                   # used only when iso is an array rather than a barcode-indexed Series
    groups=enterocytes,          # summed into one band; other cell types stay separate
    tag="si",
    outdir=OUT,
    show=True,
    axis_label=AXIS_LABEL,
)                                # shares by default (normalize=True); normalize=False shows estimated reads
"""),
md(r"""
## 7. Save the coordinate

- `run.to_csv` writes the fitted coordinate of every spot and replaces an existing file.
- `out.to_csv` writes the oriented coordinate used above, plus a `.json` file recording how the direction was chosen. It refuses to replace files unless `overwrite=True`.
"""),
code(r"""
run.to_csv(path=OUT / "si_isodepth_default.csv")                       # barcode, slide, unit, x, y, isodepth, depth_oriented, depth_raw, anchor
out.to_csv(path=OUT / "si_isodepth_oriented.csv", overwrite=True)      # same columns as out.to_frame(), + .json
"""),
md(r"""
## 8. Benchmark metrics of this fit (tutorial helper)

`inputs/benchmark/reference.npz` is the project's frozen zone reference for these 4,269 spots. It holds a zone label 1–5 from the zone landmark genes of the SpaceFold paper (`zlab`) and a continuous zone (`zc`). It exists only for this dataset; with your own data there is no such reference.

`si_benchmark.evaluate` scores the oriented coordinate against it, as it is, with no flipping or re-ranking:

- **Spearman with `zc`**: over all spots, and the mean over the 12 units (each unit weighted equally).
- **AUROC for each pair of adjacent zones**: how often a spot of the higher zone lies further along the coordinate than a spot of the lower zone (0.5 = no separation), and the mean of the four.
- **Mean W1**: the Wasserstein-1 distance between two units' distributions along the coordinate, averaged over the 66 pairs of units. It uses no reference; lower values mean more similar distributions.

These are the metrics of this tutorial fit. They are not the small-intestine numbers reported for the benchmark, which come from an earlier procedure (see the introduction).
"""),
code(r"""
bench = si_benchmark.evaluate(frame=out.to_frame(), reference=REFERENCE)   # needs barcode, slide, unit, isodepth for exactly the 4,269 spots
print(si_benchmark.report(res=bench))
"""),
md(r"""
Each ROC curve below separates two neighbouring zones by the coordinate, with the higher-numbered zone as the positive class; its area is the AUROC printed above.
"""),
code(r"""
roc = si_benchmark.adjacent_roc(frame=out.to_frame(), reference=REFERENCE)
roc_fig = si_benchmark.plot_adjacent_roc(roc=roc, metrics=bench["metrics"], path_stem=OUT / "si_adjacent_zone_roc")   # also writes .png, .pdf, .csv
"""),
md(r"""
## Your own data (not run)

```python
data = cf.load_slides([
    dict(counts="A1_filtered_feature_bc_matrix.h5", positions="A1_tissue_positions.csv",
         theta="A1_fractions.csv", units="A1_units.csv", slide="A1"),
    # ... one dict per slide
])
run = cf.CoSpaceFold(data=data, workdir="runs/my_fit", device=None).fit(tune=False)   # CoSpaceFold default; tune=True for auto
out = run.orient_output(reference_celltype="<a cell type>", reference_high=True)      # optional
out.to_csv("my_isodepth.csv")
```

- Spot tables that are not Space Ranger output go through `cf.load_csv`.
- The spatial gene test is not a setting of `cf.CoSpaceFold`. To change it, compute the features with `cf.compute_features` first and pass them in place of `data`.
- Both routes are described in [API reference](API_REFERENCE.md). `si_native` and `si_benchmark` are written for this dataset and are not needed for your own data.

## Where everything comes from

| file | content |
|---|---|
| `inputs/INPUT_LOCK.json` | checksums of every source file and the checks made when the inputs were prepared |
| `results/RUN_SUMMARY.json` | settings, chosen network size, chosen seed, software versions and GPU of the included fit |
| `runs/si_auto/` | the selected model of the included fit and all selection scores; the other trained networks are not included, so this folder cannot be used to resume the training |
| `results/spacefold_cartography/<run>/RUN_LOG.json` | the SpaceFold step: object dimensions, spot matching, genes found, settings, seed, source checksums |
| `results/spacefold_cartography/<run>/AXIS_USED.csv` | the coordinate the SpaceFold figures were drawn on (checked against the notebook's coordinate) |
| `tutorial/API_REFERENCE.md` | every argument and default of the calls used in this notebook |
| `DATA_ASSET.json` | name, address and sha256 of the data download |
| `DATA_NOTICE.md` | sources, licenses and changes of the SpaceFold data and code in the download |
| `inputs/benchmark/` | the frozen zone reference used in section 8 and `REFERENCE_PROVENANCE.json` (its source and checksum) |
| `scripts/` | the scripts that prepared the inputs, fitted the model and drew the SpaceFold figures, and the tutorial helpers |

SpaceFold tutorial and plotting code used here: [dpeerlab/SpaceFold, revision 47374ecc](https://github.com/dpeerlab/SpaceFold/blob/47374ecc5b06a3f43e2aa025df1a75be7709b70d/vignettes.html).
"""),
]
ap = argparse.ArgumentParser(description="write the small-intestine tutorial notebook")
ap.add_argument("root", help="the tutorials/small_intestine folder"); ap.add_argument("--outputs-from", default=None, help="executed copy whose outputs are kept for unchanged code cells")
a = ap.parse_args()
nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"), language_info=dict(name="python")), cells=cells)
for k, c in enumerate(nb["cells"]): c["id"] = f"cell-{k:02d}"
if a.outputs_from:
    with open(a.outputs_from, encoding="utf-8") as f: old = [c for c in json.load(f)["cells"] if c["cell_type"] == "code"]
    new = [c for c in nb["cells"] if c["cell_type"] == "code"]; kept, emptied = 0, []
    for i, c in enumerate(new):
        if i < len(old) and "".join(old[i]["source"]) == "".join(c["source"]): c["outputs"] = old[i].get("outputs", []); c["execution_count"] = old[i].get("execution_count"); kept += 1
        else: emptied.append(c["id"])
    print(f"outputs kept for {kept} of {len(new)} code cells" + (f"; changed code cells written empty: {emptied} - execute the notebook again before publishing" if emptied else ""))
out = os.path.join(a.root, "tutorial", "CoSpaceFold_small_intestine_auto.ipynb"); os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "w", encoding="utf-8") as f: json.dump(nb, f, indent=1, ensure_ascii=False); f.write("\n")
print(out)

# Data notice: CoSpaceFold small-intestine tutorial data

This notice covers the data download of the CoSpaceFold small-intestine tutorial, `cospacefold-small-intestine-data-v0.2.3.tar.gz` (release `v0.2.3-review.1` of https://github.com/chulab-uva/CoSpaceFold). The download unpacks into `tutorials/small_intestine/` as `inputs/`, `runs/si_auto/`, `results/`, `source_data/` and `official_spacefold/`.

## 1. SpaceFold study data (CC BY 4.0)

The Visium data and the BayesPrism deconvolution output come from:

> Chu, Tinyi (2022). code from SpaceFold paper. figshare. Dataset. https://doi.org/10.6084/m9.figshare.19715029.v4

- Dataset page: https://figshare.com/articles/dataset/code_from_SpaceFold_paper/19715029
- License: Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/
- Upstream archives of that dataset version:

  | file | md5 |
  |---|---|
  | `SpaceRanger_outs.zip` (https://ndownloader.figshare.com/files/36113738) | `f2cf4409a01d3eed44bfe4411c53ae11` |
  | `BayesPrism_outs.zip` (https://ndownloader.figshare.com/files/36113753) | `d1a9d67f0c3e2d7f2d1a5f7de29e69fc` |
  | `features.tsv.gz` (https://ndownloader.figshare.com/files/36114461) | `6b93c50e4f7f2eeb86a273ccd6af49d3` |

**Unchanged copies.** `source_data/SI.sig.bp.rdata` (the BayesPrism output) and the two Space Ranger count files `inputs/C1_filtered_feature_bc_matrix.h5` and `inputs/D1_filtered_feature_bc_matrix.h5`.

**Changes made for the tutorial.** The other files in `inputs/` are derived from the dataset:

- The BayesPrism object holds 4,487 spots. The tutorial uses 4,269 of them in 12 tissue units, with 26 cell types; 218 spots are not used.
- Spot names: BayesPrism's `<barcode>_1` and `<barcode>_2` became `C1|<barcode>` and `D1|<barcode>` (`slide|barcode`).
- `C1_theta.csv`, `D1_theta.csv`: the BayesPrism cell-type fractions of the 4,269 spots, one CSV per slide.
- `C1_tissue_positions.csv`, `D1_tissue_positions.csv`: the Space Ranger spot positions with a header row added.
- `C1_tissue_units.csv`, `D1_tissue_units.csv`, `cohort.csv`: the spot list and a tissue-unit label for every spot, added by the CoSpaceFold project.
- `features.tsv`: gene IDs and symbols written from the two count files.
- `INPUT_LOCK.json` records the sha256 of every prepared input file.

## 2. SpaceFold plotting code (GPL-2 or GPL-3)

- Author: Tinyi Chu. Source: https://github.com/dpeerlab/SpaceFold, revision `47374ecc5b06a3f43e2aa025df1a75be7709b70d`.
- License: `GPL-2 | GPL-3`, as declared in SpaceFold's `DESCRIPTION`. The license texts are `official_spacefold/COPYING.GPL-2` and `official_spacefold/COPYING.GPL-3`.
- Files: `classes.R`, `denoise.R`, `generic.R`, `get.plot.data.R`, `plot.cartography.R`, `run.phate.functions.R`, `set.background.R`, `util.R`.
- The download holds three copies, each with `DESCRIPTION` and both GPL texts:
  - `official_spacefold/`: unmodified;
  - `results/spacefold_cartography/si_auto/spacefold_source/original/`: unmodified, as used for the saved figures;
  - `results/spacefold_cartography/si_auto/spacefold_source/label_adapted/`: modified copy. Only axis-label strings are changed: 7 in `plot.cartography.R` and 2 in `run.phate.functions.R`. No computation is changed. `RUN_LOG.json` in the same figure folder records the checksums of the original and adapted files.
- The script that runs this code, `scripts/spacefold_cartography_new_axis.R`, belongs to the CoSpaceFold repository; it is not part of SpaceFold.

## 3. Files produced by the CoSpaceFold project

`runs/si_auto/` (the selected model of the saved CoSpaceFold auto fit and its selection scores), the coordinate tables, `RUN_SUMMARY.json` and the figures in `results/`, and the zone reference `inputs/benchmark/` were made by the CoSpaceFold project from the data above. Only the selected model is included; it can be loaded and plotted, and a new fit uses a new work folder. No software license has been chosen for CoSpaceFold. When you reuse these files, credit the SpaceFold data as in section 1; the modified SpaceFold code stays under the terms of section 2.

Some metadata files (for example `RUN_SUMMARY.json` and the `INPUT_LOCK.json` source list) keep the paths of the machine on which they were made. These paths identify provenance. They are not download locations, and they are kept unchanged because the files are covered by recorded checksums.

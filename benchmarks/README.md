# CoSpaceFold benchmark data

This folder holds the frozen material behind the benchmark numbers reported for CoSpaceFold: the predicted coordinates of every compared method, the fixed references they are scored against, the stored statistics, and the tables that the manuscript figures plot. The benchmark compared CoSpaceFold default and auto with Vanilla GASTON, Multi-GASTON and SpaceFold on three cohorts:

| cohort | id | tissue units | spots | reference |
|---|---|---|---|---|
| telogen skin, slides A1 + B1 | `skin_A1B1_6unit` | 6 | 1,392 | signed distance to the KRT14 epidermal boundary (µm) and zone labels |
| anagen skin, slides C1 + D1 | `skin_C1D1` | 9 | 3,888 | same |
| mouse small intestine, slides C1 + D1 | `SI_C1D1` | 12 | 4,269 | crypt–villus zone labels 1–5 and a continuous zone from landmark genes |

**The numbers are reproduced from these frozen predictions, not by training again.** The CoSpaceFold predictions were made in October 2026, before version 0.2, with the procedure of CoSpaceFold 0.1.0, which oriented its alignment step by a reference cell type. The package in this repository (0.2.3) uses the exact spectral alignment instead, so a new fit with it is not expected to give the same numbers (see [`../docs/REFERENCE.md`](../docs/REFERENCE.md#versions-reproduction-and-migration)).

## Two parts: this folder and the full archive

| | this folder (in git) | full archive (GitHub release) |
|---|---|---|
| size | 29 MB | about 1.21 GB unpacked |
| `paper_core/` | complete: frozen axes of the selected models and of all candidate seeds, references, plot tables, stored results, the verification code | same |
| `cache/` | complete: 29 stored tables (CSV) and a read-only loader | same |
| `gene_selection_rotation/` | summary tables of the gene-selection rotation test | adds the 27 prepared unit inputs (counts, genes, coordinates) with `INPUT_MANIFEST.json` (the source hashes of the counts and coordinates), per-gene SPARK-X and custom-test tables at 0°, 15°, 30°, 37°, 45°, 60°, 75° and 90°, the HVG tables that were computed, gene lists and source code |
| `input_feature_sensitivity/` | summary tables of the six alternative-input fits | adds, for each of the six CoSpaceFold default fits with SPARK-X or GLM-PCA gene features, the axes of all 30 seeds, the selected index, the frozen inputs and anchors, evaluation outputs and the evaluator source |
| `historical_implementation/` | not included | the CoSpaceFold 0.1.0 source with its third-party notices, the original benchmark training, selection and evaluation source, the SpaceFold wrapper source, prepared training inputs and the locked references |

The archive is `cospacefold-paper-benchmarks-20261201.tar.gz`, attached to the release `v0.2.3-review.1` (no account needed). It unpacks into one folder, `CoSpaceFold_paper_benchmarks/`, with the layout above. Its sha256 is in [`BENCHMARK_ASSET.json`](BENCHMARK_ASSET.json).

```
curl -LO https://github.com/chulab-uva/CoSpaceFold/releases/download/v0.2.3-review.1/cospacefold-paper-benchmarks-20261201.tar.gz
shasum -a 256 cospacefold-paper-benchmarks-20261201.tar.gz      # Linux: sha256sum; compare with BENCHMARK_ASSET.json
tar -xzf cospacefold-paper-benchmarks-20261201.tar.gz            # creates CoSpaceFold_paper_benchmarks/
```

## Commands

Run them from this folder (`benchmarks/`), or from `CoSpaceFold_paper_benchmarks/` after unpacking the archive. Neither needs the `cospacefold` package.

**1. Read the stored statistics (read-only; needs pandas).** Nothing is computed; every number comes from a stored table:

```
PYTHONPATH=cache python -c "from benchmark_store import BenchmarkStore; print(BenchmarkStore().current_summary(methods='main8'))"
```

This prints 40 rows: the eight compared methods scored against each primary reference, which is two references per skin cohort (KRT14 distance and marker zones) and one for the small intestine. `BenchmarkStore` also offers `list_tables()`, `describe(name)`, `plot_points(kind)`, `spot_values(dataset)` and `references(dataset)` (see the docstring of `cache/benchmark_store.py`). The stored tables use the legacy method identifiers (`S1` = CoSpaceFold default, `S1_tuned` = CoSpaceFold auto, …); [`paper_core/docs/METHOD_NAMING_MAP.md`](paper_core/docs/METHOD_NAMING_MAP.md) maps them to the published names.

**2. Optional: verify the plotted statistics from the frozen predictions.**

```
cd paper_core
python -m pip install -r requirements.txt
python code/recompute_benchmarks.py --verify
```

This recomputes adjacent-zone AUROC, pooled Spearman correlation and the W1 distance between units from the frozen axes and the frozen references, and compares them with the stored plot tables (tolerance 1e-9). Nothing is trained, selected or re-oriented. It takes seconds and overwrites `provenance/VERIFY_REPORT.json`; the shipped report (2026-10-11) records 4,169 comparisons, all passed, largest difference 2.2e-16. The check needs only numpy, pandas and scipy; the other packages in `requirements.txt` belong to figure scripts that are not included. Without `--verify` the script does nothing.

**Scale of SpaceFold.** In `cache/`, the primary scale of SpaceFold is its oriented default output without ranking (`default_oriented_no_rank`); all other methods use the rank over all spots. The manuscript's Pareto and W1 figures (Figure 1C, Table S4) instead put every method, SpaceFold included, on the rank over all spots: column `w1_mean_allrank` of `paper_core/data/plot_tables/fig01_pareto_points.csv`. Do not substitute the cache's primary-scale W1 of SpaceFold for these values.

## Where each manuscript figure and table comes from

The verification code and the file names use the internal figure numbers 1–10 of the original benchmark report (`figNN_…`). They differ from the manuscript numbering:

| manuscript | files | internal number |
|---|---|---|
| Figure 1C | `paper_core/data/plot_tables/fig01_pareto_points.csv` | 1 |
| Figure S2A–B | `fig07_feature_ablation_seeds.csv`, `fig07_feature_ablation_selected.csv` | 7 |
| Figure S2C | `gene_selection_rotation/results/rotation_metrics.csv`: rows of the seven rotations 15°, 30°, 37°, 45°, 60°, 75° and 90° only (not `trans`, `rot37_trans`), columns `*_native` (each method's own gene-calling rule) | – |
| Figure S2D–K | `fig06_warmup_paired_default.csv`, `fig06_paired_counts.csv` | 6 |
| Figure S3 | `fig08_krt14_spots.csv`, `fig08_unit_coverage.csv`, the reference CSVs and `paper_core/data/benchmark_inputs/krt14_reference/boundary_used_polylines.json`; panels I–J use the marker-module scores in the reference columns of `cache/`. Microscopy crops and schematic drawings are not included | 8, 9 |
| Figure S4A–B | `fig02_spots__skin_A1B1_6unit.csv.gz`, `fig02_spots__skin_C1D1.csv.gz`, `fig02_metrics.csv` (the figure shows four representative methods) | 2, 3 |
| Figure S4C–G | `fig04_si_auroc_values.csv`, `fig04_si_spatial_spots.csv.gz` (the figure shows selected spatial maps) | 4 |
| Figure S5A–H | `fig05_warmup_all_candidates.csv`; its no-warm-up rows are shown in Figure S2, not here | 5 |
| Figure S5I–K | `fig10_vanilla_width_scan_points.csv`, `fig10_vanilla_width_scan_methods.csv` | 10 |
| Table S2 | cohort and reference metadata in `paper_core/code/plotting/common.py`, the reference CSVs, `fig08_unit_coverage.csv` | – |
| Table S3 | `cache/tables/methods.csv.gz`, `training_criteria.csv.gz`, `cv_scores_all_stages.csv.gz` | – |
| Table S4 | `fig01_pareto_points.csv`, `fig01_w1_scales.csv` | 1 |
| Table S5 | `fig04_si_auroc_values.csv`, `paper_core/data/results/correlation_summary__used.csv` | 4 |
| Table S6 | `input_feature_sensitivity/results/staged/default_only_selected.csv` (full precision in `results/cache/`) | – |

Files named `figNN_…` are in `paper_core/data/plot_tables/`. Column meanings: [`paper_core/docs/DATA_DICTIONARY.md`](paper_core/docs/DATA_DICTIONARY.md) and `cache/DATA_DICTIONARY.json`.

## Limits

- **No end-to-end retraining.** Fresh training of the benchmark models has not been verified. The scripts in `historical_implementation/` implement the 0.1.0 procedure, use fixed paths of the machine they ran on, and depend on external sources (GASTON, Multi-GASTON, the project's earlier `skindepth` code) and protocol lock files that are not included. They are a record of what was run, not a tested pipeline. The same holds for the source in `gene_selection_rotation/` and `input_feature_sensitivity/`.
- **What `--verify` does not cover.** The Vanilla GASTON widths 96, 128, 192, 256 and 384 of Figure S5I–K, the rotation test of Figure S2C and the alternative-input fits of Table S6 are stored results; their values are not recomputed.
- **Rotation test.** The per-gene tables in the archive cover the eight angles listed above. HVG selection reads no coordinates, so it was run only on the original and on one rotated-and-translated input; the other rotations reuse the original output.
- **Not included:** the SQLite copy of the cache (`load_table(..., backend="sqlite")` raises), the cache build script and the figure-drawing scripts mentioned in some messages and in `requirements.txt`, the final figure files and the microscopy images.
- **Records.** `QA.json` and `CODEX_*_QA.json` are dated records of the independent checks made when the tables were built. Where they say that per-gene data stayed on the original machine, that is superseded: the per-gene data are in the full archive. Some provenance fields keep paths of the original machine; they identify sources and are not needed to run anything.
- **Data sources.** The small-intestine counts, coordinates and BayesPrism output come from the SpaceFold study's figshare dataset (Chu, Tinyi (2022). code from SpaceFold paper. figshare. https://doi.org/10.6084/m9.figshare.19715029.v4), licensed CC BY 4.0. The skin counts and coordinates are this study's own Visium data; this README does not cite a public accession for them, and the CC BY terms of the small-intestine data do not apply to them.
- **Third-party software.** SPARK-X (R package SPARK, commit a8b4bf27b804604dfda53da42992f100b8e4e727) was called but is not included. See [`../THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).

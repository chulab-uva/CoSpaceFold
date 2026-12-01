# CoSpaceFold tutorial

`CoSpaceFold_current_tutorial.ipynb` walks through one analysis:

1. describe the input files and load them;
2. check the tissue units;
3. fit CoSpaceFold;
4. optionally, orient the coordinate by a cell type;
5. show the coordinate on the tissue;
6. plot cell-type fractions and gene expression along the coordinate;
7. optionally, plot cell-type-specific expression;
8. save the results and reload them.

The notebook is stored without results. They appear when you run it.

## Open the notebook

Install CoSpaceFold and Jupyter first, as described in the main [README](../../README.md#installation). Then, in a terminal in the top folder of the cloned repository (the folder that contains `pyproject.toml`), run:

```
jupyter notebook tutorials/current/CoSpaceFold_current_tutorial.ipynb
```

The notebook opens in your web browser. Run the cells from top to bottom (menu **Run → Run All Cells**, or Shift+Enter cell by cell).

## Two ways to run it

**Simulated example (no data needed).** If there is no folder called `data` next to the notebook, the notebook uses a small simulated dataset that comes with CoSpaceFold: two slides, three tissue pieces, four simulated cell types. Its true depth is known, so the notebook plots that known depth directly and does not fit a model. This takes a few seconds and shows what each figure looks like and how to read it. The figures are not biological results.

**Your own data.** Create a folder called `data` next to the notebook (that is, `tutorials/current/data`) and put your files in it, named like this for each slide (here slide `A1`):

```
data/A1_filtered_feature_bc_matrix.h5
data/A1_tissue_positions.csv
data/A1_theta.csv
data/A1_tissue_units.csv
```

Then set the slide names and the other settings in the first code cell and run the notebook. The notebook now fits CoSpaceFold, which can take a long time: for one measured example (4,269 spots, 12 units), CoSpaceFold auto took 53 minutes on one NVIDIA GB10 GPU, most of it the cross-validation that CoSpaceFold default skips (see [Training time](../../docs/REFERENCE.md#fitting)).

The notebook only checks whether the `data` folder exists. An empty `data` folder therefore makes it look for your files, and it stops with an error if they are missing.

## Settings in the first code cell

| setting | what to put there |
|---|---|
| `DATA_DIR` | the folder with your files (default: `data`) |
| `SLIDES` | your slide names, as used in the file names, e.g. `["A1", "B1"]` |
| `GENES` | genes to plot, written exactly as in your count data |
| `WORKDIR` | the folder where the fitted model is saved |
| `TUNE` | `False` for CoSpaceFold default; `True` for CoSpaceFold auto, which also chooses the network size and takes longer |
| `REFERENCE_CELLTYPE` | leave `None`, or give a cell-type name to orient the coordinate (optional; not needed for fitting) |
| `REFERENCE_HIGH` | used only with `REFERENCE_CELLTYPE`: `False` turns the coordinate so that this cell type tends to be higher toward isodepth 0, `True` toward 1 |

## Files the notebook writes

All in a folder `results` next to the notebook (`tutorials/current/results`):

- `axis_map.png`: the coordinate on the tissue;
- `cohort_celltype_fraction.png` and `cohort_gene_expression.png`: profiles along the coordinate;
- with your own data: `isodepth_default.csv` (the fitted coordinate of every spot) and, if you set `REFERENCE_CELLTYPE`, `isodepth_oriented.csv` with a description file `isodepth_oriented.csv.json`.

The fitted model is saved in `WORKDIR` (default `runs/my_tissue`).

# How the tutorial data were produced (archival)

This records the order in which the files of the tutorial data download were made. **You do not need to run any of it**: the download already holds the inputs, the saved fit and the SpaceFold figures, and the notebook only loads them. Step 1 reads source files of the project's research tree that are not distributed. Step 2 writes into `runs/si_auto` and `results/`, which the download already fills; to fit again, use the notebook with `TRAIN = True`. Steps 4–6 can be re-run on the downloaded data into new output folders.

Below, `<task>` is the `tutorials/small_intestine` folder, and all commands use the cospacefold 0.2.3 installed from this repository (with `[io]`). The scripts stop unless `cospacefold.__version__ == "0.2.3"`.

1. **Prepare the inputs.** This only reads the sources and writes the new folder `<task>/inputs`:

   ```
   python <task>/scripts/prepare_si_inputs.py --task <task> --cohort <cohort.csv> --theta-npz <SI_C1D1_theta.npz> --visium-dir <visium_dat>
   ```

   It checks the cohort hash and the fractions against the cohort. It checks the positions against the cohort coordinates: x must equal `pxl_col_in_fullres` and y must equal `pxl_row_in_fullres`. It checks that every cohort spot is in the counts. Finally it loads the data with `cf.load_slides` and confirms the spots come back in cohort order. Any mismatch stops the script. The theta file must hold the keys `theta`, `celltypes`, `barcode`, `unit`, `slide` and `xy`; otherwise the script stops with an assertion naming the keys it found.

2. **Train CoSpaceFold auto** with the full defaults (GPU). Running the same command again resumes from the saved fits:

   ```
   python <task>/scripts/train_si_auto.py --task <task> [--n-gpu-workers N]
   ```

   The training records go to `<task>/runs/si_auto`; the results go to `<task>/results`: the default and oriented coordinate tables and `RUN_SUMMARY.json`. Only the selected model and the selection scores of `runs/si_auto` are in the download.

3. **Write the gene table** (Ensembl ID and symbol, read from the two count files):

   ```
   python <task>/scripts/export_gene_table.py --task <task>
   ```

4. **Draw the SpaceFold figures** on the oriented coordinate of the saved fit. This needs R with mixtools, mclust, expm, beeswarm, RColorBrewer, msir and jsonlite, and Python with PyMuPDF (`fitz`); the SpaceFold and BayesPrism R packages are not needed:

   ```
   python <task>/scripts/si_native.py --task <task> --axis-csv <task>/results/si_auto_isodepth_oriented.csv --out <task>/results/spacefold_cartography/si_auto --rscript <Rscript>
   ```

   - `--bp` defaults to `<task>/source_data/SI.sig.bp.rdata`; `--sf-dir` defaults to `<task>/official_spacefold`, the SpaceFold R files.
   - It writes the coordinate to `si_auto.axis.csv`, runs `spacefold_cartography_new_axis.R` into the new folder `si_auto`, renders every PDF page to `si_auto/png/` with PyMuPDF, writes `RENDER_LOG.json`, and checks that `AXIS_USED.csv` equals the coordinate, spot by spot.
   - The R step writes the beeswarm and cartography PDFs, the plotted data (`.rds`), `AXIS_USED.csv`, the background cutoffs and which spots are above background, `gene_check.csv`, the per-gene BayesPrism cell-type expression tables (`celltype_expression/`), the original and the label-adapted SpaceFold source files with their checksums, and `RUN_LOG.json`.
   - The R step stops on unexpected BayesPrism spot IDs, on a gene symbol that maps to several IDs, on BayesPrism fractions that differ from the CoSpaceFold input by 1e-5 or more, and on a number of axis-label replacements other than the expected count.
   - `apply_beeswarm_label.py` is an optional script, run separately after this step; `si_native.py` does not call it. It copies a two-page beeswarm PDF into a new folder and adds the axis label "CoSpaceFold auto coordinate" on top of it as a vector overlay, changing no data or curves, and records `LABEL_FIX.json`. It was applied to the beeswarm figure of the saved fit: the shipped `SI_new_axis_spacefold_beeswarm.pdf` matches the `corrected_sha256` recorded in `results/spacefold_cartography/si_auto/render_history/beeswarm_label/LABEL_FIX.json`. A beeswarm figure drawn for a refit does not get this overlay unless the script is run on it.

5. **Build the notebook and execute it** in `<task>/tutorial` with `TRAIN = False`:

   ```
   python <task>/scripts/make_si_tutorial.py <task>
   ```

   - This writes the notebook with empty outputs; execute it afterwards (for example `jupyter nbconvert --to notebook --execute --inplace`). After changes to markdown only, `--outputs-from <executed copy>` keeps the outputs of every code cell whose source is unchanged and lists any changed code cell, which then needs a new execution.
   - A read-only HTML copy is rendered from the stored outputs, without executing anything: `jupyter nbconvert --to html <task>/tutorial/CoSpaceFold_small_intestine_auto.ipynb`.
   - `COSPACEFOLD_RSCRIPT` sets the R used by the notebook.
   - The notebook reuses `results/spacefold_cartography/si_auto` only after checking its axis and its rendered pages. With `TRAIN = True` it draws new figures into `results/spacefold_cartography/si_auto_refit`.
   - Its own figures and tables go to `results/notebook/<run>/`.

6. **Benchmark metrics of a fit** (CPU, seconds; numpy, scipy, pandas). `inputs/benchmark/reference.npz` is the frozen zone reference (see `REFERENCE_PROVENANCE.json` next to it):

   ```
   python <task>/scripts/si_benchmark.py <task>/results/si_auto_isodepth_oriented.csv [--json <new file>]
   ```

   Section 8 of the notebook computes the same metrics from the live oriented coordinate (also for a refit with `TRAIN = True`).

Things that were checked before step 2: `INPUT_LOCK.json` shows 4,269 spots, 12 units and 26 cell types, and the loaded genes (32,285, of which 40 duplicated symbols per slide, made unique by the loader).

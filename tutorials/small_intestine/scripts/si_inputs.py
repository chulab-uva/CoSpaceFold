"""Small-intestine tutorial inputs (cospacefold 0.2.3): the fixed cohort and one loading function shared by the preparation script, the training script and the notebook.

The cohort is the project's small-intestine dataset SI_C1D1: two Visium slides (C1, D1), 12 tissue units (C1_1..C1_6, D1_1..D1_6), 4,269 spots, 26 cell types from the
existing BayesPrism deconvolution. prepare_si_inputs.py writes the standard input files into <task>/inputs; load_si_data() reads them with the public loader cf.load_slides
and puts the spots in the cohort's order."""
import os
import numpy as np, pandas as pd

SLIDES = ["C1", "D1"]
UNITS = [f"C1_{i}" for i in range(1, 7)] + [f"D1_{i}" for i in range(1, 7)]
N_SPOTS = 4269
N_CELLTYPES = 26
REFERENCE_CELLTYPE = "top zone enterocyte"      # used only to orient the finished coordinate (villus tip toward 1); never used for fitting
POSITION_COLUMNS = ["barcode", "in_tissue", "array_row", "array_col", "pxl_row_in_fullres", "pxl_col_in_fullres"]   # Space Ranger tissue_positions_list.csv (no header row)


def input_files(input_dir):
    """The standard per-slide input files written by prepare_si_inputs.py."""
    return [dict(counts=os.path.join(input_dir, f"{s}_filtered_feature_bc_matrix.h5"), positions=os.path.join(input_dir, f"{s}_tissue_positions.csv"),
                 theta=os.path.join(input_dir, f"{s}_theta.csv"), units=os.path.join(input_dir, f"{s}_tissue_units.csv"), slide=s) for s in SLIDES]


def load_si_data(input_dir):
    """Load both slides with cf.load_slides and return a SpatialData in the order of <input_dir>/cohort.csv (same spots, same order as the training run)."""
    import cospacefold as cf
    slides = input_files(input_dir)
    for d in slides:                                   # read the fractions exactly (round_trip parsing) and pass the DataFrame to the loader
        d["theta"] = pd.read_csv(d["theta"], index_col=0, float_precision="round_trip")
    data = cf.load_slides(slides)
    cohort = pd.read_csv(os.path.join(input_dir, "cohort.csv"))
    order = cohort["barcode"].astype(str).to_numpy()
    pos = {b: i for i, b in enumerate(data.barcode)}
    missing = [b for b in order if b not in pos]
    if missing or len(order) != data.n_spots:
        raise ValueError(f"loaded spots differ from the cohort: {data.n_spots} loaded, {len(order)} in the cohort, {len(missing)} cohort spots missing (e.g. {missing[:3]})")
    idx = np.array([pos[b] for b in order])
    data = cf.SpatialData(data.counts[idx], data.genes, data.xy[idx], data.unit[idx], data.slide[idx], data.barcode[idx], data.theta.iloc[idx])
    if list(data.unit) != list(cohort["unit"].astype(str)): raise ValueError("unit labels differ from the cohort")
    if not np.array_equal(data.xy, cohort[["x", "y"]].to_numpy(float)): raise ValueError("coordinates differ from the cohort")
    return data

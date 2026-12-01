"""ARCHIVAL: how inputs/ of the tutorial data download was prepared (read-only on every source; writes only into <task>/inputs). Users do not need to run it:
the prepared inputs are in the download, and the sources below are files of the project's research tree, not distributed here.

    python scripts/prepare_si_inputs.py --task <task> --cohort <cohort.csv> --theta-npz <SI_C1D1_theta.npz> --visium-dir <visium_dat>

Sources (as used for the download; the file names are those of the project's research tree):
  cohort    benchmark_10000_exclude_b134_20261005/inputs/SI_C1D1/cohort.csv   barcode (C1|AAAC..-1), raw_barcode, slide, unit, x, y; 4,269 rows (sha256 36c20d62...)
  theta     spacefold_si_zone_marker_20261007/inputs/SI_C1D1_theta.npz        theta (4269 x 26), celltypes, barcode, unit, slide, xy (written by that task's prepare_inputs.py
            from the benchmark's features_main.npz ctfrac, i.e. the existing BayesPrism fractions)
  counts    SI_LI/visium_dat/<outs>/filtered_feature_bc_matrix.h5             C1 = WTSI1_C1_outs, D1 = WTSI2_all_reads_D1_outs
  positions SI_LI/visium_dat/<outs>/spatial/tissue_positions_list.csv         Space Ranger 1.x format, no header row

Writes <task>/inputs: cohort.csv (byte copy), per slide <S>_filtered_feature_bc_matrix.h5 (byte copy), <S>_tissue_positions.csv (the same rows with the Space Ranger header),
<S>_theta.csv (canonical 'slide|barcode' index, the 26 fractions, %.17g), <S>_tissue_units.csv (barcode, unit), and INPUT_LOCK.json (source and output sha256, checks,
the loaded SpatialData fingerprint). Every check below must pass; nothing is guessed, filtered or reordered silently."""
import os, sys, json, shutil, hashlib, argparse, datetime
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import si_inputs as S

OUTS = {"C1": "WTSI1_C1_outs", "D1": "WTSI2_all_reads_D1_outs"}
COHORT_SHA256 = "36c20d62fc8d3c47016ea0891be517d05cbed19a2445d0fc02e200e340984214"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--cohort", required=True, help="the locked cohort.csv (sha256 checked)")
    ap.add_argument("--theta-npz", required=True, help="SI_C1D1_theta.npz with the BayesPrism fractions of the cohort")
    ap.add_argument("--visium-dir", required=True, help="folder holding the Space Ranger outputs WTSI1_C1_outs and WTSI2_all_reads_D1_outs")
    a = ap.parse_args()
    out = os.path.join(a.task, "inputs"); os.makedirs(out, exist_ok=False)          # a fresh folder: never overwrite earlier inputs
    lock = dict(written_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), sources={}, outputs={}, checks={})
    def src(p):
        if not os.path.isfile(p): raise FileNotFoundError(p)
        lock["sources"][p] = sha(p); return p

    # cohort
    coh = pd.read_csv(src(a.cohort))
    assert lock["sources"][a.cohort] == COHORT_SHA256, "cohort.csv is not the locked benchmark cohort"
    assert list(coh.columns) == ["barcode", "raw_barcode", "slide", "unit", "x", "y"], f"unexpected cohort columns {list(coh.columns)}"
    assert len(coh) == S.N_SPOTS and coh.barcode.is_unique and sorted(coh.unit.unique()) == sorted(S.UNITS) and sorted(coh.slide.unique()) == S.SLIDES
    assert (coh.barcode == coh.slide + "|" + coh.raw_barcode).all(), "barcode is not slide|raw_barcode"
    assert all(u.startswith(s + "_") for u, s in zip(coh.unit, coh.slide)), "a unit label does not start with its slide"
    lock["checks"]["cohort"] = dict(n_spots=len(coh), units={u: int((coh.unit == u).sum()) for u in S.UNITS}, slides={s: int((coh.slide == s).sum()) for s in S.SLIDES})

    # fractions (existing BayesPrism deconvolution)
    z = np.load(src(a.theta_npz), allow_pickle=True)
    need = {"theta", "celltypes", "barcode", "unit", "slide", "xy"}; assert need <= set(z.files), f"theta npz keys {z.files}"
    th = np.asarray(z["theta"], float); names = [str(c) for c in z["celltypes"]]
    assert th.shape == (S.N_SPOTS, S.N_CELLTYPES) and len(set(names)) == S.N_CELLTYPES and S.REFERENCE_CELLTYPE in names
    assert np.array_equal(z["barcode"].astype(str), coh.barcode.astype(str).values) and np.array_equal(z["unit"].astype(str), coh.unit.astype(str).values)
    assert np.array_equal(z["slide"].astype(str), coh.slide.astype(str).values) and np.array_equal(np.asarray(z["xy"], float), coh[["x", "y"]].values.astype(float))
    assert np.isfinite(th).all() and (th >= 0).all() and (th.sum(1) > 0).all()
    lock["checks"]["theta"] = dict(shape=list(th.shape), celltypes=names, row_sum_min=float(th.sum(1).min()), row_sum_max=float(th.sum(1).max()), note="kept exactly as saved; not renormalised")

    import scanpy as sc
    for s in S.SLIDES:
        c = coh[coh.slide == s]; d = os.path.join(a.visium_dir, OUTS[s])
        h5 = src(os.path.join(d, "filtered_feature_bc_matrix.h5")); pl = src(os.path.join(d, "spatial", "tissue_positions_list.csv"))
        # positions: the old Space Ranger file has no header row -> assign the documented column names, then check them against the cohort coordinates
        p = pd.read_csv(pl, header=None)
        assert p.shape[1] == 6 and not str(p.iloc[0, 0]).lower().startswith("barcode"), f"{pl}: expected 6 columns and no header row"
        p.columns = S.POSITION_COLUMNS; p = p.set_index("barcode", drop=False)
        assert p.index.is_unique and set(c.raw_barcode) <= set(p.index), f"{pl}: cohort barcodes missing"
        q = p.loc[c.raw_barcode]
        same = np.array_equal(q.pxl_col_in_fullres.to_numpy(float), c.x.to_numpy(float)) and np.array_equal(q.pxl_row_in_fullres.to_numpy(float), c.y.to_numpy(float))
        assert same, f"{s}: cohort x / y are not (pxl_col_in_fullres, pxl_row_in_fullres) - stop and check the coordinate convention"
        assert (q.in_tissue == 1).all(), f"{s}: a cohort spot is outside the tissue mask"
        # counts
        ad = sc.read_10x_h5(h5); assert set(c.raw_barcode) <= set(ad.obs_names), f"{h5}: cohort barcodes missing from the counts"
        lock["checks"][f"{s}_counts"] = dict(n_spots_in_file=int(ad.n_obs), n_genes=int(ad.n_vars), n_duplicate_symbols=int(ad.var_names.duplicated().sum()))
        # outputs
        o_h5 = os.path.join(out, f"{s}_filtered_feature_bc_matrix.h5"); shutil.copyfile(h5, o_h5)
        o_pos = os.path.join(out, f"{s}_tissue_positions.csv"); p.to_csv(o_pos, index=False)
        o_th = os.path.join(out, f"{s}_theta.csv"); m = (coh.slide == s).values
        pd.DataFrame(th[m], index=pd.Index(coh.barcode[m].values, name="barcode"), columns=names).to_csv(o_th, float_format="%.17g")
        o_u = os.path.join(out, f"{s}_tissue_units.csv"); pd.DataFrame(dict(barcode=c.raw_barcode.values, unit=c.unit.values)).to_csv(o_u, index=False)
        lock["checks"][f"{s}_positions"] = dict(x="pxl_col_in_fullres", y="pxl_row_in_fullres", all_cohort_spots_in_tissue=True)
    shutil.copyfile(a.cohort, os.path.join(out, "cohort.csv"))

    # load exactly as the training run and the notebook do, and compare with the sources
    data = S.load_si_data(out)
    assert data.n_spots == S.N_SPOTS and list(data.barcode) == list(coh.barcode) and data.celltypes == names
    assert np.array_equal(data.theta.to_numpy(float), th), "fractions changed in the CSV round trip"
    lock["checks"]["loaded"] = dict(repr=repr(data), n_genes=int(len(data.genes)), md5s=data.md5s(), cospacefold=__import__("cospacefold").__version__)
    lock["outputs"] = {f: sha(os.path.join(out, f)) for f in sorted(os.listdir(out))}
    with open(os.path.join(out, "INPUT_LOCK.json"), "w") as f: json.dump(lock, f, indent=1)
    print(repr(data)); print("INPUT_LOCK.json written:", os.path.join(out, "INPUT_LOCK.json"))


if __name__ == "__main__": main()

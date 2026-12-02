"""Example of orienting a fitted coordinate after the fit with run.orient_output.   python tests/manual/orient_output_synthetic.py [--workdir DIR]

The data are synthetic (2 tissue units x 40 spots, 4 target features and a made-up cell-type fraction 'typeA'), and training uses a reduced CPU budget
(3 seeds x (20 + 20) updates, allow_reduced_budget=True), so the run takes seconds. It writes only into --workdir (default: a new temporary directory).
On a real run: run = cf.CoSpaceFold(data, workdir).fit(); output = run.orient_output(reference_celltype="Suprabasal", reference_high=False) when the run holds the
cell-type fractions (SpatialData / PreparedFeatures), or reference=<pandas Series indexed by barcode> after cf.load_run(workdir)."""
import argparse, os, json, tempfile
import numpy as np, pandas as pd
import cospacefold as cf
from cospacefold.align import unit_coords

ap = argparse.ArgumentParser(); ap.add_argument("--workdir", default=None); a = ap.parse_args()
wd = a.workdir or tempfile.mkdtemp(prefix="cospacefold_orient_example_"); os.makedirs(wd, exist_ok=True)
rs = np.random.RandomState(0); N, P = 80, 4; units = ["U0", "U1"]; unit = np.repeat(units, N // 2); xy = rs.uniform(0, 100, (N, 2)); depth = xy[:, 1] / 100     # synthetic depth along y
co, Bm, _, _ = unit_coords(xy, unit, units); zt = ((depth - depth.mean()) / depth.std()).astype(np.float32)                                                 # synthetic anchor (warm-up target)
A = (np.outer(zt, rs.uniform(-1, 1, P)) + 0.1 * rs.normal(size=(N, P))).astype(np.float32)
fi = cf.FinalInput(A=A, zt=zt, co=co, Bm=Bm, bc=[f"S|b{i}" for i in range(N)], unit=unit, unit_order=units, xy=xy)
run = cf.CoSpaceFold(fi, workdir=os.path.join(wd, "run"), device="cpu", allow_reduced_budget=True, verbose=False, seeds=[0, 1, 2], warmup_updates=20, joint_updates=20, encoder=[8, 8], decoder=[4]).fit()

typeA = pd.Series(np.clip(0.8 - 0.6 * depth + 0.05 * rs.normal(size=N), 0, 1), index=run.barcodes, name="typeA")       # a made-up fraction: high where y is small
for high in (False, True):                                                                                               # typeA at the low end, then at the high end of the output axis
    out = run.orient_output(reference=typeA, reference_high=high)
    print(out); print(json.dumps({k: out.metadata[k] for k in ("reference_high", "rho_before", "rho_after", "flipped", "undetermined", "transform")}, indent=1))
    out.to_csv(os.path.join(wd, f"oriented_axis_typeA_{'high' if high else 'low'}.csv"))                              # + .json provenance sidecar; never overwrites unless overwrite=True
again = cf.load_run(os.path.join(wd, "run"), verbose=False)
print("default output unchanged after orient_output:", bool(np.array_equal(again.isodepth.values, run.isodepth.values)))
print("files written to", wd)

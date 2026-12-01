"""Small intestine with CoSpaceFold 0.2 - default or auto.  python examples/run_small_intestine.py --mode features|final --input <npz> --workdir runs/SI [--tune]
Exactly the same call as for skin: 0.2 has no tissue-specific orientation rule (0.1 needed ref_celltype='top zone enterocyte', ref_high=True).
The direction of the exported axis is a convention, not a crypt / villus assignment: to set it, use run.orient_output(...) after the fit.
Units are ordered by the natural order of their labels (e.g. C1_1..C1_6, D1_1..D1_6) unless --unit-order is given.
For the complete analysis from raw Visium data, see tutorials/small_intestine/."""
import argparse, json
import cospacefold as cf
ap = argparse.ArgumentParser(); ap.add_argument("--mode", choices=["features", "final"], required=True); ap.add_argument("--input", required=True); ap.add_argument("--workdir", required=True); ap.add_argument("--unit-order", nargs="*", default=None)
ap.add_argument("--tune", action="store_true", help="CoSpaceFold auto (staged structure scan)"); ap.add_argument("--device", default=None); a = ap.parse_args()
data = cf.PreparedFeatures.from_npz(a.input, note="stage-1 features computed elsewhere") if a.mode == "features" else cf.FinalInput.from_npz(a.input, note="final input computed elsewhere")
run = cf.CoSpaceFold(data, workdir=a.workdir, unit_order=a.unit_order, device=a.device).fit(tune=a.tune)
print(json.dumps(run.summary(), indent=1, default=str)); run.to_csv(f"{a.workdir}/isodepth_{'auto' if a.tune else 'default'}.csv")

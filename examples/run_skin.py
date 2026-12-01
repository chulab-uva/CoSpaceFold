"""Skin with CoSpaceFold 0.2 - default or auto, no reference cell type.  python examples/run_skin.py --mode raw|features|final --workdir runs/skin [--input <npz>] [--slides <json>] [--tune]

  --mode raw       loads raw Visium slides (needs scanpy): --slides is a JSON list of load_visium keyword dicts (counts, positions, theta, units, slide, keep_units)
  --mode features  imports a stage-1 feature file (the cospacefold.PreparedFeatures.to_npz layout; e.g. a benchmark inputs/<dataset>/features_main.npz)
  --mode final     imports a final-input file (the cospacefold.FinalInput.to_npz layout); the orientation keys of a 0.1 file are kept as provenance only

CoSpaceFold default = fit(); CoSpaceFold auto = fit(tune=True) (staged structure scan, then the same 30 seeds). The budgets are the package defaults (cf.S1_DEFAULTS).
The global direction of the exported axis is a convention (the anchor's loading sign; see docs/REFERENCE.md "Which end of the coordinate is 0"), not an anatomical
orientation: to set a direction, use run.orient_output(...) after the fit (this changes nothing in the fit). Cell-type fractions are features of the model, never an orientation rule."""
import argparse, json
import cospacefold as cf
ap = argparse.ArgumentParser(); ap.add_argument("--mode", choices=["raw", "features", "final"], required=True); ap.add_argument("--workdir", required=True); ap.add_argument("--input", help="features .npz or final-input .npz")
ap.add_argument("--slides", help="JSON list of load_visium kwargs dicts (raw mode)"); ap.add_argument("--unit-order", nargs="*", default=None); ap.add_argument("--tune", action="store_true", help="CoSpaceFold auto (staged structure scan)"); ap.add_argument("--device", default=None)
a = ap.parse_args()
if a.mode == "raw": data = cf.load_slides(json.loads(a.slides))
elif a.mode == "features": data = cf.PreparedFeatures.from_npz(a.input, note="stage-1 features computed elsewhere")
else: data = cf.FinalInput.from_npz(a.input, note="final input computed elsewhere")
run = cf.CoSpaceFold(data, workdir=a.workdir, unit_order=a.unit_order, device=a.device).fit(tune=a.tune)
print(json.dumps(run.summary(), indent=1, default=str)); run.to_csv(f"{a.workdir}/isodepth_{'auto' if a.tune else 'default'}.csv")

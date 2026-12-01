"""ARCHIVAL: the script that made the saved fit of the tutorial data download (CoSpaceFold auto, GPU), oriented the finished coordinate and exported it.
To fit again, use the notebook with TRAIN = True, which writes to runs/si_auto_refit; this script writes to runs/si_auto and results/, which the download already fills.

    python scripts/train_si_auto.py --task <task>

Full default settings (no reduced budget): per-unit rough axes, feature selection, direct spectral alignment, the staged five-fold structure search and 30 final seeds.
The work folder <task>/runs/si_auto is new; CoSpaceFold refuses to reuse anything that does not match these inputs and this package version. Re-running the same command
resumes from the saved fits. Orientation by 'top zone enterocyte' (high end) is applied to the finished output only.
Writes <task>/results/: si_auto_isodepth_default.csv, si_auto_isodepth_oriented.csv (+ .json), RUN_SUMMARY.json. Existing result files are never overwritten."""
import os, sys, json, argparse, datetime, platform
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import si_inputs as S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--n-gpu-workers", type=int, default=None, help="execution only (default: the package default)")
    a = ap.parse_args()
    import torch, cospacefold as cf
    assert cf.__version__ == "0.2.3" and cf.ALGORITHM_VERSION == "cospacefold-S1-reference-free-2026-10-17", (cf.__version__, cf.ALGORITHM_VERSION)
    inp = os.path.join(a.task, "inputs"); res = os.path.join(a.task, "results"); wd = os.path.join(a.task, "runs", "si_auto")
    lock = json.load(open(os.path.join(inp, "INPUT_LOCK.json")))
    data = S.load_si_data(inp)
    assert data.md5s() == lock["checks"]["loaded"]["md5s"], "inputs changed since prepare_si_inputs.py"
    out_files = [os.path.join(res, f) for f in ("si_auto_isodepth_default.csv", "si_auto_isodepth_oriented.csv", "si_auto_isodepth_oriented.csv.json", "RUN_SUMMARY.json")]
    if any(os.path.exists(f) for f in out_files): raise FileExistsError(f"results already exist in {res}; move them aside first")
    os.makedirs(res, exist_ok=True)
    opts = {} if a.n_gpu_workers is None else dict(n_gpu_workers=a.n_gpu_workers)
    t0 = datetime.datetime.now(datetime.timezone.utc)
    run = cf.CoSpaceFold(data, workdir=wd, **opts).fit(tune=True)                      # CoSpaceFold auto, full defaults
    assert run.info["benchmark_grade"] and run.tuned, "not a full-default auto run"
    out = run.orient_output(reference_celltype=S.REFERENCE_CELLTYPE, reference_high=True)
    run.to_csv(out_files[0]); out.to_csv(out_files[1])
    summ = dict(written_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), started_utc=t0.isoformat(timespec="seconds"),
                cospacefold=cf.__version__, cospacefold_file=cf.__file__, algorithm=cf.ALGORITHM_VERSION, python=platform.python_version(), torch=torch.__version__,
                cuda=torch.version.cuda, gpu=(torch.cuda.get_device_name(0) if torch.cuda.is_available() else None), workdir=wd, input_lock_sha256=__import__("hashlib").sha256(open(os.path.join(inp, "INPUT_LOCK.json"), "rb").read()).hexdigest(),
                summary=run.summary(), structure=dict(encoder=run.structure[0], decoder=run.structure[1]), selected_seed=run.selected["seed"],
                orientation=dict(reference_celltype=S.REFERENCE_CELLTYPE, reference_high=True, flipped=out.flipped, undetermined=out.undetermined,
                                 rho_before=out.metadata["rho_before"], rho_after=out.metadata["rho_after"], note="applied to the finished output only; not used for fitting"))
    with open(out_files[3], "w") as f: json.dump(summ, f, indent=1, default=str)
    print(json.dumps(summ["summary"], indent=1, default=str)); print("results in", res)


if __name__ == "__main__": main()

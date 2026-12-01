"""Fit worker:  python -m cospacefold._worker <spec.json>
Sets the thread / CUDA environment BEFORE torch is imported (rough: 1 thread, CUDA hidden; final network: `threads` BLAS threads and CUBLAS_WORKSPACE_CONFIG=:4096:8 for deterministic
cuBLAS), runs exactly one fit and exits with the real status: 0 usable record, 2 trained but not usable (e.g. diverged), 1 error, 6 refused (foreign / unverified record or a held lock)."""
import os, sys, json


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1: print("usage: python -m cospacefold._worker <spec.json>", file=sys.stderr); return 64
    with open(argv[0], encoding="utf-8") as f: spec = json.load(f)
    cfg = spec["config"]; os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    if spec["kind"] == "rough":
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[k] = "1"
        os.environ["CUDA_VISIBLE_DEVICES"] = ""; os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
    else:
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[k] = str(int(cfg.get("threads", 2)))
        if cfg["device"] == "cuda": os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"          # the caller's CUDA_VISIBLE_DEVICES is respected (never removed)
        else: os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from . import training
    return training.run_rough_fit(spec) if spec["kind"] == "rough" else training.run_sd_fit(spec)


if __name__ == "__main__": sys.exit(main())

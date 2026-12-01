"""Native SpaceFold figures for the small-intestine tutorial, drawn on the coordinate of the active CoSpaceFold run.

    figures = prepare_native_figures(task, axis, out_dir, rscript=..., bp_file=..., sf_dir=...)   # run (or reuse) the R step, render PNGs, check the axis
    show_figure(figures, "NB.topzone.v2", ncol=2)                                                 # display one figure; stops if it is missing

prepare_native_figures:
  - out_dir is finished (it has RENDER_LOG.json): reuses it, but only after the checks below pass;
  - otherwise it draws the figures: checks that Rscript exists (before writing anything), writes <out_dir>.axis.csv (barcode, isodepth; %.17g) or reuses that file
    if it holds exactly the same coordinate, runs scripts/spacefold_cartography_new_axis.R into out_dir, renders every PDF page to out_dir/png/<name>-<page>.png
    with PyMuPDF (fitz), and writes out_dir/RENDER_LOG.json (sha256 of each PDF and its pages);
  - failed or unfinished attempts are kept, never deleted: an out_dir without RENDER_LOG.json, or a failed R / rendering step, is moved to
    <out_dir>.failed_<UTC time> (with FAILED_ATTEMPT.json and the R output), so the same call can simply be run again after fixing the problem
    (e.g. installing missing R packages);
  - <out_dir>.axis.csv holding another coordinate raises: use a new output folder;
  - always: out_dir/AXIS_USED.csv (written by the R step) must hold exactly the same barcodes and the same isodepth values as `axis`, and every PDF must still have the
    sha256 recorded when its PNGs were made. Any mismatch raises - figures of another coordinate are never shown.
Command line (after train_si_auto.py):  python scripts/si_native.py --task <task> --axis-csv <task>/results/si_auto_isodepth_oriented.csv --out <task>/results/spacefold_cartography/si_auto --rscript <Rscript>"""
import os, sys, json, hashlib, subprocess, shutil, tempfile, datetime, warnings
import numpy as np, pandas as pd

R_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "spacefold_cartography_new_axis.R")


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def _axis_series(axis):
    if not isinstance(axis, pd.Series): raise TypeError("axis must be a pandas Series indexed by barcode (e.g. out.isodepth)")
    if axis.index.has_duplicates: raise ValueError("axis has duplicate barcodes")
    v = axis.to_numpy(dtype=float)
    if not np.isfinite(v).all(): raise ValueError("axis has non-finite values")
    return pd.Series(v, index=axis.index.astype(str), name="isodepth")


def write_axis(axis, path):
    """barcode,isodepth with 17 significant digits (exact round trip)."""
    s = _axis_series(axis); pd.DataFrame(dict(barcode=s.index, isodepth=s.values)).to_csv(path, index=False, float_format="%.17g"); return _sha(path)


def check_axis(out_dir, axis):
    """AXIS_USED.csv of out_dir must equal `axis` exactly, barcode by barcode."""
    s = _axis_series(axis); p = os.path.join(out_dir, "AXIS_USED.csv")
    if not os.path.exists(p): raise FileNotFoundError(f"{p} is missing: these figures cannot be matched to a coordinate")
    used = pd.read_csv(p, float_precision="round_trip", dtype={"barcode": str}).set_index("barcode")["isodepth"]
    if used.index.has_duplicates or set(used.index) != set(s.index): raise ValueError(f"{out_dir}: the figures were drawn for other spots than the current coordinate")
    d = np.abs(used.reindex(s.index).to_numpy(float) - s.to_numpy())
    if not (d == 0).all(): raise ValueError(f"{out_dir}: the figures were drawn on another coordinate (largest difference {d.max():.3g}); use a new output folder")
    return True


def render_pngs(out_dir, dpi=110):
    """Every PDF in out_dir -> out_dir/png/<name>-<page>.png (PyMuPDF), and RENDER_LOG.json."""
    import fitz
    png = os.path.join(out_dir, "png"); os.makedirs(png, exist_ok=False); log = {}
    for f in sorted(x for x in os.listdir(out_dir) if x.endswith(".pdf")):
        doc = fitz.open(os.path.join(out_dir, f)); stem = f[:-4]; pages = []
        for i, page in enumerate(doc, start=1):
            name = f"{stem}-{i:02d}.png"; page.get_pixmap(dpi=dpi).save(os.path.join(png, name)); pages.append(dict(png=name, sha256=_sha(os.path.join(png, name))))
        log[f] = dict(sha256=_sha(os.path.join(out_dir, f)), pages=pages)
    with open(os.path.join(out_dir, "RENDER_LOG.json"), "w") as fh: json.dump(dict(renderer=f"PyMuPDF {fitz.VersionBind}", dpi=dpi, files=log), fh, indent=1)
    return log


def check_render(out_dir):
    p = os.path.join(out_dir, "RENDER_LOG.json")
    if not os.path.exists(p): raise FileNotFoundError(f"{p} is missing: the PNG pages were not made by render_pngs")
    log = json.load(open(p))["files"]
    for f, r in log.items():
        if _sha(os.path.join(out_dir, f)) != r["sha256"]: raise ValueError(f"{f} changed after its PNG pages were made")
        for pg in r["pages"]:
            if _sha(os.path.join(out_dir, "png", pg["png"])) != pg["sha256"]: raise ValueError(f"{pg['png']} does not match its PDF")
    return True


def same_axis_file(path, axis):
    """True if the coordinate file at `path` (written by write_axis) holds exactly the barcodes and values of `axis`."""
    s = _axis_series(axis); f = pd.read_csv(path, float_precision="round_trip", dtype={"barcode": str})
    if list(f.columns) != ["barcode", "isodepth"] or f.barcode.duplicated().any() or set(f.barcode) != set(s.index): return False
    return bool((f.set_index("barcode")["isodepth"].reindex(s.index).to_numpy(float) == s.to_numpy()).all())


def _keep_failed(out_dir, reason, stdout="", stderr=""):
    """Move a failed or unfinished attempt to <out_dir>.failed_<UTC time>[_k] (never deleted) and record why; returns the new folder."""
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ"); dst = f"{out_dir}.failed_{ts}"; k = 1
    while os.path.exists(dst): k += 1; dst = f"{out_dir}.failed_{ts}_{k}"
    if os.path.exists(out_dir): os.rename(out_dir, dst)
    else: os.makedirs(dst)
    for name, text in (("R_stdout.txt", stdout), ("R_stderr.txt", stderr)):
        if text: open(os.path.join(dst, name), "w").write(text)
    with open(os.path.join(dst, "FAILED_ATTEMPT.json"), "w") as fh: json.dump(dict(reason=reason, moved_utc=ts, original_folder=out_dir), fh, indent=1)
    return dst


def prepare_native_figures(task, axis, out_dir, rscript="Rscript", bp_file=None, sf_dir=None):
    """Run or reuse the native SpaceFold step for `axis` (see the module docstring). Returns out_dir."""
    out_dir = os.path.abspath(os.fspath(out_dir)).rstrip(os.sep)
    if os.path.isfile(os.path.join(out_dir, "RENDER_LOG.json")):              # a finished attempt: reuse only after the checks
        check_axis(out_dir, axis); check_render(out_dir); return out_dir
    if bp_file is None or sf_dir is None: raise ValueError("bp_file and sf_dir are needed to draw new figures")
    rs = os.fspath(rscript)
    if shutil.which(rs) is None and not os.path.isfile(rs): raise FileNotFoundError(f"Rscript not found: {rs!r}; install R or set COSPACEFOLD_RSCRIPT (nothing was written)")
    axis_csv = out_dir + ".axis.csv"
    if os.path.exists(axis_csv):
        if not same_axis_file(axis_csv, axis): raise FileExistsError(f"{axis_csv} holds another coordinate; use a new output folder")
    else:
        os.makedirs(os.path.dirname(out_dir), exist_ok=True); fd, tmp = tempfile.mkstemp(dir=os.path.dirname(out_dir), suffix=".axis.tmp"); os.close(fd)
        write_axis(axis, tmp); os.replace(tmp, axis_csv)
    if os.path.exists(out_dir):                                               # unfinished earlier attempt (no RENDER_LOG.json): keep it aside
        dst = _keep_failed(out_dir, "unfinished earlier attempt (no RENDER_LOG.json) found before a new attempt"); warnings.warn(f"an unfinished earlier attempt was moved to {dst}")
    r = subprocess.run([rs, R_SCRIPT, os.fspath(task), os.fspath(bp_file), os.fspath(sf_dir), axis_csv, out_dir], capture_output=True, text=True)
    if r.returncode != 0:
        dst = _keep_failed(out_dir, f"the R step exited with code {r.returncode}", r.stdout, r.stderr)
        raise RuntimeError(f"the SpaceFold R step failed; the attempt and its output were moved to {dst}. Fix the problem and run the same call again.\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    try:
        check_axis(out_dir, axis); render_pngs(out_dir)
    except Exception as e:
        dst = _keep_failed(out_dir, f"after the R step: {e!r}", r.stdout, r.stderr)
        raise RuntimeError(f"checking or rendering the SpaceFold figures failed ({e}); the attempt was moved to {dst}. Fix the problem and run the same call again.") from e
    check_axis(out_dir, axis); check_render(out_dir)
    return out_dir


def show_figure(out_dir, prefix, ncol=1, width=900):
    """Display the PNG pages of one native figure; several pages are arranged in a grid with ncol columns. Raises if the figure is missing."""
    pages = sorted(f for f in os.listdir(os.path.join(out_dir, "png")) if f.startswith(prefix + "-") and f.endswith(".png"))
    if not pages: raise FileNotFoundError(f"no PNG pages for {prefix!r} in {os.path.join(out_dir, 'png')}")
    from IPython.display import Image, display
    paths = [os.path.join(out_dir, "png", f) for f in pages]
    if len(paths) == 1 or ncol == 1:
        for p in paths: display(Image(filename=p, width=width))
        return
    import matplotlib.pyplot as plt, matplotlib.image as mpimg
    nrow = -(-len(paths) // ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 3.4 * nrow), squeeze=False)
    for a in axs.flat: a.axis("off")
    for a, p in zip(axs.flat, paths): a.imshow(mpimg.imread(p))
    plt.tight_layout(); plt.show()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True); ap.add_argument("--axis-csv", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--rscript", default=os.environ.get("COSPACEFOLD_RSCRIPT", "Rscript"))
    ap.add_argument("--bp", default=None); ap.add_argument("--sf-dir", default=None)
    a = ap.parse_args()
    ax = pd.read_csv(a.axis_csv, float_precision="round_trip", dtype={"barcode": str}).set_index("barcode")["isodepth"]
    bp = a.bp or os.path.join(a.task, "source_data", "SI.sig.bp.rdata"); sf = a.sf_dir or os.path.join(a.task, "official_spacefold")
    print(prepare_native_figures(a.task, ax, a.out, rscript=a.rscript, bp_file=bp, sf_dir=sf))

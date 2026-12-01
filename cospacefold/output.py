"""Optional post-fit orientation of the FINAL OUTPUT by a reference (cospacefold 0.2.1). Output only: the alignment, the warm-up anchor, the training, the seed selection,
the saved fits, the stored results and every fingerprint are never changed; the returned view is a detached copy.

    output = run.orient_output(reference_celltype="Suprabasal", reference_high=False)   # fractions of the attached SpatialData (theta) / PreparedFeatures (ctfrac)
    output = run.orient_output(reference=fractions, reference_high=True)                # any barcode-indexed pandas Series (e.g. after load_run without data)
    output.isodepth, output.depth_oriented, output.depth_raw, output.reference, output.metadata
    output.to_csv("oriented_axis.csv")                                                  # + "oriented_axis.csv.json" (provenance sidecar, strict JSON); never overwrites unless overwrite=True

Rule: ONE pooled Spearman correlation rho between the run's default isodepth (all spots of all units together) and the reference values. Desired sign: +1 when
reference_high=True (larger reference value at the larger coordinate), -1 when False (at the smaller coordinate). rho * desired < 0 -> the whole cohort is reversed:
isodepth_out = 1 - isodepth_default, depth_oriented_out = -depth_oriented_default; rho * desired > 0 -> unchanged. A constant reference, a constant axis, an undefined rho or
|rho| <= RHO_ZERO_TOL (zero up to floating-point noise) -> direction undetermined: OrientationWarning, nothing is reversed and no sign is invented. depth_raw is always the
network output of the selected seed. No per-unit transformation, no re-ranking, no benchmark outcome is used. An undefined rho (constant reference or constant axis) is NaN in
output.metadata and null in the JSON sidecar, which is strict JSON (no NaN / Infinity tokens); undetermined_reason says why.

What a common reversal of every spot changes: the fit itself, pairwise distances |x_i - x_j| and the W1 distance between the axis distributions of two units do NOT change;
signed correlations with any fixed variable change sign, and an AUROC computed for a fixed direction becomes 1 - AUROC. Not every reported statistic is therefore unchanged.
The warm-up anchor is a training target: it is not part of the view and is never presented as re-oriented or retrained."""
import os, copy, json, hashlib, warnings, datetime
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from ._util import PACKAGE_VERSION, CoSpaceFoldError, OrientationWarning, sha256_file, _jd

RHO_ZERO_TOL = 1e-12
RULE = ("one pooled Spearman correlation of the run's default isodepth with the reference over all spots; reversed as a whole (isodepth -> 1 - isodepth, depth_oriented -> "
        "-depth_oriented) when its sign disagrees with the requested one; constant reference / constant axis / undefined or |rho| <= 1e-12: undetermined, not reversed")
INVARIANCE_NOTE = ("a common reversal of all spots leaves the fit, pairwise distances and the W1 distance between units unchanged; signed correlations with a fixed variable change "
                   "sign and a fixed-direction AUROC becomes 1 - AUROC")
ANCHOR_NOTE = ("the warm-up anchor (run.anchor / run.anchor_target) is a training target; it is not part of this view and was neither re-oriented nor retrained")
COLUMNS = dict(barcode="spot barcode (the run's result rows)", slide="slide label", unit="tissue unit label", x="raw x coordinate as stored in the run result (NaN if the run had none)",
               y="raw y coordinate as stored in the run result (NaN if the run had none)", isodepth="OUTPUT axis of this view: the run's default isodepth, reversed (1 - isodepth) when orientation.flipped",
               depth_oriented="OUTPUT depth of this view: the run's depth_oriented, negated when orientation.flipped", depth_raw="network output of the selected seed (never changed)",
               reference_value="the reference values used for the orientation, aligned by barcode (name and source in orientation.reference)")
NULL_NOTE = ("strict JSON (no NaN / Infinity tokens): orientation.rho_before and orientation.rho_after are null when the Spearman correlation is undefined (constant reference or "
             "constant axis; the reason is orientation.undetermined_reason); OrientedOutput.metadata holds NaN for them in memory")


def _sha_bytes(b): return hashlib.sha256(b).hexdigest()


def _for_json(meta):
    """The sidecar copy of the metadata: an undefined (non-finite) rho_before / rho_after becomes None (JSON null); everything else unchanged."""
    m = copy.deepcopy(meta)
    for k in ("rho_before", "rho_after"):
        if m.get(k) is not None and not np.isfinite(m[k]): m[k] = None
    return m


def _strict_default(o):
    """json default for the sidecar: _util._jd, except that a numpy float stays a float, so a non-finite one reaches json's allow_nan=False check and raises (not written as null)."""
    return float(o) if isinstance(o, np.floating) else _jd(o)


def _spearman(x, y):
    """(rho, reason): reason names a constant input (rho then NaN)."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    if x.max() == x.min(): return float("nan"), "the axis is constant"
    if y.max() == y.min(): return float("nan"), "the reference is constant"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); r = float(spearmanr(x, y)[0])
    return r, None


def orientation_decision(isodepth, reference_values, reference_high):
    """The rule as a pure function. Returns dict(rho_before, desired_sign, flipped, undetermined, undetermined_reason)."""
    if not isinstance(reference_high, (bool, np.bool_)): raise TypeError(f"reference_high must be True or False (bool); got {reference_high!r} ({type(reference_high).__name__})")
    rho, why = _spearman(isodepth, reference_values); desired = 1 if bool(reference_high) else -1
    if why is not None: und, reason = True, why
    elif not np.isfinite(rho): und, reason = True, "the Spearman correlation is undefined"
    elif abs(rho) <= RHO_ZERO_TOL: und, reason = True, f"the Spearman correlation is zero (|rho| <= {RHO_ZERO_TOL:g})"
    else: und, reason = False, None
    return dict(rho_before=rho, desired_sign=desired, flipped=bool((not und) and rho * desired < 0), undetermined=bool(und), undetermined_reason=reason)


def apply_orientation(isodepth, depth_oriented, flipped):
    """The whole-cohort reversal (or the identity), on copies: isodepth -> 1 - isodepth, depth_oriented -> -depth_oriented."""
    iso = np.array(isodepth, dtype=np.float64, copy=True); dor = np.array(depth_oriented, dtype=np.float64, copy=True)
    return (1.0 - iso, -dor) if flipped else (iso, dor)


def align_reference(reference, barcodes):
    """A barcode-indexed pandas Series -> float64 values in the order of `barcodes`. Permutations are allowed; missing, extra or duplicate barcodes, non-string labels, non-numeric
    values and non-finite values raise (nothing is masked, filled or dropped)."""
    if not isinstance(reference, pd.Series): raise TypeError(f"reference must be a pandas Series indexed by the run's barcodes; got {type(reference).__name__}")
    if not (pd.api.types.is_numeric_dtype(reference.dtype) or pd.api.types.is_bool_dtype(reference.dtype)): raise TypeError(f"reference values must be numeric; got dtype {reference.dtype}")
    labels = list(reference.index); bc = [str(b) for b in barcodes]
    bad = [x for x in labels if not isinstance(x, str)]
    if bad: raise ValueError(f"the reference index must hold the run's barcode strings (e.g. {bc[0]!r}); found non-string labels such as {bad[:3]!r}")
    if reference.index.has_duplicates: raise ValueError(f"duplicate barcodes in the reference index: {list(reference.index[reference.index.duplicated()].unique()[:5])}")
    have = set(labels); want = set(bc); missing = [b for b in bc if b not in have]; extra = [b for b in labels if b not in want]
    if missing or extra: raise ValueError(f"the reference must cover exactly the run's {len(bc)} barcodes: {len(missing)} missing (e.g. {missing[:3]}), {len(extra)} not in the run (e.g. {extra[:3]}); "
                                          "subset or reindex it explicitly - nothing is masked or filled")
    vals = reference.reindex(pd.Index(bc)).to_numpy(dtype=np.float64)
    nonfin = ~np.isfinite(vals)
    if nonfin.any(): raise ValueError(f"the reference has {int(nonfin.sum())} non-finite value(s) (NaN / inf) at barcodes {[bc[i] for i in np.where(nonfin)[0][:3]]}; they are rejected, not masked")
    return vals


def named_reference(data, name):
    """(Series indexed by barcode, source description) of one cell type from a run's data container; actionable error when the run holds no cell-type fractions."""
    from .data import SpatialData
    from .inputs import PreparedFeatures
    if not isinstance(name, str): raise TypeError(f"reference_celltype must be a cell-type name (str); got {type(name).__name__}")
    if isinstance(data, SpatialData):
        if name not in data.celltypes: raise ValueError(f"cell type {name!r} is not a column of the attached SpatialData.theta; available: {data.celltypes}")
        return pd.Series(data.theta[name].to_numpy(dtype=np.float64), index=pd.Index(data.barcode), name=name), "SpatialData.theta (the cell-type fractions attached to the run)"
    if isinstance(data, PreparedFeatures):
        if name not in data.ctnames: raise ValueError(f"cell type {name!r} is not among the PreparedFeatures cell types (ctnames); available: {data.ctnames}")
        return pd.Series(data.ctfrac[:, data.ctnames.index(name)].astype(np.float64), index=pd.Index(data.bc), name=name), "PreparedFeatures.ctfrac (the cell-type fractions the run was prepared from)"
    what = "no data is attached (e.g. a run reloaded with load_run)" if data is None else f"the run's data is a {type(data).__name__}, which holds no cell-type fractions"
    raise CoSpaceFoldError(f"orient_output(reference_celltype={name!r}) needs cell-type fractions, but {what}. Either attach the raw data with run.attach(spatial_data) (a SpatialData with the "
                           f"run's barcodes in the result order), or pass the fractions as a barcode-indexed pandas Series: run.orient_output(reference=pd.Series(values, index=barcodes, name={name!r}), "
                           "reference_high=<True|False>)")


def _source_identity(run):
    rd = getattr(run, "_results_dir", None); wd = getattr(run, "workdir", None); sel = getattr(run, "selected", None) or {}; info = getattr(run, "info", None) or {}
    ident = dict(workdir=wd, results_dir=(os.path.relpath(rd, wd) if (rd and wd) else rd), selected_seed=sel.get("seed"), structure=(dict(encoder=run.structure[0], decoder=run.structure[1]) if getattr(run, "structure", None) else None),
                 tuned=getattr(run, "tuned", None), algorithm_version=info.get("algorithm_version"), legacy_result=info.get("legacy_result"), default_orientation_rule=sel.get("orientation_rule"),
                 default_orientation_flipped=sel.get("flipped"), files_sha256={})
    if rd:
        for f in ("RESULT_MANIFEST.json", "result.json", "axis.npz", "selection.json"):
            p = os.path.join(rd, f)
            if os.path.exists(p): ident["files_sha256"][f] = sha256_file(p)
    return ident


class OrientedOutput:
    """A detached, oriented view of a finished run's final output (see the module docstring). Every accessor returns a copy; nothing here refers back to the run's arrays."""

    def __init__(self, barcodes, slide, unit, xy, isodepth, depth_oriented, depth_raw, reference_values, metadata):
        self._bc = np.array([str(b) for b in barcodes]); self._slide = np.array([str(s) for s in slide]); self._unit = np.array([str(u) for u in unit]); self._xy = np.array(xy, dtype=np.float64, copy=True)
        self._iso = np.array(isodepth, dtype=np.float64, copy=True); self._dor = np.array(depth_oriented, dtype=np.float64, copy=True); self._raw = np.array(depth_raw, dtype=np.float64, copy=True)
        self._ref = np.array(reference_values, dtype=np.float64, copy=True); self._meta = copy.deepcopy(metadata)
        for a in (self._bc, self._slide, self._unit, self._xy, self._iso, self._dor, self._raw, self._ref): a.setflags(write=False)

    def _s(self, a, name): return pd.Series(np.array(a, copy=True), index=pd.Index(np.array(self._bc, copy=True), name="barcode"), name=name)
    @property
    def isodepth(self): return self._s(self._iso, "isodepth")
    @property
    def depth_oriented(self): return self._s(self._dor, "depth_oriented")
    @property
    def depth_raw(self): return self._s(self._raw, "depth_raw")
    @property
    def reference(self): return self._s(self._ref, "reference_value")
    @property
    def metadata(self): return copy.deepcopy(self._meta)
    @property
    def flipped(self): return bool(self._meta["flipped"])
    @property
    def undetermined(self): return bool(self._meta["undetermined"])

    def to_frame(self):
        return pd.DataFrame(dict(barcode=self._bc, slide=self._slide, unit=self._unit, x=self._xy[:, 0], y=self._xy[:, 1], isodepth=self._iso, depth_oriented=self._dor, depth_raw=self._raw, reference_value=self._ref))

    def to_csv(self, path, overwrite=False):
        """Write the view (columns: barcode, slide, unit, x, y, isodepth, depth_oriented, depth_raw, reference_value; %.17g) and its provenance sidecar <path>.json
        (column meanings, the orientation metadata, the CSV sha256). The sidecar is strict JSON (allow_nan=False): an undefined rho_before / rho_after (constant reference or
        constant axis) is written as null, with orientation.undetermined_reason kept; any other non-finite number raises ValueError. Both files are written to temporary files
        and moved into place only after both are complete, so a failure while writing them (e.g. that ValueError) leaves neither. Existing files are never replaced unless
        overwrite=True. Returns the written DataFrame."""
        path = os.fspath(path); side = path + ".json"; tmp, stmp = path + ".tmp", side + ".tmp"
        if not overwrite and (os.path.exists(path) or os.path.exists(side)): raise FileExistsError(f"{path} or its sidecar {side} already exists; choose another path or pass overwrite=True")
        df = self.to_frame()
        try:
            df.to_csv(tmp, index=False, float_format="%.17g")
            text = json.dumps(dict(kind="cospacefold oriented output (CSV + this sidecar)", csv=os.path.basename(path), csv_sha256=sha256_file(tmp), n_rows=int(len(df)), columns=COLUMNS, null_values=NULL_NOTE,
                                   orientation=_for_json(self._meta), written_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), written_by=f"cospacefold {PACKAGE_VERSION}"),
                              indent=1, ensure_ascii=False, allow_nan=False, default=_strict_default)
            with open(stmp, "w", encoding="utf-8") as f: f.write(text)
            os.replace(tmp, path); os.replace(stmp, side)
        finally:
            for t in (tmp, stmp):
                if os.path.exists(t): os.remove(t)
        return df

    def __repr__(self):
        m = self._meta; r = m["reference"]
        return (f"OrientedOutput({len(self._bc)} spots; reference {r['name']!r} from {r['source'].split(' (')[0]}, reference_high={m['reference_high']}; rho {m['rho_before']:.4g} -> {m['rho_after']:.4g}; "
                f"flipped={m['flipped']}, undetermined={m['undetermined']})")


def orient_view(run, reference_celltype=None, reference=None, reference_high=None):
    """Implementation of CoSpaceFold.orient_output (see the module docstring)."""
    if not isinstance(reference_high, (bool, np.bool_)): raise TypeError(f"reference_high must be True or False (bool): True puts larger reference values at the larger coordinate, False at the smaller one; got {reference_high!r}")
    if (reference_celltype is None) == (reference is None): raise TypeError("pass exactly one of reference_celltype=<cell-type name> (fractions of the attached data) or reference=<pandas Series indexed by barcode>")
    run._need(); r = run.result; bc = np.array([str(b) for b in r["bc"]])
    if reference is not None:
        if not isinstance(reference, pd.Series): raise TypeError(f"reference must be a pandas Series indexed by the run's barcodes; got {type(reference).__name__}")
        series = reference; name = str(reference.name) if reference.name is not None else "reference"; source = "user-supplied pandas Series"
    else: series, source = named_reference(getattr(run, "data", None), reference_celltype); name = reference_celltype
    ref = align_reference(series, bc)
    iso0 = np.array(r["isodepth"], dtype=np.float64, copy=True); dor0 = np.array(r["depth_oriented"], dtype=np.float64, copy=True); raw0 = np.array(r["depth_raw"], dtype=np.float64, copy=True)
    dec = orientation_decision(iso0, ref, reference_high); iso, dor = apply_orientation(iso0, dor0, dec["flipped"]); rho_after = _spearman(iso, ref)[0]
    if not dec["undetermined"] and not (np.sign(rho_after) == dec["desired_sign"]): raise CoSpaceFoldError(f"internal check failed: rho after orientation {rho_after} does not have the requested sign")
    if dec["undetermined"]: warnings.warn(f"orient_output: direction undetermined for reference {name!r} ({dec['undetermined_reason']}); the output is returned NOT reversed and flagged undetermined - no sign was invented", OrientationWarning, stacklevel=3)
    meta = dict(kind="cospacefold output orientation view (post-fit, output only)", package_version=PACKAGE_VERSION, rule=RULE,
                reference=dict(name=name, source=source, n_spots=int(len(bc)), sha256=_sha_bytes(np.ascontiguousarray(ref, dtype="<f8").tobytes()), barcodes_sha256=_sha_bytes("\n".join(bc).encode()),
                               hash_definition="sha256 of the float64 little-endian reference values in the run's barcode order; barcodes_sha256 = sha256 of the barcodes joined by newlines"),
                reference_high=bool(reference_high), desired_sign=dec["desired_sign"], desired_meaning=("larger reference value at the larger coordinate" if reference_high else "larger reference value at the smaller coordinate"),
                statistic="Spearman correlation between the run's default isodepth and the reference over all spots of all units (one pooled value)", rho_before=dec["rho_before"], rho_after=rho_after,
                flipped=dec["flipped"], undetermined=dec["undetermined"], undetermined_reason=dec["undetermined_reason"], rho_zero_tolerance=RHO_ZERO_TOL,
                transform=("isodepth_out = 1 - isodepth_default; depth_oriented_out = -depth_oriented_default (whole cohort)" if dec["flipped"] else "identity (output equals the run's default output)"),
                depth_raw="the network output of the selected seed, unchanged", default_isodepth_sha256=_sha_bytes(np.ascontiguousarray(iso0, dtype="<f8").tobytes()),
                anchor_note=ANCHOR_NOTE, invariance_note=INVARIANCE_NOTE, source_result=_source_identity(run), created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"))
    return OrientedOutput(bc, r["slide"], r["unit"], r["xy"], iso, dor, raw0, ref, meta)

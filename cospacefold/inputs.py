"""Portable prepared-input containers: the two entry points that skip the expensive / external stages.

  PreparedFeatures  the output of stage 1 (per-unit spatial gene test -> union -> Pearson residuals -> PCA; cell-type fractions + their PCA). From here the
                    package recomputes the rough axes, the feature selection, the alignment and the final network. Use it when the features were produced
                    elsewhere (e.g. a benchmark feature file) or when deconvolution / R should not be rerun.
  FinalInput        the output of the whole upstream (targets A, anchor zt, per-unit coordinates co, unit one-hot Bm). From here only the final network is trained.

Both validate their row alignment (one row per spot, unique barcodes, unit labels consistent with the one-hot matrix) and expose md5 fingerprints that the
fit records carry, so a work directory can never silently mix inputs.

cospacefold 0.2: a FinalInput has no orientation reference. Files written by 0.1 may carry ref_celltype / ref_high / orient_ref; from_npz reads them into
`legacy_orientation` (provenance only, LegacyOrientationWarning) and nothing in 0.2 uses them. The constructor no longer accepts those keywords."""
import os, warnings
from dataclasses import dataclass, field
import numpy as np
from ._util import md5_array, sha256_file, fingerprint, natural_sorted, as_str, LegacyOrientationWarning

LEGACY_KEYS = ("ref_celltype", "ref_high", "orient_ref")          # written by cospacefold 0.1; re-saved by 0.2 under the prefix "legacy_"


def _check_rows(name, n, *arrays):
    for label, a in arrays:
        if len(a) != n: raise ValueError(f"{name}: '{label}' has {len(a)} rows, expected {n}")


@dataclass
class PreparedFeatures:
    genePC: np.ndarray            # N x K gene principal components (z-scored over spots)
    cellPC: np.ndarray            # N x K principal components of the standardised cell-type fractions
    ctfrac: np.ndarray            # N x K cell-type fractions (rows sum to ~1)
    ctnames: list                 # K cell-type names (columns of ctfrac)
    xy: np.ndarray                # N x 2 raw spatial coordinates (pixels)
    unit: np.ndarray              # N tissue-unit labels
    bc: np.ndarray                # N unique barcodes
    slide: np.ndarray = None      # N slide labels (default: 'S')
    union: np.ndarray = None      # the spatially variable genes behind genePC (information only)
    varG: np.ndarray = None
    varC: np.ndarray = None
    provenance: dict = field(default_factory=dict)

    def __post_init__(self):
        self.genePC = np.asarray(self.genePC, np.float64); self.cellPC = np.asarray(self.cellPC, np.float64); self.ctfrac = np.asarray(self.ctfrac, np.float64); self.xy = np.asarray(self.xy, np.float64)
        self.unit = as_str(self.unit); self.bc = as_str(self.bc); self.ctnames = [str(c) for c in self.ctnames]
        self.slide = np.asarray(["S"] * len(self.bc)) if self.slide is None else as_str(self.slide)
        n = len(self.bc); _check_rows("PreparedFeatures", n, ("genePC", self.genePC), ("cellPC", self.cellPC), ("ctfrac", self.ctfrac), ("xy", self.xy), ("unit", self.unit), ("slide", self.slide))
        if n < 2: raise ValueError("PreparedFeatures: at least 2 spots are needed")
        if len(set(self.bc)) != n: raise ValueError("PreparedFeatures: barcodes are not unique")
        K = len(self.ctnames)
        if len(set(self.ctnames)) != K: raise ValueError("PreparedFeatures: cell-type names are not unique")
        if self.ctfrac.shape != (n, K): raise ValueError(f"PreparedFeatures: ctfrac has shape {self.ctfrac.shape}, expected {(n, K)}")
        if self.genePC.ndim != 2 or self.cellPC.ndim != 2: raise ValueError("PreparedFeatures: genePC and cellPC must be 2-D")
        if self.genePC.shape[1] != K or self.cellPC.shape[1] != K: raise ValueError(f"PreparedFeatures: stage 1 is symmetric - genePC and cellPC must both have K = {K} columns (the number of cell types); got {self.genePC.shape[1]} and {self.cellPC.shape[1]}. The selection universe names the gene PCs PC0..PC{K - 1}")
        if any(len(u) == 0 for u in self.unit): raise ValueError("PreparedFeatures: empty unit label")
        if self.union is not None: self.union = as_str(self.union)
        if self.xy.shape != (n, 2) or not np.isfinite(self.xy).all(): raise ValueError("PreparedFeatures: xy must be N x 2 and finite")
        if not (np.isfinite(self.genePC).all() and np.isfinite(self.cellPC).all() and np.isfinite(self.ctfrac).all()): raise ValueError("PreparedFeatures: non-finite feature values")

    @property
    def n_spots(self): return len(self.bc)
    @property
    def K(self): return len(self.ctnames)
    @property
    def units(self): return natural_sorted(self.unit)

    def md5s(self):
        """Complete identity of the object (every array that influences the computation or the exported results)."""
        return dict(genePC=md5_array(self.genePC), cellPC=md5_array(self.cellPC), ctfrac=md5_array(self.ctfrac), xy=md5_array(self.xy), unit=md5_array(self.unit), bc=md5_array(self.bc), slide=md5_array(self.slide), ctnames=fingerprint(self.ctnames),
                    union=(None if self.union is None else md5_array(self.union)), varG=(None if self.varG is None else md5_array(np.asarray(self.varG))), varC=(None if self.varC is None else md5_array(np.asarray(self.varC))))

    @classmethod
    def from_npz(cls, path, note=None):
        """Read a feature file with keys genePC, cellPC, ctfrac, ctnames, xy, unit, bc (slide, union, varG, varC optional) - the layout written by to_npz and by the benchmark feature files."""
        z = np.load(path, allow_pickle=True); keys = set(z.files)
        need = ["genePC", "cellPC", "ctfrac", "ctnames", "xy", "unit", "bc"]; miss = [k for k in need if k not in keys]
        if miss: raise ValueError(f"{path}: missing keys {miss}")
        opt = {k: z[k] for k in ("slide", "union", "varG", "varC") if k in keys}
        return cls(genePC=z["genePC"], cellPC=z["cellPC"], ctfrac=z["ctfrac"], ctnames=[str(c) for c in z["ctnames"]], xy=z["xy"], unit=z["unit"], bc=z["bc"], **opt,
                   provenance=dict(kind="prepared features (npz)", file=os.path.abspath(path), sha256=sha256_file(path), note=note))

    def to_npz(self, path):
        d = dict(genePC=self.genePC, cellPC=self.cellPC, ctfrac=self.ctfrac, ctnames=np.array(self.ctnames), xy=self.xy, unit=self.unit, bc=self.bc, slide=self.slide)
        for k in ("union", "varG", "varC"):
            v = getattr(self, k)
            if v is not None: d[k] = np.asarray(v)
        np.savez_compressed(path, **d); return path


@dataclass
class FinalInput:
    A: np.ndarray                 # N x P float32 targets (selected gene PCs + standardised selected cell-type fractions)
    zt: np.ndarray                # N float32 standardised anchor, the warm-up target: for inputs built by cospacefold 0.2, the inferred reference-free aligned anchor (align.spectral_align).
                                  #   legacy: a file written by cospacefold 0.1 carries its historical reference-oriented ALS anchor, which is used as given (see legacy_orientation)
    co: np.ndarray                # N x 2 float32 per-unit centred, RMS-scaled coordinates
    Bm: np.ndarray                # N x nU float32 unit one-hot (columns in unit_order)
    bc: np.ndarray                # N unique barcodes
    unit: np.ndarray              # N unit labels
    unit_order: list              # the nU units in one-hot column order
    xy: np.ndarray = None         # N x 2 raw coordinates (for figures / export)
    slide: np.ndarray = None
    feature_names: list = None    # P names
    iso_anchor: np.ndarray = None # N rank-uniform anchor (information; zt is the training target); its global direction is a coordinate convention, not an anatomical one
    block: list = None            # per feature: 'genePC' or 'ctfrac'
    legacy_orientation: dict = None   # provenance only: {ref_celltype, ref_high, orient_ref} of a file written by cospacefold 0.1; never used by 0.2 (not part of the training fingerprint)
    provenance: dict = field(default_factory=dict)

    def __post_init__(self):
        self.A = np.ascontiguousarray(self.A); self.zt = np.ascontiguousarray(np.asarray(self.zt).reshape(-1)); self.co = np.ascontiguousarray(self.co); self.Bm = np.ascontiguousarray(self.Bm)
        for k in ("A", "zt", "co", "Bm"):
            if getattr(self, k).dtype != np.float32: raise ValueError(f"FinalInput: '{k}' must be float32 (got {getattr(self, k).dtype}); the training arrays are used exactly as stored")
        self.bc = as_str(self.bc); self.unit = as_str(self.unit); self.unit_order = [str(u) for u in self.unit_order]; n = len(self.bc)
        self.slide = np.asarray(["S"] * n) if self.slide is None else as_str(self.slide)
        self.xy = None if self.xy is None else np.asarray(self.xy, np.float64)
        _check_rows("FinalInput", n, ("A", self.A), ("zt", self.zt), ("co", self.co), ("Bm", self.Bm), ("unit", self.unit), ("slide", self.slide), *(((("xy", self.xy),) if self.xy is not None else ())))
        if len(set(self.bc)) != n: raise ValueError("FinalInput: barcodes are not unique")
        if self.A.ndim != 2 or self.co.shape != (n, 2) or self.Bm.ndim != 2: raise ValueError("FinalInput: A must be N x P, co N x 2, Bm N x nU")
        if len(set(self.unit_order)) != len(self.unit_order): raise ValueError("FinalInput: unit_order has duplicates")
        if any(len(u) == 0 for u in self.unit_order): raise ValueError("FinalInput: empty unit label")
        if self.Bm.shape[1] != len(self.unit_order): raise ValueError(f"FinalInput: Bm has {self.Bm.shape[1]} columns but unit_order lists {len(self.unit_order)} units")
        pos = {u: i for i, u in enumerate(self.unit_order)}; bad = sorted(set(self.unit) - set(pos))
        if bad: raise ValueError(f"FinalInput: unit labels not in unit_order: {bad[:5]}")
        idx = np.array([pos[u] for u in self.unit]); expect = np.zeros_like(self.Bm); expect[np.arange(n), idx] = 1
        if not np.array_equal(self.Bm, expect): raise ValueError("FinalInput: the one-hot matrix Bm does not match the unit labels / unit_order (row-unit misalignment)")
        for u in self.unit_order:
            if not (self.unit == u).any(): raise ValueError(f"FinalInput: unit '{u}' of unit_order has no spots")
        if not (np.isfinite(self.A).all() and np.isfinite(self.zt).all() and np.isfinite(self.co).all()): raise ValueError("FinalInput: non-finite values in A / zt / co")
        if self.feature_names is None: self.feature_names = [f"f{i}" for i in range(self.A.shape[1])]
        self.feature_names = [str(x) for x in self.feature_names]
        if len(self.feature_names) != self.A.shape[1]: raise ValueError("FinalInput: feature_names length differs from the number of columns of A")
        if self.iso_anchor is not None: self.iso_anchor = np.asarray(self.iso_anchor, np.float64).reshape(-1); _check_rows("FinalInput", n, ("iso_anchor", self.iso_anchor))
        if self.block is not None: self.block = [str(x) for x in self.block]
        if self.legacy_orientation is not None:
            lo = dict(self.legacy_orientation); bad = sorted(set(lo) - set(LEGACY_KEYS))
            if bad: raise ValueError(f"FinalInput: legacy_orientation accepts only {list(LEGACY_KEYS)} (provenance of a cospacefold 0.1 file); got {bad}")
            if lo.get("orient_ref") is not None: lo["orient_ref"] = np.asarray(lo["orient_ref"], np.float64).reshape(-1); _check_rows("FinalInput", n, ("legacy orient_ref", lo["orient_ref"]))
            lo["ref_celltype"] = None if lo.get("ref_celltype") is None else str(lo["ref_celltype"]); lo["ref_high"] = None if lo.get("ref_high") is None else bool(lo["ref_high"])
            self.legacy_orientation = lo

    @property
    def n_spots(self): return len(self.bc)
    @property
    def n_features(self): return int(self.A.shape[1])
    @property
    def n_units(self): return len(self.unit_order)

    def md5s(self): return dict(A=md5_array(self.A), zt=md5_array(self.zt), co=md5_array(self.co), Bm=md5_array(self.Bm), bc=md5_array(self.bc), unit=md5_array(self.unit))

    def fingerprint(self):
        """TRAINING identity: one hash of everything a fit depends on - the training arrays, the row order (barcodes) and the unit mapping. Two inputs with the same fingerprint
        give the same fit records (they may differ in exported information such as raw coordinates, slide labels, feature names or legacy provenance: see identity())."""
        return fingerprint(dict(self.md5s(), unit_order=self.unit_order))

    def legacy_descriptor(self):
        """Hashable summary of the cospacefold 0.1 orientation provenance (None when the input has none)."""
        lo = self.legacy_orientation
        if lo is None: return None
        return dict(ref_celltype=lo.get("ref_celltype"), ref_high=lo.get("ref_high"), orient_ref=(None if lo.get("orient_ref") is None else md5_array(lo["orient_ref"])))

    def identity(self):
        """COMPLETE identity: the training fingerprint plus every exported / descriptive field (raw coordinates, slide labels, anchor, feature names, blocks, legacy provenance). Used
        for the work-directory cache identity, so results of inputs that differ only in such fields are never mixed."""
        return fingerprint(dict(training=self.fingerprint(), xy=(None if self.xy is None else md5_array(self.xy)), slide=md5_array(self.slide), iso_anchor=(None if self.iso_anchor is None else md5_array(self.iso_anchor)), feature_names=list(self.feature_names),
                                block=(None if self.block is None else list(self.block)), legacy_orientation=self.legacy_descriptor()))

    @classmethod
    def from_npz(cls, path, note=None):
        """Read a final-input file (keys A, zt, co, Bm, bc, unit, unit_order; optional slide, xy, feature_names, iso_anchor, block). A file written by cospacefold 0.1 may also carry
        ref_celltype / ref_high / orient_ref (or, re-saved by 0.2, legacy_ref_celltype / legacy_ref_high / legacy_orient_ref): they are read into `legacy_orientation` as
        provenance only, with a LegacyOrientationWarning, and never used. The benchmark's S1_inputs.npz (keys orient_ref and iso_anchor, no direction) loads the same way."""
        z = np.load(path, allow_pickle=True); keys = set(z.files); miss = [k for k in ("A", "zt", "co", "Bm", "bc", "unit", "unit_order") if k not in keys]
        if miss: raise ValueError(f"{path}: missing keys {miss}")
        lo = {}
        for k in LEGACY_KEYS:
            for kk in (k, "legacy_" + k):
                if kk in keys: lo[k] = z[kk]
        if lo:
            lo = dict(ref_celltype=(str(lo["ref_celltype"]) if "ref_celltype" in lo else None), ref_high=(bool(lo["ref_high"]) if "ref_high" in lo else None), orient_ref=lo.get("orient_ref"))
            warnings.warn(f"{path}: this final input carries cospacefold 0.1 orientation metadata (ref_celltype={lo['ref_celltype']!r}, ref_high={lo['ref_high']}, orient_ref "
                          f"{'present' if lo['orient_ref'] is not None else 'absent'}); cospacefold 0.2 keeps it as provenance only (FinalInput.legacy_orientation) and never uses it. "
                          "Its anchor zt is used as given, and the final axis is oriented to that anchor", LegacyOrientationWarning, stacklevel=2)
        opt = dict(slide=z["slide"] if "slide" in keys else None, xy=z["xy"] if "xy" in keys else None, feature_names=([str(x) for x in z["feature_names"]] if "feature_names" in keys else None),
                   iso_anchor=z["iso_anchor"] if "iso_anchor" in keys else None, block=([str(x) for x in z["block"]] if "block" in keys else None), legacy_orientation=(lo or None))
        return cls(A=z["A"], zt=z["zt"], co=z["co"], Bm=z["Bm"], bc=z["bc"], unit=z["unit"], unit_order=[str(u) for u in z["unit_order"]], **opt,
                   provenance=dict(kind="prepared final input (npz)", file=os.path.abspath(path), sha256=sha256_file(path), note=note, legacy_orientation_keys=sorted(k for k in keys if k in LEGACY_KEYS or k[7:] in LEGACY_KEYS and k.startswith("legacy_"))))

    def to_npz(self, path):
        d = dict(A=self.A, zt=self.zt, co=self.co, Bm=self.Bm, bc=self.bc, unit=self.unit, slide=self.slide, unit_order=np.array(self.unit_order), feature_names=np.array(self.feature_names))
        if self.xy is not None: d["xy"] = self.xy
        if self.iso_anchor is not None: d["iso_anchor"] = self.iso_anchor
        if self.block is not None: d["block"] = np.array(self.block)
        lo = self.legacy_orientation or {}
        if lo.get("ref_celltype") is not None: d["legacy_ref_celltype"] = np.array(lo["ref_celltype"])          # provenance of a 0.1 file, under names 0.1 never reads
        if lo.get("ref_high") is not None: d["legacy_ref_high"] = np.array(bool(lo["ref_high"]))
        if lo.get("orient_ref") is not None: d["legacy_orient_ref"] = np.asarray(lo["orient_ref"], np.float64)
        np.savez_compressed(path, **d); return path

"""Raw-data loading and the SpatialData container (adapted from skindepth/io.py; same loaders, validation added, no hard-coded paths).

A SpatialData bundles everything a run needs, aligned spot-for-spot:
  counts   (N x G float32)  raw UMI counts
  genes    (G,)             gene symbols
  xy       (N x 2 float)    spatial coordinates in ORIGINAL pixels (rigid geometry preserved)
  unit     (N,)             per-spot tissue-unit label (each unit is its own spatial domain; e.g. a strip of skin or one intestine section)
  slide    (N,)             per-spot slide label
  barcode  (N,)             "slide|base" (unique across slides)
  theta    (DataFrame)      N x K cell-type fractions, index = barcode, rows sum ~1

Loaders:
  load_visium(counts=<h5 | h5ad>, positions=<csv>, theta=<csv | DataFrame | .RData>, units=<csv | dict>, slide=.., keep_units=[...])
  load_slides([dict(...), dict(...)])      several slides on the shared gene set
  load_csv(counts=<csv>, coords=<csv>, theta=..., units=<csv?>, slide=..)
theta accepts a CSV path, a DataFrame, or a BayesPrism / PrismST .RData (extracted through R, see rdata.py). Unit filtering is explicit (keep_units / select_units);
the package never drops a unit on its own."""
import os
import numpy as np, pandas as pd
from dataclasses import dataclass
from . import rdata
from ._util import md5_array, natural_sorted, as_str


@dataclass
class SpatialData:
    counts: np.ndarray
    genes: np.ndarray
    xy: np.ndarray
    unit: np.ndarray
    slide: np.ndarray
    barcode: np.ndarray
    theta: pd.DataFrame

    def __post_init__(self):
        self.genes = as_str(self.genes); self.unit = as_str(self.unit); self.slide = as_str(self.slide); self.barcode = as_str(self.barcode); self.xy = np.asarray(self.xy, float)
        n = len(self.barcode)
        if self.counts.shape != (n, len(self.genes)): raise ValueError(f"SpatialData: counts has shape {self.counts.shape}, expected {(n, len(self.genes))}")
        if self.xy.shape != (n, 2): raise ValueError("SpatialData: xy must be N x 2")
        if len(self.unit) != n or len(self.slide) != n: raise ValueError("SpatialData: unit / slide must have one entry per spot")
        if len(set(self.barcode)) != n: raise ValueError("SpatialData: barcodes are not unique")
        if list(self.theta.index.astype(str)) != list(self.barcode): raise ValueError("SpatialData: theta rows are not the barcodes in spot order")
        if self.theta.isna().any().any(): raise ValueError("SpatialData: theta has missing values")
        if len(set(self.theta.columns)) != len(self.theta.columns): raise ValueError("SpatialData: duplicate cell-type names in theta")

    @property
    def n_spots(self): return len(self.barcode)
    @property
    def celltypes(self): return [str(c) for c in self.theta.columns]
    @property
    def units(self): return natural_sorted(self.unit)
    @property
    def slides(self): return list(dict.fromkeys(self.slide.tolist()))
    def __repr__(self):
        return (f"SpatialData({self.n_spots} spots, {len(self.genes)} genes, {len(self.theta.columns)} cell types; slides={self.slides}, units={self.units})")

    def subset(self, mask):
        """Rows where mask is True (same order)."""
        mask = np.asarray(mask, bool)
        return SpatialData(self.counts[mask], self.genes, self.xy[mask], self.unit[mask], self.slide[mask], self.barcode[mask], self.theta.iloc[np.where(mask)[0]])

    def select_units(self, units):
        """Keep the listed units only (explicit filtering by the user)."""
        units = [str(u) for u in units]; bad = [u for u in units if u not in set(self.unit)]
        if bad: raise ValueError(f"select_units: unknown units {bad}")
        return self.subset(np.isin(self.unit, units))

    def md5s(self):
        """Complete identity of the object (counts, genes, coordinates, units, slides, barcodes, fractions, cell-type names)."""
        return dict(counts=md5_array(np.ascontiguousarray(self.counts)), genes=md5_array(self.genes), xy=md5_array(self.xy), unit=md5_array(self.unit), slide=md5_array(self.slide), barcode=md5_array(self.barcode), theta=md5_array(self.theta.values), celltypes=md5_array(np.array(self.celltypes)))


# ---------------------------------------------------------------- theta ------
def _base(b): return str(b).split("|")[-1]


def _theta_slide(rowname, fallback):
    s = str(rowname)
    if "Dec2024" in s: return s.split("Dec2024")[0]        # deconvolution rowname convention "A1Dec2024_...|base" of the original project
    if "|" in s: return s.split("|")[0]
    return fallback


def read_theta(theta, slide_hint=None, rscript=None):
    """Normalise a theta source to a DataFrame indexed by 'slide|base'. Accepts a DataFrame, a CSV path, or a BayesPrism / PrismST .RData path (extracted through R)."""
    if isinstance(theta, pd.DataFrame): df = theta.copy()
    elif isinstance(theta, str) and theta.lower().endswith((".rdata", ".rds")): df = rdata.theta_from_rdata(theta, rscript=rscript)
    elif isinstance(theta, str): df = pd.read_csv(theta, index_col=0)
    else: raise TypeError(f"theta must be a DataFrame, a CSV path or an .RData path, got {type(theta)}")
    df.index = [f"{_theta_slide(r, slide_hint)}|{_base(r)}" for r in df.index]
    return df


# ---------------------------------------------------------------- assemble ---
def _assemble(counts, genes, xy, unit, slide, base_bc, theta, slide_hint, rscript=None):
    slide = np.asarray([str(s) for s in slide]); base_bc = np.asarray([str(b) for b in base_bc])
    barcode = np.asarray([f"{s}|{b}" for s, b in zip(slide, base_bc)])
    th = read_theta(theta, slide_hint=slide_hint, rscript=rscript)
    keep = np.array([b in th.index for b in barcode])
    if keep.sum() == 0: raise ValueError("no barcodes matched between counts / positions and theta - check slide labels / barcode format")
    counts, xy, unit, slide, barcode = counts[keep], xy[keep], np.asarray(unit)[keep], slide[keep], barcode[keep]
    return SpatialData(np.asarray(counts, np.float32), np.asarray(genes), np.asarray(xy, float), np.asarray([str(u) for u in unit]), slide, barcode, th.reindex(barcode))   # float32 counts halve memory


def _read_positions(positions):
    p = pd.read_csv(positions); p.columns = [c.strip() for c in p.columns]
    bccol = "barcode" if "barcode" in p.columns else p.columns[0]
    xcol = next(c for c in p.columns if c in ("pxl_col_in_fullres", "x", "imagecol", "px"))
    ycol = next(c for c in p.columns if c in ("pxl_row_in_fullres", "y", "imagerow", "py"))
    return p.set_index(bccol)[[xcol, ycol]]


def _read_units(units, barcodes):
    """barcode -> unit label. CSV with a barcode column + a units column, or a dict. Missing -> 'unit'."""
    if units is None: return {b: "unit" for b in barcodes}
    if isinstance(units, dict): m = units
    else:
        u = pd.read_csv(units); u.columns = [c.strip() for c in u.columns]
        bccol = "Barcode" if "Barcode" in u.columns else ("barcode" if "barcode" in u.columns else u.columns[0]); ucol = next(c for c in u.columns if c != bccol)
        m = u.set_index(bccol)[ucol].to_dict()
    return {b: m.get(b, "unit") for b in barcodes}


# ---------------------------------------------------------------- Visium -----
def load_visium(counts, positions, theta, units=None, slide=None, keep_units=None, rscript=None):
    """Load one Space Ranger slide. counts = *_filtered_feature_bc_matrix.h5 (or an .h5ad), positions = *_tissue_positions.csv, theta = deconvolution fractions (CSV / DataFrame / .RData),
    units = optional barcode -> unit CSV or dict, slide = slide label (else the file-name prefix), keep_units = explicit list of unit labels to keep (as named in the units file)."""
    import scanpy as sc
    slide = slide or os.path.basename(counts).split("_")[0]
    a = sc.read_10x_h5(counts) if counts.endswith(".h5") else sc.read_h5ad(counts); a.var_names_make_unique()
    pos = _read_positions(positions); umap = _read_units(units, list(a.obs_names))
    bc = [b for b in a.obs_names if b in pos.index and (keep_units is None or umap[b] in keep_units)]
    a = a[bc]; X = a.X; X = np.asarray(X.todense()) if hasattr(X, "todense") else np.asarray(X)
    xy = pos.loc[bc].values.astype(float)
    unit = [f"{slide}_{umap[b]}" if not str(umap[b]).startswith(slide) else str(umap[b]) for b in bc]
    return _assemble(X, np.array(a.var_names), xy, unit, [slide] * len(bc), bc, theta, slide, rscript=rscript)


def load_slides(slides, rscript=None):
    """Concatenate several load_visium(...) keyword dicts into one SpatialData on the shared gene set."""
    ds = [load_visium(**s, rscript=rscript) for s in slides]
    common = [g for g in ds[0].genes if all(g in set(d.genes) for d in ds[1:])]
    idx = [{g: i for i, g in enumerate(d.genes)} for d in ds]
    counts = np.vstack([d.counts[:, [ix[g] for g in common]] for d, ix in zip(ds, idx)]); theta = pd.concat([d.theta for d in ds]); bcs = np.concatenate([d.barcode for d in ds])
    return SpatialData(counts, np.array(common), np.vstack([d.xy for d in ds]), np.concatenate([d.unit for d in ds]), np.concatenate([d.slide for d in ds]), bcs, theta.reindex(bcs))


# ---------------------------------------------------------------- CSV --------
def load_csv(counts, coords, theta, units=None, slide="S", genes_are_columns=True, rscript=None):
    """Generic CSV loader. counts = spots x genes CSV (barcode index; genes_are_columns=False for genes x spots). coords = CSV with barcode + x, y columns. theta = CSV / DataFrame / .RData."""
    c = pd.read_csv(counts, index_col=0)
    if not genes_are_columns: c = c.T
    xydf = _read_positions(coords); bc = [b for b in c.index if b in xydf.index]; c = c.loc[bc]; umap = _read_units(units, bc)
    unit = [f"{slide}_{umap[b]}" if not str(umap[b]).startswith(str(slide)) else str(umap[b]) for b in bc]
    return _assemble(c.values, np.array(c.columns), xydf.loc[bc].values.astype(float), unit, [slide] * len(bc), bc, theta, slide, rscript=rscript)

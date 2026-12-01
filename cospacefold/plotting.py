"""Depth-profile figures (adapted from skindepth/plotting.py; the optional second curve is now any `compare` axis with a caller-given label, not a ground truth):

  1. plot_celltype_fraction(data, iso, ...)       cell-type fraction over the depth axis
  2. plot_gene_expression(data, iso, genes, ...)   depth-normalised TOTAL gene expression over the depth axis
  3. plot_gene_celltype(gene, iso, zsource, ...)   cell-type-SPECIFIC gene expression (deconvolution Z) over the depth axis - combined matrix
     (stacked absolute + stacked fraction + per-group / cell-type breakdown) or a standalone stacked-area chart, with arbitrary cell-type merges (groups)
  4. plot_celltype_gene_matrix / plot_stacked_compare: gene x cell-type matrices, one or several datasets side by side
  5. plot_spatial(data_or_coords, iso, ...)        the axis on the tissue: raw coordinates, one panel per slide, equal scale, one shared colour scale (0.2.3)

`iso` may be an array aligned to data.barcode, or a {barcode: value} dict / pandas Series indexed by data.barcode ('slide|base'); duplicate barcodes raise and spots without a
value are reported. Families 1-3 rank-map the axis to [0, 1] before plotting; families 4 use the supplied values as given (pass a [0, 1] axis such as run.isodepth); plot_spatial
colours the supplied values as given. Cell-type-specific Z (families 3-4) comes from CellTypeZ (precomputed CSVs, extraction from a SpaceFold sf.obj .RData through R, or the analytic
E[Z | X, theta, phi] fallback). The group presets (PRESET_SPLIT) name skin cell types; absent names are ignored, so they are harmless for other tissues."""
import os, textwrap, warnings, functools
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.stats import rankdata
from . import rdata

AXIS_LABEL = "isodepth (rank 0 -> 1)"
EPIDERMIS = ["EpdSC", "Suprabasal", "prolif. EpdSC"]
FOLLICLE = ["HFSC", "upper HF", "companion layer", "Sebaceous gland", "HG (anagen)", "HF (anagen)", "Hair shaft (anagen)"]
PRESET_SPLIT = {"epidermis": EPIDERMIS, "hair follicle": FOLLICLE}
PRESET_MERGE = {"all epithelial": EPIDERMIS + FOLLICLE}

_BASE_COLORS = [c for i, c in enumerate(plt.cm.tab20.colors) if i not in (14, 15)] + list(plt.cm.tab20b.colors)  # no greys: grey is the dashed abundance overlay
_CANONICAL_CTS = ["epidermis", "hair follicle", "all epithelial", "HG (telogen)", "Fibroblasts", "Myofibroblasts and fibroblasts", "endothelial", "Macrophages", "DETC", "CD4 abT cells", "CD8 abT cells",
                  "monocytes and neutrophils", "monocytes", "Langerhans cells", "Dendritic cells", "dermal gdT cells", "activated T cells", "Granulocytes", "EpdSC", "Suprabasal", "prolif. EpdSC",
                  "HFSC", "upper HF", "companion layer", "Sebaceous gland", "HG (anagen)", "HF (anagen)", "Hair shaft (anagen)"]
CELLTYPE_COLORS = {n: _BASE_COLORS[i % len(_BASE_COLORS)] for i, n in enumerate(_CANONICAL_CTS)}


def celltype_colmap(labels):
    """Colour per label: the canonical colour if known, else the next unused base colour (deterministic)."""
    used = {CELLTYPE_COLORS[l] for l in labels if l in CELLTYPE_COLORS}; free = [c for c in _BASE_COLORS if c not in used]; fi = 0; out = {}
    for l in labels:
        if l in CELLTYPE_COLORS: out[l] = CELLTYPE_COLORS[l]
        else: out[l] = free[fi % len(free)]; fi += 1
    return out


def _quiet(f):
    """Silence warnings inside a figure function only (numpy empty-slice / matplotlib layout noise). Before 0.2.3 this was a module-level warnings.filterwarnings("ignore"),
    which also hid the package's own AlignmentWarning / LegacyOrientationWarning for the whole session."""
    @functools.wraps(f)
    def g(*a, **k):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); return f(*a, **k)
    return g


def uni(v):
    v = np.asarray(v, float); o = np.full(len(v), np.nan); k = ~np.isnan(v)
    o[k] = (rankdata(v[k]) - 1) / max(k.sum() - 1, 1); return o


def smooth_profile(axis, val, K=45, bwmin=0.02, nq=80):
    """Adaptive-bandwidth kNN Gaussian smoother of a fraction / expression profile vs a [0, 1] depth axis: bandwidth = max(distance to the K-th nearest spot, bwmin). Returns (xq, mean, sem)."""
    axis = np.asarray(axis, float); val = np.asarray(val, float); ok = ~np.isnan(axis) & ~np.isnan(val); axis, val = axis[ok], val[ok]
    xq = np.linspace(0, 1, nq); m = np.full(nq, np.nan); s = np.full(nq, np.nan)
    if len(axis) < 5: return xq, m, s
    Kf = min(K, len(axis) - 1)
    for i, x in enumerate(xq):
        dist = np.abs(axis - x); h = max(np.partition(dist, Kf)[Kf], bwmin); w = np.exp(-0.5 * (dist / h) ** 2); sw = w.sum()
        if sw < 1e-9: continue
        mean = (w * val).sum() / sw; neff = sw * sw / (w * w).sum(); var = (w * (val - mean) ** 2).sum() / sw; m[i] = mean; s[i] = np.sqrt(var / max(neff, 1))
    return xq, m, s


def _wrap(lab, width=13): return "\n".join(textwrap.wrap(lab.replace(" and ", " & "), width=width, break_long_words=False)) or lab


def _iso_array(data, iso):
    """Axis values in data.barcode order. A Series / dict is matched by barcode: duplicate barcodes raise; spots without a value are reported (they are left out of the curves)."""
    if isinstance(iso, (dict, pd.Series)):
        s = pd.Series(iso) if isinstance(iso, dict) else iso
        if s.index.has_duplicates: raise ValueError(f"the depth axis has duplicate barcodes, e.g. {list(s.index[s.index.duplicated()].unique()[:3])}")
        v = s.reindex(pd.Index(data.barcode)).to_numpy(dtype=float); miss = int(np.isnan(v).sum())
        if miss: print(f"note: {miss} of {len(v)} spots have no value on the depth axis and are left out (e.g. {[b for b, x in zip(data.barcode, v) if np.isnan(x)][:3]})", flush=True)
        return v
    v = np.asarray(iso, float)
    if len(v) != len(data.barcode): raise ValueError(f"the depth axis has {len(v)} values for {len(data.barcode)} spots; pass a barcode-indexed pandas Series")
    return v


def _lognorm_expr(data, genes):
    """Depth-normalised expression: counts / total * 1e4, then log1p (the normalize_total(1e4) + log1p recipe), for the present genes."""
    present = [g for g in genes if g in set(data.genes)]; pos = {g: i for i, g in enumerate(data.genes)}; X = np.asarray(data.counts, float); tot = X.sum(1, keepdims=True); tot[tot == 0] = 1
    E = np.log1p(X[:, [pos[g] for g in present]] / tot * 1e4)
    return pd.DataFrame(E, columns=present, index=list(data.barcode)), [g for g in genes if g not in present]


# --------------------------------------------------- 1. cell-type fraction ----
@_quiet
def plot_celltype_fraction(data, iso, groups=None, tag="run", compare=None, compare_label="comparison axis", outdir=".", show=False, ncol=5, axis_label=AXIS_LABEL):
    """Small multiples: each cell type (or merged group) fraction vs the depth axis (blue) and an optional second axis (orange), adaptive-kNN smoothed. groups = dict merging cell types."""
    z = uni(_iso_array(data, iso)); cu = uni(_iso_array(data, compare)) if compare is not None else None; theta = data.theta
    if groups:
        cols = {g: theta[[c for c in mem if c in theta.columns]].sum(1).values for g, mem in groups.items()}; rest = [c for c in theta.columns if c not in sum([list(m) for m in groups.values()], [])]
        for c in rest: cols[c] = theta[c].values
        items = list(cols.items())
    else: items = [(c, theta[c].values) for c in theta.columns]
    items.sort(key=lambda kv: -np.nanmean(kv[1])); n = len(items); nr = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nr, ncol, figsize=(4.3 * ncol, 3.2 * nr)); axs = np.atleast_1d(axs).ravel()
    for i, (name, v) in enumerate(items):
        a = axs[i]; c, m, s = smooth_profile(z, v); a.plot(c, m, "-", color="#1f77b4", lw=2, label=axis_label.split(" (")[0]); a.fill_between(c, m - s, m + s, color="#1f77b4", alpha=.15)
        if cu is not None: c2, m2, s2 = smooth_profile(cu, v); a.plot(c2, m2, "-", color="#ff7f0e", lw=1.8, label=compare_label); a.fill_between(c2, m2 - s2, m2 + s2, color="#ff7f0e", alpha=.12)
        a.set_title(f"{name}  (mean {np.nanmean(v):.2f})", fontsize=9); a.set_xlim(0, 1); a.tick_params(labelsize=7)
        if i == 0: a.legend(fontsize=7)
    for j in range(n, len(axs)): axs[j].axis("off")
    fig.suptitle(f"[{tag}] cell-type fraction over the depth axis ({axis_label})", fontsize=14, y=1.0)
    plt.tight_layout(); os.makedirs(outdir, exist_ok=True); fn = f"{outdir}/{tag}_celltype_fraction.png"; plt.savefig(fn, dpi=140, bbox_inches="tight")
    plt.show() if show else plt.close(); print("saved", fn); return fn


# --------------------------------------------------- 2. total gene expression -
@_quiet
def plot_gene_expression(data, iso, genes, tag="run", compare=None, compare_label="comparison axis", outdir=".", show=False, ncol=6, axis_label=AXIS_LABEL):
    """Depth-normalised TOTAL expression of each gene vs the depth axis (blue) + an optional second axis (orange)."""
    z = uni(_iso_array(data, iso)); cu = uni(_iso_array(data, compare)) if compare is not None else None; expr, miss = _lognorm_expr(data, genes)
    if miss: print(f"[{tag}] genes not found: {miss}")
    genes = list(expr.columns); n = len(genes); nr = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nr, ncol, figsize=(3.4 * ncol, 3.0 * nr)); axs = np.atleast_1d(axs).ravel()
    for i, g in enumerate(genes):
        v = expr[g].values; a = axs[i]; c, m, s = smooth_profile(z, v); a.plot(c, m, "-", color="#1f77b4", lw=1.8, label=axis_label.split(" (")[0]); a.fill_between(c, m - s, m + s, color="#1f77b4", alpha=.13)
        if cu is not None: c2, m2, s2 = smooth_profile(cu, v); a.plot(c2, m2, "-", color="#ff7f0e", lw=1.8, label=compare_label); a.fill_between(c2, m2 - s2, m2 + s2, color="#ff7f0e", alpha=.12)
        a.set_title(g, fontsize=10); a.set_xlim(0, 1); a.tick_params(labelsize=7)
        if i == 0: a.legend(fontsize=7)
    for j in range(n, len(axs)): axs[j].axis("off")
    fig.suptitle(f"[{tag}] depth-normalised gene expression over the depth axis ({axis_label})", fontsize=14, y=1.0)
    plt.tight_layout(); os.makedirs(outdir, exist_ok=True); fn = f"{outdir}/{tag}_gene_expression.png"; plt.savefig(fn, dpi=160, bbox_inches="tight")
    plt.show() if show else plt.close(); print("saved", fn); return fn


# --------------------------------------------------- 3. cell-type-specific ----
def _sfkey(b):
    """Barcode of a Z file -> the package's canonical 'slide|base'. Canonical keys are kept as they are ('A1|AAAC-1' -> 'A1|AAAC-1'); the historical deconvolution row-name
    convention of the original project maps to its slide ('A1Dec2024_sample|AAAC-1' -> 'A1|AAAC-1'). A key without a slide part cannot be matched across slides and raises."""
    b = str(b).strip(); slide, sep, base = b.rpartition("|")
    if "Dec2024" in slide: slide = slide.split("Dec2024")[0]
    elif "|" in slide: raise ValueError(f"Z barcode {b!r}: expected 'slide|base' (one '|'), as in the run's barcodes")
    if not sep or not slide or not base: raise ValueError(f"Z barcode {b!r}: expected 'slide|base' (e.g. 'A1|AAACAAGTATCTCCCA-1'), as in the run's barcodes")
    return f"{slide}|{base}"


def _z_keys(z, path):
    """Canonical keys of a Z table; malformed or duplicate keys raise (two rows on one spot would distort the cartography)."""
    if "barcode" not in z.columns: raise ValueError(f"{path}: no 'barcode' column")
    keys = z["barcode"].map(_sfkey)
    if keys.duplicated().any():
        d = keys[keys.duplicated(keep=False)]; raise ValueError(f"{path}: {int(keys.duplicated().sum())} duplicate spot(s) after barcode normalisation, e.g. {list(z.loc[d.index[:2], 'barcode'])} -> {d.iloc[0]!r}")
    return keys


class CellTypeZ:
    """Cell-type-specific expression Z (spot x cell type) per gene. Reads precomputed {GENE}_Z_raw_{tag}.csv from z_dir; if a gene is absent, extracts it from sf.obj .RData
    files via R (rdata.z_from_sfobj). A gene the deconvolution never included has no Z there: pass `ez` (dict(ref_rdata, st_counts_rdata, theta_csv, phase_col)) to fall back to the
    analytic E[Z | X, theta, phi]; every gene obtained this way is recorded in EZ_derived_{tag}.txt and flagged in the figures (is_ez)."""
    def __init__(self, z_dir, tag, sf_files=None, classes="", rscript=None, ez=None):
        self.z_dir, self.tag, self.sf_files, self.classes, self.rscript, self.ez = z_dir, tag, sf_files, classes, rscript, ez
    def path(self, gene): return os.path.join(self.z_dir, f"{gene.upper()}_Z_raw_{self.tag}.csv")
    @property
    def _manifest(self): return os.path.join(self.z_dir, f"EZ_derived_{self.tag}.txt")
    def _ez_genes(self):
        if not os.path.exists(self._manifest): return set()
        return {l.strip().upper() for l in open(self._manifest) if l.strip()}
    def is_ez(self, gene): return gene.upper() in self._ez_genes()
    def _mark_ez(self, gene):
        g = gene.upper()
        if g not in self._ez_genes():
            with open(self._manifest, "a") as f: f.write(g + "\n")
    @property
    def _noz_file(self): return os.path.join(self.z_dir, f"EZ_unscoreable_{self.tag}.txt")
    def unscoreable(self):
        if not os.path.exists(self._noz_file): return {}
        return dict(l.rstrip("\n").split("\t", 1) for l in open(self._noz_file) if "\t" in l)
    def ensure(self, genes):
        """Make sure every gene has a Z file, deriving all missing ones by E[Z] in ONE R call. Returns {gene: 'deconvolution' | 'E[Z]' | '<reason it has no Z>'}."""
        G = list(dict.fromkeys(str(g).upper() for g in genes)); known = self.unscoreable(); miss = [g for g in G if not os.path.exists(self.path(g)) and g not in known]
        if miss and self.ez:
            print(f"[{self.tag}] deriving E[Z] for {len(miss)} gene(s) in one R call ...", flush=True); out = rdata.ez_from_reference(miss, tag=self.tag, outdir=self.z_dir, rscript=self.rscript, **self.ez); why = {}
            for key, reason in (("NOT IN SPATIAL ANNOTATION:", "symbol not in the spatial gene annotation"), ("NOT IN REFERENCE:", "measured in tissue but absent from the single-cell reference"), ("NO REFERENCE EXPRESSION (skipped):", "zero expression in every reference cell type of this stage")):
                for line in out.splitlines():
                    if key in line:
                        for g in line.split(key, 1)[1].split(","):
                            if g.strip(): why[g.strip().upper()] = reason
            with open(self._noz_file, "a") as f:
                for g in miss:
                    if os.path.exists(self.path(g)): self._mark_ez(g)
                    else: f.write(f"{g}\t{why.get(g, 'not derivable')}\n")
        known = self.unscoreable(); ez = self._ez_genes()
        return {g: ("E[Z]" if g in ez else "deconvolution") if os.path.exists(self.path(g)) else known.get(g, "no Z file and no ez= config to derive one") for g in G}
    def get(self, gene):
        gene = gene.upper(); p = self.path(gene)
        if not os.path.exists(p) and self.sf_files:
            print(f"[{gene}] extracting Z from sf.obj via R ...", flush=True)
            try: rdata.z_from_sfobj(gene, self.sf_files, self.tag, self.z_dir, self.classes, self.rscript)
            except Exception as e: print(f"[{gene}] sf.obj extraction failed: {e}", flush=True)
        if not os.path.exists(p) and self.ez and gene not in self.unscoreable():
            print(f"[{gene}] not in the deconvolution gene set - computing E[Z|X,theta,phi] ...", flush=True); rdata.ez_from_reference(gene, tag=self.tag, outdir=self.z_dir, rscript=self.rscript, **self.ez)
            if os.path.exists(p): self._mark_ez(gene)
        if not os.path.exists(p): raise FileNotFoundError(f"{p} not found; pass sf_files= and/or ez= to derive it")
        z = pd.read_csv(p); z["key"] = _z_keys(z, p); return z


SpaceFoldZ = CellTypeZ          # migration alias


def _entities(z, groups):
    cts = [c for c in z.columns if c not in ("barcode", "key", "iso")]; grouped = set(sum([list(m) for m in groups.values()], [])) if groups else set(); ungr = [c for c in cts if c not in grouped]
    ents = [(g, [m for m in mem if m in cts]) for g, mem in (groups.items() if groups else [])] + [(c, [c]) for c in ungr]
    return [(lab, mem) for lab, mem in ents if mem]


def _match_iso(z, iso_series):
    """Z rows matched to the depth axis by canonical barcode. No match raises; a partial match is reported with counts (never silently)."""
    if iso_series.index.has_duplicates: raise ValueError("the depth axis has duplicate barcodes")
    z = z.copy(); z["iso"] = z["key"].map(iso_series.to_dict()); ok = z["iso"].notna(); n_ax = int(iso_series.notna().sum()); n_ok = int(ok.sum())
    if n_ok == 0: raise ValueError(f"no Z spots matched the depth-axis barcodes (Z keys e.g. {list(z['key'][:2])}, axis e.g. {list(iso_series.index[:2])}) - check the slide labels / tag")
    if n_ok < len(z) or n_ok < n_ax: print(f"note: Z matched {n_ok} spots; {len(z) - n_ok} Z row(s) are not on the axis, {n_ax - n_ok} axis spot(s) have no Z row", flush=True)
    return z[ok].reset_index(drop=True)


@_quiet
def plot_gene_celltype(gene, iso, zsource, data=None, groups=PRESET_SPLIT, tag="run", outdir=".", show=False, pdf=True, axis_label=AXIS_LABEL):
    """COMBINED matrix figure for one gene: row 0 stacked ABSOLUTE, row 1 stacked FRACTION, rows 2+ per-entity (merged groups + every ungrouped cell type) breakdown with the cell-type abundance (dashed grey, right axis)."""
    gene = gene.upper(); iso_series = iso if isinstance(iso, pd.Series) else pd.Series(_iso_array(data, iso), index=data.barcode); z = _match_iso(zsource.get(gene), iso_series)
    if len(z) == 0: raise ValueError("no Z spots matched the depth-axis barcodes - check tag / slide labels")
    isov = uni(z["iso"].values); ents = _entities(z, groups); colmap = celltype_colmap([lab for lab, _ in ents]); X = np.linspace(0, 1, 80); NE = len(ents); cur = {}; cmax = 0.0
    for lab, mem in ents: _, m, s = smooth_profile(isov, z[mem].sum(1).values); m = np.clip(m, 0, None); cur[lab] = (m, s); cmax = max(cmax, float(np.nanmax(m + s)))
    abund = {}; amax = 0.0
    if data is not None:
        isod = uni(_iso_array(data, iso_series)); theta = data.theta
        for lab, mem in ents:
            mm = [x for x in mem if x in theta.columns]
            if not mm: abund[lab] = None; continue
            _, mf, _ = smooth_profile(isod, theta[mm].sum(1).values); mf = np.clip(mf, 0, None); abund[lab] = mf; amax = max(amax, float(np.nanmax(mf)))
    NR = 2 + NE; fig = plt.figure(figsize=(6.9, 1.3 * (4.8 + NE))); gs = fig.add_gridspec(NR, 1, height_ratios=[2.4, 2.4] + [1] * NE, hspace=0.5, top=0.955, bottom=0.03, left=0.16, right=0.9); M = np.array([cur[lab][0] for lab, _ in ents])
    for ri, norm in [(0, False), (1, True)]:
        a = fig.add_subplot(gs[ri, 0]); MM = M / np.where(M.sum(0) == 0, 1, M.sum(0)) if norm else M; a.stackplot(X, MM, colors=[colmap[lab] for lab, _ in ents], edgecolor="none")
        a.set_xlim(0, 1); a.set_ylim(0, 1 if norm else None); a.tick_params(labelsize=6); a.set_ylabel("stacked\nFRACTION" if norm else "stacked\nABSOLUTE", fontsize=9, fontweight="bold")
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=colmap[lab]) for lab, _ in ents], [lab for lab, _ in ents], loc="upper center", bbox_to_anchor=(0.5, 0.985), ncol=min(4, NE), fontsize=7, frameon=False, labelspacing=0.3)
    for ei, (lab, _) in enumerate(ents):
        a = fig.add_subplot(gs[2 + ei, 0]); m, s = cur[lab]; a.plot(X, m, "-", color=colmap[lab], lw=1.8); a.fill_between(X, m - s, m + s, color=colmap[lab], alpha=.2)
        if np.nanmax(m) > 0.05 * (cmax or 1): pk = X[int(np.nanargmax(m))]; a.axvline(pk, color="k", ls=":", lw=1); a.text(pk, 0.83, f"{pk:.2f}", transform=a.get_xaxis_transform(), fontsize=7, ha="center")
        a.set_ylabel(_wrap(lab), fontsize=7, fontweight="bold", color=colmap[lab], rotation=90, va="center", labelpad=20); a.set_xlim(0, 1); a.set_ylim(0, (cmax or 1) * 1.06); a.tick_params(labelsize=6)
        fa = abund.get(lab)
        if fa is not None:
            a2 = a.twinx(); a2.patch.set_visible(False); a2.plot(X, fa, "--", color="#555", lw=1.3); a2.set_ylim(0, (amax or 1) * 1.06); a2.set_yticks(np.round(np.linspace(0, amax, 3), 2)); a2.tick_params(axis="y", labelsize=5.5, colors="#555", length=2)
            a2.set_ylabel("abundance", fontsize=6, color="#555", rotation=270, labelpad=8, va="bottom")
        if ei == NE - 1: a.set_xlabel(axis_label, fontsize=8)
    fig.suptitle(f"{gene}: cell-type-specific expression (solid, LEFT axis) + cell-type abundance (dashed grey, RIGHT axis) over the depth axis\nstacked (abs+frac) + per-group/cell-type breakdown;  dotted vertical = expression peak", fontsize=11, y=0.997, va="top")
    os.makedirs(outdir, exist_ok=True); fn = f"{outdir}/{tag}_{gene}_celltype.png"; plt.savefig(fn, dpi=150)
    if pdf: plt.savefig(fn[:-4] + ".pdf")
    plt.show() if show else plt.close(); print("saved", fn + (" + .pdf" if pdf else "")); return fn


@_quiet
def plot_gene_celltype_stacked(gene, iso, zsource, data=None, groups=PRESET_SPLIT, normalize=True, tag="run", outdir=".", show=False, axis_label=AXIS_LABEL):
    """Standalone stacked-area chart: each entity's contribution to the gene, stacked over the depth axis. normalize=True -> 100 % stacked (fraction); False -> absolute."""
    gene = gene.upper(); iso_series = iso if isinstance(iso, pd.Series) else pd.Series(_iso_array(data, iso), index=data.barcode); z = _match_iso(zsource.get(gene), iso_series); isov = uni(z["iso"].values)
    ents = _entities(z, groups); X = np.linspace(0, 1, 80); cur = {lab: np.clip(smooth_profile(isov, z[mem].sum(1).values)[1], 0, None) for lab, mem in ents}
    ents = sorted(ents, key=lambda e: X[int(np.nanargmax(cur[e[0]]))] if np.nanmax(cur[e[0]]) > 0 else 1.0); colmap = celltype_colmap([lab for lab, _ in ents])
    M = np.array([cur[lab] for lab, _ in ents]); M = M / np.where(M.sum(0) == 0, 1, M.sum(0)) if normalize else M
    fig, a = plt.subplots(figsize=(8, 6)); a.stackplot(X, M, colors=[colmap[lab] for lab, _ in ents], labels=[lab for lab, _ in ents], edgecolor="none")
    a.set_xlim(0, 1); a.set_ylim(0, 1 if normalize else None); a.set_xlabel(axis_label); a.set_ylabel(f"fraction of {gene} expression" if normalize else f"{gene} expression (stacked)")
    a.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8); a.set_title(f"{gene}: {'fraction' if normalize else 'total'} cell-type contribution over depth", fontsize=13)
    plt.tight_layout(); os.makedirs(outdir, exist_ok=True); fn = f"{outdir}/{tag}_{gene}_stacked_{'frac' if normalize else 'abs'}.png"; plt.savefig(fn, dpi=150, bbox_inches="tight"); plt.show() if show else plt.close(); print("saved", fn); return fn


def overlap_qa(fig, tag="", min_px=2.0):
    """Collision check before saving: reports pairs of text elements whose boxes intersect by more than min_px in both directions, and text running off the canvas."""
    fig.canvas.draw(); r = fig.canvas.get_renderer(); items = []
    def add(t, is_tick=False):
        if t is not None and t.get_visible() and t.get_text().strip(): items.append((t.get_text()[:40].replace("\n", " "), t.get_window_extent(r), is_tick))
    for ax in fig.axes:
        if not ax.get_visible(): continue
        for t in [ax.title] + list(ax.texts): add(t)
        if ax.axison:
            for t in (ax.xaxis.label, ax.yaxis.label): add(t)
            for t in list(ax.get_xticklabels()) + list(ax.get_yticklabels()): add(t, True)
    for t in fig.texts: add(t)
    for lg in list(fig.legends) + [ax.get_legend() for ax in fig.axes if ax.get_legend() is not None]:
        for t in lg.get_texts(): add(t)
        add(lg.get_title())
    hits = []; Wc, Hc = fig.canvas.get_width_height()
    for n1, b1, _k in items:
        if b1.x0 < -1 or b1.y0 < -1 or b1.x1 > Wc + 1 or b1.y1 > Hc + 1: hits.append(f"{n1!r} runs OFF the canvas (x {b1.x0:.0f}..{b1.x1:.0f} of {Wc}, y {b1.y0:.0f}..{b1.y1:.0f} of {Hc})")
    for i in range(len(items)):
        n1, b1, k1 = items[i]
        for j in range(i + 1, len(items)):
            n2, b2, k2 = items[j]
            if k1 and k2: continue
            if b1.x1 <= b2.x0 or b2.x1 <= b1.x0 or b1.y1 <= b2.y0 or b2.y1 <= b1.y0: continue
            w = min(b1.x1, b2.x1) - max(b1.x0, b2.x0); h = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
            if w > min_px and h > min_px: hits.append(f"{n1!r} x {n2!r} ({w:.0f}x{h:.0f} px)")
    print(f"[overlap QA{(' ' + tag) if tag else ''}] {len(hits)} text collision(s) / off-canvas" + (":" if hits else ""), flush=True)
    for h_ in hits[:25]: print("   !!", h_, flush=True)
    if len(hits) > 25: print(f"   ... and {len(hits) - 25} more", flush=True)
    return hits


def _class_brace(bax, y0, y1, x, label, color="0.25", w=0.011, fontsize=9):
    n = 201; y = np.linspace(y0, y1, n); yh = y[:n // 2 + 1]; beta = 16.0 / max(y1 - y0, 1e-6)
    xh = 1 / (1 + np.exp(-beta * (yh - yh[0]))) + 1 / (1 + np.exp(-beta * (yh - yh[-1]))); xc = np.concatenate((xh, xh[-2::-1])); xc = (xc - xc.min()) / (xc.max() - xc.min() + 1e-12)
    bax.plot(x - w * xc, y, color=color, lw=0.9, clip_on=False, solid_joinstyle="round"); bax.text(x - w - 0.006, 0.5 * (y0 + y1), label, rotation=90, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=color)


@_quiet
def plot_celltype_gene_matrix(genes=None, iso=None, zsource=None, data=None, groups=PRESET_SPLIT, gene_classes=None, order_by_expression=None, columns=None, title="", tag="run", outdir=".", pdf=None, show=False, display_names=None):
    """MATRIX: rows = genes, columns = cell types (the `groups` entities, then every ungrouped cell type by abundance) preceded by 2 stacked columns (ABS, FRAC). Panel (gene i, cell type j) =
    cell-type-specific expression (solid) + that cell type's abundance (dashed grey, right y). A gene without Z falls back to ONE bulk-expression panel. gene_classes = list of (class, [genes])
    draws all classes on one figure with curly-brace labels. Pass a PdfPages as `pdf` to write one page."""
    iso_series = iso if isinstance(iso, pd.Series) else pd.Series(_iso_array(data, iso), index=data.barcode); theta = data.theta; X = np.linspace(0, 1, 80); isod = _iso_array(data, iso_series)
    if gene_classes is None: gene_classes = [(None, genes)]
    if order_by_expression is None: order_by_expression = any(c is not None for c, _ in gene_classes)
    grouped = set(sum([list(m) for m in groups.values()], [])) if groups else set()
    ungr = list(columns) if columns is not None else sorted([c for c in theta.columns if c not in grouped], key=lambda c: -theta[c].mean())
    ents = [(g, [m for m in mem if m in theta.columns]) for g, mem in (groups.items() if groups else [])]; ents = [(l, m) for l, m in ents if m] + [(c, [c]) for c in ungr]
    NC = len(ents); colmap = celltype_colmap([lab for lab, _ in ents]); ab = {}; amaxg = 0.0
    for lab, mem in ents:
        mm = [x for x in mem if x in theta.columns]
        if not mm: ab[lab] = None; continue
        _, mf, _ = smooth_profile(isod, theta[mm].sum(1).values); mf = np.clip(mf, 0, None); ab[lab] = mf; amaxg = max(amaxg, float(np.nanmax(mf)))
    amaxg = amaxg or 1.0; abpk = {lab: np.linspace(0, 1, 80)[int(np.nanargmax(ab[lab]))] for lab in ab if ab[lab] is not None}
    up2var = {str(g).upper(): g for g in data.genes}; resolved = []; dropped = []
    for cname, glist in gene_classes:
        res = []
        for g in (glist or []):
            G = str(g).upper()
            if zsource is not None:                            # zsource=None: no Z at all -> every gene is a labelled '(total)' row
                try: res.append((G, "Z", zsource.get(G))); continue
                except FileNotFoundError: pass                 # no Z file for this gene -> the labelled '(total)' row; invalid Z data (ValueError) propagates
            if G in up2var: res.append((G, "total", up2var[G]))
            else: dropped.append(G)
        resolved.append((cname, res))
    if dropped: print(f"[{tag}] {len(dropped)} gene(s) in neither Z nor counts, dropped: {dropped}", flush=True)
    need = list(dict.fromkeys([up2var[G] for _, res in resolved for G, _, _ in res if G in up2var])); exprdf = _lognorm_expr(data, need)[0] if need else pd.DataFrame(index=data.barcode)
    metric = {v: float(exprdf[v].mean()) for v in exprdf.columns}; rows = []; class_spans = {}
    for cname, res in resolved:
        if order_by_expression: res = sorted(res, key=lambda t: -metric.get(up2var.get(t[0], ""), 0.0))
        s = len(rows); rows += res
        if cname is not None and len(rows) > s: class_spans[cname] = (s, len(rows) - 1)
    if not rows: print(f"[{tag}] nothing to plot -> skip"); return None
    Zprof = {}; total_prof = {}; rmax = {}
    for G, kind, pl in rows:
        if kind == "Z":
            zz = _match_iso(pl, iso_series); gx = zz["iso"].values; cm = 0.0
            for lab, mem in ents:
                mm = [x for x in mem if x in zz.columns]; m = np.clip(smooth_profile(gx, zz[mm].sum(1).values)[1], 0, None) if mm else None; Zprof[(G, lab)] = m
                if m is not None: cm = max(cm, float(np.nanmax(m)))
            rmax[G] = cm or 1.0
        else: _, m, _ = smooth_profile(isod, exprdf[pl].values); m = np.clip(m, 0, None); total_prof[G] = m; rmax[G] = float(np.nanmax(m)) or 1.0
    stk = {}; summax = {}
    for G, kind, pl in rows:
        if kind != "Z": continue
        M = np.array([np.nan_to_num(Zprof[(G, lab)]) if Zprof[(G, lab)] is not None else np.zeros(80) for lab, _ in ents]); stk[G] = M; summax[G] = float(np.nanmax(M.sum(0))) or 1.0
    ezset = {G for G, kind, _ in rows if kind == "Z" and getattr(zsource, "is_ez", lambda g: False)(G)}
    NR = len(rows); NC2 = NC + 2; LB = 1.6 if class_spans else 0.0; FW = 1.15 * NC2 + 2.6 + LB; FH = 0.85 * NR + 1.9
    fig = plt.figure(figsize=(FW, FH)); row_axes = [None] * NR
    gs = fig.add_gridspec(NR + 1, NC2, height_ratios=[0.55] + [1] * NR, left=(2.6 + LB) / FW, right=1 - 0.75 / FW, top=1 - 1.5 / FH, bottom=0.7 / FH, wspace=0.14, hspace=0.5)
    for c in range(NC2):
        h = fig.add_subplot(gs[0, c]); h.axis("off")
        if c < 2: h.text(0.5, 0.5, ["stacked\nABS", "stacked\nFRAC"][c], ha="center", va="center", fontsize=6.5, fontweight="bold", color="#333")
        else:
            lab = ents[c - 2][0]; abtxt = f"abd {float(np.nanmax(ab[lab])):.2f}" if ab[lab] is not None else "n/a here"; h.text(0.5, 0.5, _wrap(lab, 12) + "\n" + abtxt, ha="center", va="center", fontsize=6, fontweight="bold", color=colmap[lab])
    def thin(a):
        for s in a.spines.values(): s.set_linewidth(0.4)
        a.tick_params(width=0.4, size=1.8)
    def peak(a, prof, ymax):
        if prof is None or float(np.nanmax(prof)) <= 0.05 * ymax: return
        a.axvline(X[int(np.nanargmax(prof))], color="k", ls=":", lw=0.5)
    _dn = {str(k).upper(): v for k, v in (display_names or {}).items()}
    def glabel(a, txt, ez=False):
        _g = txt[:-8] if txt.endswith(" (total)") else txt; txt = _dn.get(_g, _g) + (" (total)" if txt.endswith(" (total)") else "")
        a.set_ylabel(txt + (" $^{E[Z]}$" if ez else ""), fontsize=7, fontweight="bold", rotation=0, ha="right", va="center", color="#B44B3C" if ez else "black"); a.yaxis.set_label_coords(-0.62, 0.5)
    for r, (G, kind, pl) in enumerate(rows):
        xt = [0, 0.5, 1] if r == NR - 1 else []
        if kind == "Z":
            M = stk[G]; ym = summax[G]; cols = [colmap[l] for l, _ in ents]; a = fig.add_subplot(gs[r + 1, 0]); row_axes[r] = a
            a.stackplot(X, M, colors=cols, edgecolor="none"); a.set_xlim(0, 1); a.set_ylim(0, ym * 1.08); a.set_yticks([0, round(ym, 3)]); a.tick_params(axis="y", labelsize=5); peak(a, M.sum(0), ym); thin(a); glabel(a, G, ez=G in ezset); a.set_xticks(xt); a.tick_params(axis="x", labelsize=5)
            b = fig.add_subplot(gs[r + 1, 1]); b.stackplot(X, M / np.where(M.sum(0) == 0, 1, M.sum(0)), colors=cols, edgecolor="none"); b.set_xlim(0, 1); b.set_ylim(0, 1); b.set_yticks([]); b.set_xticks(xt); b.tick_params(axis="x", labelsize=5); thin(b)
            for j, (lab, _) in enumerate(ents):
                c = fig.add_subplot(gs[r + 1, j + 2]); m = Zprof[(G, lab)]
                if m is not None: c.plot(X, m, "-", color=colmap[lab], lw=0.7); peak(c, m, ym)
                c.set_xlim(0, 1); c.set_ylim(0, ym * 1.08); c.set_yticks([]); c.set_xticks(xt); c.tick_params(axis="x", labelsize=5); thin(c); c2 = c.twinx(); c2.patch.set_visible(False)
                if ab[lab] is not None:
                    c2.plot(X, ab[lab], "--", color="#666", lw=0.55)
                    if float(np.nanmax(ab[lab])) > 0: c2.axvline(abpk[lab], color=colmap[lab], ls="--", lw=0.6)
                elif m is None: c.text(0.5, 0.5, "n/a", transform=c.transAxes, ha="center", va="center", color="#bbb", fontsize=5)
                c2.set_ylim(0, amaxg * 1.08); c2.set_xticks([]); thin(c2)
                if j == NC - 1: c2.set_yticks([0, round(amaxg, 2)]); c2.tick_params(axis="y", labelsize=5, colors="#666")
                else: c2.set_yticks([])
        else:
            a = fig.add_subplot(gs[r + 1, 0]); row_axes[r] = a; a.plot(X, total_prof[G], "-", color="#333", lw=0.8); a.set_xlim(0, 1); a.set_ylim(0, rmax[G] * 1.08); a.set_yticks([0, round(rmax[G], 3)]); a.tick_params(axis="y", labelsize=5); peak(a, total_prof[G], rmax[G]); thin(a)
            glabel(a, G + " (total)"); a.set_xticks(xt); a.tick_params(axis="x", labelsize=5)
    if class_spans:
        bax = fig.add_axes([0, 0, 1, 1]); bax.set_xlim(0, 1); bax.set_ylim(0, 1); bax.axis("off"); bax.patch.set_alpha(0); fig.canvas.draw(); _r = fig.canvas.get_renderer(); _inv = fig.transFigure.inverted()
        _x0 = min(_inv.transform((a_.yaxis.label.get_window_extent(_r).x0, 0))[0] for a_ in row_axes if a_ is not None); p0 = row_axes[0].get_position(); xb = min(p0.x0 - 1.35 * p0.width, _x0 - 0.012)
        for cname, (r0, r1) in class_spans.items(): _class_brace(bax, row_axes[r1].get_position().y0, row_axes[r0].get_position().y1, xb, cname)
    fig.suptitle((title or tag) + "  -  gene (rows, grouped by class) x cell type (cols) over the depth axis (x: rank 0 -> 1);  first 2 cols = stacked composition (ABS, FRAC)\n"
                 "solid = cell-type-specific expression (LEFT y on the leftmost/stacked-ABS panel) + abundance (dashed grey, RIGHT y on the rightmost panel);  genes ordered by total expression within class;  '(total)' row = bulk expression (no Z)"
                 + ("\nRED gene name with $^{E[Z]}$ = this gene was NOT in the deconvolution gene set; its cell-type split is the analytic estimate E[Z|X,theta,phi], not sampled output" if ezset else ""), fontsize=8.5, y=1 - 0.22 / FH, va="top")
    overlap_qa(fig, tag)
    if pdf is not None: pdf.savefig(fig); plt.close(); print(f"  + page {title or tag} ({NR} genes x {NC} cell types + 2 stacked)", flush=True); return None
    os.makedirs(outdir, exist_ok=True); fn = f"{outdir}/{tag}_gene_celltype_matrix.png"; plt.savefig(fn, dpi=150); plt.savefig(fn[:-4] + ".pdf"); plt.show() if show else plt.close(); print("saved", fn, "+ .pdf"); return fn


@_quiet
def plot_stacked_compare(cases, gene_classes, groups=PRESET_SPLIT, columns=None, title="", tag="stacked_compare", outdir=".", pdf=None, show=False, display_names=None):
    """SIDE-BY-SIDE stacked composition across datasets: columns = for EACH case its [stacked ABSOLUTE, stacked FRACTION]; rows = genes in gene_classes order (class braces on the left).
    cases = list of dict(label=..., iso=Series (on data.barcode), zsource=CellTypeZ, data=SpatialData). Shared cell-type colours across all columns."""
    X = np.linspace(0, 1, 80); grouped = set(sum([list(m) for m in groups.values()], [])) if groups else set()
    if columns is None:
        un = set()
        for c in cases: un |= {t for t in c["data"].theta.columns if t not in grouped}
        columns = [t for t in _CANONICAL_CTS if t in un] + sorted(un - set(_CANONICAL_CTS))
    ents = [(g, list(m)) for g, m in (groups.items() if groups else [])] + [(t, [t]) for t in columns]; colmap = celltype_colmap([lab for lab, _ in ents]); prep = []
    for c in cases:
        data = c["data"]; iso = c["iso"]; iso_series = iso if isinstance(iso, pd.Series) else pd.Series(_iso_array(data, iso), index=data.barcode)
        prep.append(dict(c, iso_series=iso_series, isod=_iso_array(data, iso_series), up2var={str(g).upper(): g for g in data.genes}))
    kinds = {}; rows = []; dropped = []
    for cname, gl in gene_classes:
        for g in gl:
            G = str(g).upper()
            for ci, p in enumerate(prep):
                if (ci, G) in kinds: continue
                k = None
                zs = p.get("zsource")
                try:
                    if zs is None: raise FileNotFoundError("no zsource for this case")      # a case without Z -> labelled 'total' rows
                    k = ("Z", zs.get(G))
                except FileNotFoundError:                      # no Z file -> labelled 'total'; invalid Z data (ValueError) propagates
                    v = p["up2var"].get(G)
                    if v is not None: k = ("total", v)
                kinds[(ci, G)] = k
            if any(kinds[(ci, G)] is not None for ci in range(len(prep))): rows.append((cname, G))
            elif G not in dropped: dropped.append(G)
    if dropped: print(f"[{tag}] dropped (in no case): {dropped}", flush=True)
    if not rows: print(f"[{tag}] nothing to plot"); return None
    exprdfs = []
    for ci, p in enumerate(prep):
        need = list(dict.fromkeys([k[1] for (cj, G), k in kinds.items() if cj == ci and k and k[0] == "total"])); exprdfs.append(_lognorm_expr(p["data"], need)[0] if need else pd.DataFrame(index=p["data"].barcode))
    Mstk = {}; tot = {}
    for ci, p in enumerate(prep):
        for _, G in rows:
            k = kinds[(ci, G)]
            if k is None or (ci, G) in Mstk or (ci, G) in tot: continue
            if k[0] == "Z":
                zz = _match_iso(k[1], p["iso_series"]); gx = zz["iso"].values; M = []
                for lab, mem in ents:
                    mm = [x for x in mem if x in zz.columns]; M.append(np.clip(np.nan_to_num(smooth_profile(gx, zz[mm].sum(1).values)[1]), 0, None) if mm else np.zeros(80))
                Mstk[(ci, G)] = np.array(M)
            else: _, m, _ = smooth_profile(p["isod"], exprdfs[ci][k[1]].values); tot[(ci, G)] = np.clip(np.nan_to_num(m), 0, None)
    NR = len(rows); NCASE = len(prep); NCOL = 2 * NCASE
    ezk = {(ci, G): bool(kinds.get((ci, G)) and kinds[(ci, G)][0] == "Z" and getattr(p_.get("zsource"), "is_ez", lambda g: False)(G)) for ci, p_ in enumerate(prep) for _, G in rows}
    class_spans = {}; cur = None; s = 0
    for r, (cname, _) in enumerate(rows):
        if cname != cur: cur = cname; s = r
        if cname is not None: class_spans[cname] = (class_spans.get(cname, (s, r))[0], r)
    LB = 1.6 if class_spans else 0.0; FW = 1.5 * NCOL + 2.6 + LB; FH = 0.85 * NR + 2.3; fig = plt.figure(figsize=(FW, FH)); row_axes = [None] * NR
    gs = fig.add_gridspec(NR + 1, NCOL, height_ratios=[0.7] + [1] * NR, left=(2.6 + LB) / FW, right=1 - 0.4 / FW, top=1 - 2.0 / FH, bottom=0.7 / FH, wspace=0.28, hspace=0.5)
    for ci, p in enumerate(prep):
        hs = fig.add_subplot(gs[0, 2 * ci:2 * ci + 2]); hs.axis("off"); hs.text(0.5, 0.72, p["label"], ha="center", va="center", fontsize=7.5, fontweight="bold")
        for j, sub in enumerate(["stacked ABSOLUTE", "stacked FRACTION"]): h = fig.add_subplot(gs[0, 2 * ci + j]); h.axis("off"); h.text(0.5, 0.15, sub, ha="center", va="center", fontsize=6)
    def thin(a):
        for sp in a.spines.values(): sp.set_linewidth(0.4)
        a.tick_params(width=0.4, size=1.8)
    for r, (cname, G) in enumerate(rows):
        xt = [0, 0.5, 1] if r == NR - 1 else []
        for ci in range(NCASE):
            aA = fig.add_subplot(gs[r + 1, 2 * ci]); aF = fig.add_subplot(gs[r + 1, 2 * ci + 1])
            if ci == 0:
                row_axes[r] = aA; _any_ez = any(ezk.get((c_, G), False) for c_ in range(NCASE))
                aA.set_ylabel({str(k_).upper(): v_ for k_, v_ in (display_names or {}).items()}.get(G, G) + (" $^{E[Z]}$" if _any_ez else ""), fontsize=7, fontweight="bold", rotation=0, ha="right", va="center", color="#B44B3C" if _any_ez else "black"); aA.yaxis.set_label_coords(-0.55, 0.5)
            k = kinds[(ci, G)]
            for a in (aA, aF): a.set_xlim(0, 1); a.set_xticks(xt); a.tick_params(axis="x", labelsize=5); a.set_yticks([]); thin(a)
            if k is None:
                for a in (aA, aF): a.text(0.5, 0.5, "n/a", transform=a.transAxes, ha="center", va="center", color="#bbb", fontsize=5)
                continue
            if k[0] == "Z":
                M = Mstk[(ci, G)]; ym = float(np.nanmax(M.sum(0))) or 1.0; cols = [colmap[l] for l, _ in ents]; aA.stackplot(X, M, colors=cols, edgecolor="none"); aA.set_ylim(0, ym * 1.08); aA.set_yticks([0, round(ym, 3)]); aA.tick_params(axis="y", labelsize=4.5)
                aA.axvline(X[int(np.nanargmax(M.sum(0)))], color="k", ls=":", lw=0.5); T = M.sum(0); aF.stackplot(X, M / np.where(T == 0, 1, T), colors=cols, edgecolor="none"); aF.set_ylim(0, 1)
                if ezk.get((ci, G), False): aA.text(0.97, 0.84, "E[Z]", transform=aA.transAxes, ha="right", fontsize=4.8, color="#B44B3C", fontweight="bold")
            else:
                m = tot[(ci, G)]; ym = float(np.nanmax(m)) or 1.0; aA.plot(X, m, "-", color="#333", lw=0.8); aA.set_ylim(0, ym * 1.08); aA.set_yticks([0, round(ym, 3)]); aA.tick_params(axis="y", labelsize=4.5)
                if ym > 0: aA.axvline(X[int(np.nanargmax(m))], color="k", ls=":", lw=0.5)
                aA.text(0.97, 0.86, "total", transform=aA.transAxes, ha="right", fontsize=4.5, color="#888"); aF.text(0.5, 0.5, "total only\n(no Z)", transform=aF.transAxes, ha="center", va="center", color="#bbb", fontsize=5)
    if class_spans:
        bax = fig.add_axes([0, 0, 1, 1]); bax.set_xlim(0, 1); bax.set_ylim(0, 1); bax.axis("off"); bax.patch.set_alpha(0); fig.canvas.draw(); _r = fig.canvas.get_renderer(); _inv = fig.transFigure.inverted()
        _x0 = min(_inv.transform((a_.yaxis.label.get_window_extent(_r).x0, 0))[0] for a_ in row_axes if a_ is not None); p0 = row_axes[0].get_position(); xb = min(p0.x0 - 1.15 * p0.width, _x0 - 0.012)
        for cname, (r0, r1) in class_spans.items(): _class_brace(bax, row_axes[r1].get_position().y0, row_axes[r0].get_position().y1, xb, cname)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=colmap[lab]) for lab, _ in ents], [lab for lab, _ in ents], loc="upper center", bbox_to_anchor=(0.55, 1 - (0.98 if any(ezk.values()) else 0.62) / FH), ncol=min(7, len(ents)), fontsize=6, frameon=False, handlelength=1.1, handleheight=1.0, columnspacing=1.0, labelspacing=0.3)
    fig.suptitle((title or tag) + "  -  stacked cell-type composition of expression over the depth axis (x: rank 0 -> 1)\nper dataset: ABSOLUTE (left y = summed expression) + FRACTION (0-1); shared gene order & shared cell-type colours; dotted = expression peak"
                 + ("\nRED gene name with $^{E[Z]}$ = NOT in the deconvolution gene set in at least one dataset;\nthe red 'E[Z]' tag inside a panel marks WHICH dataset's split is the analytic estimate E[Z|X,theta,phi]" if any(ezk.values()) else ""), fontsize=8.5, y=1 - 0.12 / FH, va="top")
    overlap_qa(fig, tag)
    if pdf is not None: pdf.savefig(fig); plt.close(); print(f"  + page {title or tag} ({NR} genes x {NCASE} cases)", flush=True); return None
    os.makedirs(outdir, exist_ok=True); fn = f"{outdir}/{tag}.png"; plt.savefig(fn, dpi=150); plt.savefig(fn[:-4] + ".pdf"); plt.show() if show else plt.close(); print("saved", fn, "+ .pdf"); return fn


# --------------------------------------------------- 5. the axis on the tissue (0.2.3) ----
def _spatial_frame(data):
    from .data import SpatialData
    if isinstance(data, SpatialData): return pd.DataFrame(dict(barcode=data.barcode, slide=data.slide, x=data.xy[:, 0], y=data.xy[:, 1]))
    if isinstance(data, pd.DataFrame) and {"barcode", "slide", "x", "y"} <= set(data.columns): return data[["barcode", "slide", "x", "y"]].copy()
    raise TypeError("plot_spatial needs a SpatialData or a DataFrame with columns barcode, slide, x, y (e.g. run.coords)")


def _notebook_figure(**kw):
    """A matplotlib Figure that is not managed by pyplot (no duplicate display, no figure left open) and renders itself as PNG when it is a notebook cell's value."""
    import io
    from matplotlib.figure import Figure
    class NotebookFigure(Figure):
        def _repr_png_(self):
            b = io.BytesIO(); self.savefig(b, format="png", dpi=110, bbox_inches="tight"); return b.getvalue()
    return NotebookFigure(**kw)


def plot_spatial(data, iso, slides=None, ncol=4, s=6.0, cmap="viridis", vmin=None, vmax=None, invert_y=True, um_per_px=None, axis_label=AXIS_LABEL, title=None, panel_size=4.0, path=None, dpi=160):
    """The depth axis on the tissue: one panel per slide at the RAW spot coordinates, the SAME length scale in every panel (a smaller tissue stays smaller; nothing is rescaled
    to fill its panel), one colour scale for all panels.

    data: a SpatialData, or a DataFrame with columns barcode, slide, x, y (e.g. run.coords - so a reloaded run needs no raw counts).
    iso: a pandas Series indexed by barcode (run.isodepth, out.isodepth of run.orient_output, ...), matched by barcode; it must cover every plotted spot exactly once
         (duplicate, missing or non-finite values raise). An array is accepted only in the row order of `data`. Values are coloured as given (no re-ranking).
    slides: subset / order of slides (default: all, in data order). vmin / vmax: colour limits (default: min / max over ALL plotted spots).
    invert_y: True for image pixel coordinates (row 0 at the top), as written by Space Ranger. um_per_px: microns per coordinate unit, one number or {slide: number}; without it
         the axes are in the input coordinate units, which must then be the same physical unit on every slide for the panels to be comparable.
    Returns a matplotlib Figure (displayed when it is the last value of a notebook cell); path= also writes it (png / pdf / svg by extension). Nothing in `data` or `iso` is changed."""
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    df = _spatial_frame(data); df["barcode"] = df["barcode"].astype(str); df["slide"] = df["slide"].astype(str)
    if df["barcode"].duplicated().any(): raise ValueError("plot_spatial: duplicate barcodes in the coordinates")
    if isinstance(iso, pd.Series):
        if iso.index.has_duplicates: raise ValueError(f"plot_spatial: duplicate barcodes in the axis, e.g. {list(iso.index[iso.index.duplicated()].unique()[:3])}")
        v = iso.reindex(pd.Index(df["barcode"])).to_numpy(dtype=float)
        miss = df["barcode"][np.isnan(v)].tolist()
        if miss: raise ValueError(f"plot_spatial: {len(miss)} spot(s) have no axis value (e.g. {miss[:3]}); pass the axis of the same run / data")
    else:
        v = np.asarray(iso, dtype=float).reshape(-1)
        if len(v) != len(df): raise ValueError(f"plot_spatial: the axis has {len(v)} values for {len(df)} spots; pass a barcode-indexed pandas Series")
    df["value"] = v
    allsl = list(dict.fromkeys(df["slide"])); slides = allsl if slides is None else [str(x) for x in slides]
    bad = [x for x in slides if x not in allsl]
    if bad: raise ValueError(f"plot_spatial: unknown slide(s) {bad}; available {allsl}")
    df = df[df["slide"].isin(slides)].copy()
    if not np.isfinite(df[["x", "y", "value"]].to_numpy(float)).all(): raise ValueError("plot_spatial: non-finite coordinates or axis values (a run built from a FinalInput without xy has no raw coordinates)")
    if um_per_px is not None:
        f = {sl: float(um_per_px[sl] if isinstance(um_per_px, dict) else um_per_px) for sl in slides}; df["x"] = df["x"] * df["slide"].map(f); df["y"] = df["y"] * df["slide"].map(f); unit = "µm"
    else: unit = "input units"
    ext = {sl: (g["x"].min(), g["x"].max(), g["y"].min(), g["y"].max()) for sl, g in df.groupby("slide", sort=False)}
    wx = max(e[1] - e[0] for e in ext.values()) or 1.0; wy = max(e[3] - e[2] for e in ext.values()) or 1.0; pad = 0.04 * max(wx, wy); wx += 2 * pad; wy += 2 * pad
    ncol = max(1, min(int(ncol), len(slides))); nrow = int(np.ceil(len(slides) / ncol)); pw = panel_size * wx / max(wx, wy); ph = panel_size * wy / max(wx, wy)
    norm = Normalize(vmin=float(df["value"].min()) if vmin is None else vmin, vmax=float(df["value"].max()) if vmax is None else vmax)
    fig = _notebook_figure(figsize=(ncol * pw + 1.2, nrow * ph + 0.9), layout="constrained"); axs = np.atleast_1d(fig.subplots(nrow, ncol, squeeze=False)).ravel()
    for a, sl in zip(axs, slides):
        g = df[df["slide"] == sl]; x0, x1, y0, y1 = ext[sl]; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        a.scatter(g["x"], g["y"], c=g["value"], s=s, cmap=cmap, norm=norm, linewidths=0, rasterized=len(g) > 20000)
        a.set_xlim(cx - wx / 2, cx + wx / 2); a.set_ylim((cy + wy / 2, cy - wy / 2) if invert_y else (cy - wy / 2, cy + wy / 2)); a.set_aspect("equal")
        a.set_title(f"{sl}  ({len(g)} spots)", fontsize=9); a.tick_params(labelsize=7); a.set_xlabel(f"x ({unit})", fontsize=8); a.set_ylabel(f"y ({unit})", fontsize=8)
    for a in axs[len(slides):]: a.set_visible(False)
    fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=list(axs[:len(slides)]), label=axis_label, shrink=0.8)
    if title: fig.suptitle(title, fontsize=11)
    if path is not None:
        path = os.fspath(path); d = os.path.dirname(path)
        if d: os.makedirs(d, exist_ok=True)
        fig.savefig(path, dpi=dpi, bbox_inches="tight"); print("saved", path)
    return fig

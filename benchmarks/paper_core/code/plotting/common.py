"""Shared definitions of the paper benchmark bundle: public method names, colours, markers, cohort facts and small helpers.
All paths are resolved relative to this file (bundle root = two levels up); nothing depends on the machine the bundle was built on."""
import os, sys, json, hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "paper_bundle", "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 9, "axes.linewidth": 0.7, "pdf.compression": 6, "path.simplify": False})
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"; PLOT = DATA / "plot_tables"; INPUTS = DATA / "benchmark_inputs"; RESULTS = DATA / "results"; FIGS = ROOT / "figures"; DOCS = ROOT / "docs"
# ---------------------------------------------------------------- public method registry (legacy internal identifiers are provenance only and never appear in figures or the note)
REGISTRY = [
    # legacy_id, public_id, display label, two-line label, colour, marker, marker size (pt), figure-1 id, family
    ("S1", "cospacefold_default", "CoSpaceFold default", "CoSpaceFold default", "#b2182b", "o", 7.0, 1, "CoSpaceFold"),
    ("S1_tuned", "cospacefold_auto", "CoSpaceFold auto", "CoSpaceFold auto", "#e08214", "^", 7.4, 2, "CoSpaceFold"),
    ("VG_official_official_20_20", "vanilla_gaston_default", "Vanilla GASTON, default", "Vanilla GASTON,\ndefault", "#2166ac", "s", 6.6, 3, "Vanilla GASTON"),
    ("VG_official_w64", "vanilla_gaston_cospacefold_default_structure", "Vanilla GASTON, CoSpaceFold-default structure", "Vanilla GASTON,\nCoSpaceFold-default structure", "#4393c3", "D", 6.2, 4, "Vanilla GASTON"),
    ("VG_official_S1tuned_structure", "vanilla_gaston_cospacefold_auto_structure", "Vanilla GASTON, CoSpaceFold-auto structure", "Vanilla GASTON,\nCoSpaceFold-auto structure", "#92c5de", "p", 7.6, 5, "Vanilla GASTON"),
    ("VG_official_w512", "vanilla_gaston_oversized_512x3", "Vanilla GASTON, oversized [512,512,512]", "Vanilla GASTON,\noversized [512,512,512]", "#053061", "h", 7.4, 6, "Vanilla GASTON"),
    ("MG_authorC", "multi_gaston_author_input", "Multi-GASTON, author input", "Multi-GASTON,\nauthor input", "#1b7837", "v", 7.4, 7, "Multi-GASTON"),
    ("SpaceFold_theta_default", "spacefold_default", "SpaceFold default", "SpaceFold default", "#762a83", "*", 10.0, 8, "SpaceFold"),
    ("SD_nowarmup_fixed", "cospacefold_nowarmup_default_structure", "CoSpaceFold without warm-up (default structure)", "CoSpaceFold without warm-up\n(default structure)", "#7f7f7f", "o", 7.0, None, "CoSpaceFold control"),
    ("SD_nowarmup_matched_S1tuned", "cospacefold_nowarmup_auto_structure", "CoSpaceFold without warm-up (auto-matched structure)", "CoSpaceFold without warm-up\n(auto-matched structure)", "#b0b0b0", "o", 7.0, None, "CoSpaceFold control"),
    ("gene", "cospacefold_default_gene_only", "Gene features only", "Gene features only", "#2166ac", "o", 7.0, None, "CoSpaceFold default, feature ablation"),
    ("frac", "cospacefold_default_fraction_only", "Cell-type fractions only", "Cell-type fractions only", "#e08214", "o", 7.0, None, "CoSpaceFold default, feature ablation"),
    ("combined", "cospacefold_default_combined", "Combined features (CoSpaceFold default)", "Combined features\n(CoSpaceFold default)", "#762a83", "o", 7.0, None, "CoSpaceFold default, feature ablation"),
]
LEGACY2PUBLIC = {r[0]: r[1] for r in REGISTRY}; PUBLIC2LEGACY = {r[1]: r[0] for r in REGISTRY}
LABEL = {r[1]: r[2] for r in REGISTRY}; LABEL2 = {r[1]: r[3] for r in REGISTRY}; COLOUR = {r[1]: r[4] for r in REGISTRY}; MARKER = {r[1]: r[5] for r in REGISTRY}; MSIZE = {r[1]: r[6] for r in REGISTRY}; FIG1_ID = {r[1]: r[7] for r in REGISTRY}; FAMILY = {r[1]: r[8] for r in REGISTRY}
LABEL3 = dict(LABEL2); LABEL3.update({"vanilla_gaston_cospacefold_default_structure": "Vanilla GASTON,\nCoSpaceFold-default\nstructure", "vanilla_gaston_cospacefold_auto_structure": "Vanilla GASTON,\nCoSpaceFold-auto\nstructure", "vanilla_gaston_oversized_512x3": "Vanilla GASTON,\noversized\n[512,512,512]"})   # three-line wraps for the narrow row-label column of Figures 2 / 3
MAIN8 = [r[1] for r in REGISTRY if r[7] is not None]
CONTROLS = ["cospacefold_nowarmup_default_structure", "cospacefold_nowarmup_auto_structure"]
WARMUP_ROWS = ["cospacefold_default", "cospacefold_auto", "cospacefold_nowarmup_default_structure", "cospacefold_nowarmup_auto_structure", "vanilla_gaston_default", "vanilla_gaston_cospacefold_default_structure", "vanilla_gaston_cospacefold_auto_structure", "vanilla_gaston_oversized_512x3", "multi_gaston_author_input", "spacefold_default"]
WARMUP_ROW_ID = {"cospacefold_default": "1", "cospacefold_auto": "2", "cospacefold_nowarmup_default_structure": "1-", "cospacefold_nowarmup_auto_structure": "2-", "vanilla_gaston_default": "3", "vanilla_gaston_cospacefold_default_structure": "4", "vanilla_gaston_cospacefold_auto_structure": "5", "vanilla_gaston_oversized_512x3": "6", "multi_gaston_author_input": "7", "spacefold_default": "8"}
ABLATION_ARMS = ["cospacefold_default_gene_only", "cospacefold_default_fraction_only", "cospacefold_default_combined"]
SFM = "spacefold_default"
# ---------------------------------------------------------------- cohorts
AB, CD, SI = "skin_A1B1_6unit", "skin_C1D1", "SI_C1D1"
COHORT = {AB: dict(name="Skin A1+B1", short="skin A1+B1", n_units=6, n_spots=1392, n_krt14_valid=1257, n_unit_pairs=15, slides=["A1", "B1"], units=["A1_1", "A1_2", "A1_3", "A1_4", "B1_1", "B1_2"]),
          CD: dict(name="Skin C1+D1", short="skin C1+D1", n_units=9, n_spots=3888, n_krt14_valid=3550, n_unit_pairs=36, slides=["C1", "D1"], units=["C1_1", "C1_2", "C1_3", "C1_4", "C1_5", "D1_1", "D1_2", "D1_3", "D1_4"]),
          SI: dict(name="Small intestine C1+D1", short="small intestine C1+D1", n_units=12, n_spots=4269, n_krt14_valid=None, n_unit_pairs=66, slides=["C1", "D1"], units=[f"C1_{i}" for i in range(1, 7)] + [f"D1_{i}" for i in range(1, 7)])}
def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""): h.update(ch)
    return h.hexdigest()
def read_csv(p, **kw):
    import pandas as pd
    return pd.read_csv(p, float_precision="round_trip", low_memory=False, **kw)
def pdf_info(path):
    b = open(path, "rb").read(); return dict(n_pages=b.count(b"/Type /Page") - b.count(b"/Type /Pages"), truetype_embedded=bool(b"/FontFile2" in b), n_image_xobjects=b.count(b"/Subtype /Image") + b.count(b"/Subtype/Image"), bytes=len(b))
# ---------------------------------------------------------------- US Letter edition: page geometry, page header, per-page audit, saving
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); import figure_layout as FL   # the single figure-page mapping (code/figure_layout.py)
PAGE_W, PAGE_H = 8.5, 11.0                                   # portrait US Letter, inches (612 x 792 pt); every figure and legend page
CONTENT = dict(left=0.45, right=8.05, bottom=0.62, top=10.36) # drawing area; outside it: >= 0.45 in side margins, a top band (10.36-11 in) and a bottom band (0-0.62 in) kept blank for the note's header / footer
MIN_FONT_PT = 8.0                                            # smallest font size allowed on any figure page (checked per page)
def fx(x): return x / PAGE_W
def fy(y): return y / PAGE_H
def letter_figure():
    import matplotlib.pyplot as plt
    return plt.figure(figsize=(PAGE_W, PAGE_H), dpi=100)
def page_header(fig, number, title, name, k):
    """Figure number + title on every figure page, and 'Page k of n: <content>' on multi-page figures; returns the y (inches) below the header."""
    n = FL.n_pages(name); top = CONTENT["top"]; full = f"Figure {number} | {title}"; width = CONTENT["right"] - CONTENT["left"]
    t = fig.text(fx(CONTENT["left"]), fy(top), full, fontsize=11.5, fontweight="bold", ha="left", va="top"); fig.canvas.draw(); w = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi; extra = 0.0
    if w > width:   # wrap a long title onto two lines (never shrink the font)
        import textwrap
        cut = max(20, int(len(full) * width / w) - 2); t.set_text("\n".join(textwrap.wrap(full, cut))); extra = 0.21
    if n > 1: fig.text(fx(CONTENT["left"]), fy(top - 0.27 - extra), f"Page {k} of {n}: {FL.page_desc(name, k)}", fontsize=9, ha="left", va="top", color="#333333"); return top - 0.52 - extra
    return top - 0.32 - extra
def vector_colorbar(fig, rect, cmap, norm, vmin, vmax, orientation="vertical", label=None, ticks=None, fontsize=8.0, nseg=128):
    """Colourbar drawn as vector rectangles (no raster image)."""
    import matplotlib
    cax = fig.add_axes(rect); edges = np.linspace(vmin, vmax, nseg + 1)
    for j in range(nseg):
        c = cmap(norm(0.5 * (edges[j] + edges[j + 1])))
        if orientation == "vertical": cax.add_patch(matplotlib.patches.Rectangle((0, edges[j]), 1, edges[j + 1] - edges[j], facecolor=c, edgecolor="none", linewidth=0))
        else: cax.add_patch(matplotlib.patches.Rectangle((edges[j], 0), edges[j + 1] - edges[j], 1, facecolor=c, edgecolor="none", linewidth=0))
    if orientation == "vertical":
        cax.set_xlim(0, 1); cax.set_ylim(vmin, vmax); cax.set_xticks([]); cax.yaxis.tick_right(); cax.yaxis.set_label_position("right")
        if ticks is not None: cax.set_yticks(ticks)
        if label: cax.set_ylabel(label, fontsize=fontsize)
    else:
        cax.set_ylim(0, 1); cax.set_xlim(vmin, vmax); cax.set_yticks([])
        if ticks is not None: cax.set_xticks(ticks)
        if label: cax.set_xlabel(label, fontsize=fontsize)
    cax.tick_params(labelsize=fontsize, length=2)
    for sp in cax.spines.values(): sp.set_linewidth(0.5)
    return cax
def audit_page(fig, page):
    """Per-page layout audit: page size, bounding box of everything drawn (must lie inside CONTENT, i.e. outside the blank header / footer bands and side margins), smallest font size,
    overlapping text boxes (axis-aligned rendered extents of every visible non-empty text, intersection > 1 pt^2)."""
    import matplotlib
    fig.canvas.draw(); r = fig.canvas.get_renderer(); k = 72.0 / fig.dpi
    # drawn extent from the rendered pixels (exact for every artist type, incl. 3D axes): any pixel darker than near-white counts as content
    buf = np.asarray(fig.canvas.buffer_rgba()); ink = (buf[..., :3] < 250).any(axis=2); ys, xs = np.nonzero(ink); dpi = fig.dpi
    bb = matplotlib.transforms.Bbox.from_extents(xs.min() / dpi, PAGE_H - (ys.max() + 1) / dpi, (xs.max() + 1) / dpi, PAGE_H - ys.min() / dpi)
    # tick labels of ticks outside an axis' view interval are kept (visible, stale position) but never drawn: exclude them
    undrawn = set()
    for ax in fig.axes:
        axes_list = [ax.xaxis, ax.yaxis] + ([ax.zaxis] if hasattr(ax, "zaxis") else [])
        for a in axes_list:
            lo, hi = sorted(a.get_view_interval()); tol = 1e-9 * max(1.0, abs(hi - lo))
            for tk in a.get_major_ticks() + a.get_minor_ticks():
                if not (lo - tol <= tk.get_loc() <= hi + tol) or not tk.get_visible(): undrawn.update([id(tk.label1), id(tk.label2)])
    texts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip() and t.get_figure() is fig and id(t) not in undrawn]
    ext = []; arrows = []
    for t in texts:
        try: e = matplotlib.text.Text.get_window_extent(t, r)      # the text itself (for an Annotation the leader arrow is checked separately below)
        except Exception: continue
        if isinstance(t, matplotlib.text.Annotation) and getattr(t, "arrow_patch", None) is not None and t.arrow_patch.get_visible():
            try: v = t.arrow_patch.get_path().vertices; arrows.append((t, [tuple(p) for p in v]))
            except Exception: pass
        if not (e.width > 0 and e.height > 0): continue
        th = float(t.get_rotation()) % 360.0
        if min(th % 90.0, 90.0 - th % 90.0) < 1e-6: poly = np.array([[e.x0, e.y0], [e.x1, e.y0], [e.x1, e.y1], [e.x0, e.y1]])   # axis-aligned text: the extent is exact
        else:   # rotated text: oriented rectangle = unrotated size, rotated about the centre of the rotated extent (rigid rotation keeps the centre)
            t.set_rotation(0.0); e0 = t.get_window_extent(r); t.set_rotation(th); cx, cy = 0.5 * (e.x0 + e.x1), 0.5 * (e.y0 + e.y1); c, s = np.cos(np.deg2rad(th)), np.sin(np.deg2rad(th))
            poly = np.array([[cx + c * dx - s * dy, cy + s * dx + c * dy] for dx, dy in ((-e0.width / 2, -e0.height / 2), (e0.width / 2, -e0.height / 2), (e0.width / 2, e0.height / 2), (-e0.width / 2, e0.height / 2))])
        ext.append((t, e, poly))
    def clip_area(P, Q):
        """area of the intersection of two convex polygons (Sutherland-Hodgman), counter-clockwise vertices"""
        def inside(p, a, b): return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0
        def inter(p1, p2, a, b):
            d1 = p2 - p1; d2 = b - a; den = d1[0] * d2[1] - d1[1] * d2[0]
            if abs(den) < 1e-12: return p2
            u = ((a[0] - p1[0]) * d2[1] - (a[1] - p1[1]) * d2[0]) / den; return p1 + u * d1
        out = [np.asarray(p, float) for p in P]
        for i in range(len(Q)):
            a, b = np.asarray(Q[i], float), np.asarray(Q[(i + 1) % len(Q)], float); inp = out; out = []
            if not inp: break
            s_ = inp[-1]
            for e_ in inp:
                if inside(e_, a, b):
                    if not inside(s_, a, b): out.append(inter(s_, e_, a, b))
                    out.append(e_)
                elif inside(s_, a, b): out.append(inter(s_, e_, a, b))
                s_ = e_
        if len(out) < 3: return 0.0
        x = np.array([p[0] for p in out]); y = np.array([p[1] for p in out]); return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    ov = []
    for i in range(len(ext)):
        for j in range(i + 1, len(ext)):
            a, b = ext[i][1], ext[j][1]
            if min(a.x1, b.x1) <= max(a.x0, b.x0) or min(a.y1, b.y1) <= max(a.y0, b.y0): continue
            area = clip_area(ext[i][2], ext[j][2]) * k * k
            if area > 1.0: ov.append(dict(a=ext[i][0].get_text()[:40], b=ext[j][0].get_text()[:40], area_pt2=round(area, 1), at_in_from_bottom_left=[round(float((a.x0 + a.x1) / 2 / fig.dpi), 2), round(float((a.y0 + a.y1) / 2 / fig.dpi), 2)]))
    # leader arrows crossing another text (a leader may of course touch its own label)
    def seg_box(p0, p1, e, pad=0.5):
        x0, y0, x1, y1 = e.x0 + pad, e.y0 + pad, e.x1 - pad, e.y1 - pad; dx, dy = p1[0] - p0[0], p1[1] - p0[1]; t0, t1 = 0.0, 1.0
        for p, q in ((-dx, p0[0] - x0), (dx, x1 - p0[0]), (-dy, p0[1] - y0), (dy, y1 - p0[1])):
            if abs(p) < 1e-12:
                if q < 0: return False
            else:
                tt = q / p
                if p < 0: t0 = max(t0, tt)
                else: t1 = min(t1, tt)
                if t0 > t1: return False
        return True
    for t, v in arrows:
        for u, e, _ in ext:
            if u is t: continue
            if any(seg_box(v[i], v[i + 1], e) for i in range(len(v) - 1)): ov.append(dict(a="leader of " + t.get_text()[:20], b=u.get_text()[:40], area_pt2=None, at_in_from_bottom_left=[round(float((e.x0 + e.x1) / 2 / fig.dpi), 2), round(float((e.y0 + e.y1) / 2 / fig.dpi), 2)]))
    small = sorted(set((t.get_text()[:40], round(t.get_fontsize(), 2)) for t, *_ in ext if t.get_fontsize() < MIN_FONT_PT - 1e-9))
    inside = bool(bb.x0 >= CONTENT["left"] - 0.02 and bb.x1 <= CONTENT["right"] + 0.02 and bb.y0 >= CONTENT["bottom"] - 0.02 and bb.y1 <= CONTENT["top"] + 0.02)
    return dict(page=page, size_in=[float(v) for v in fig.get_size_inches()], content_bbox_in=[round(float(v), 3) for v in (bb.x0, bb.y0, bb.x1, bb.y1)], inside_content_area=inside,
                min_font_pt=round(min(t.get_fontsize() for t, *_ in ext), 2) if ext else None, n_texts=len(ext), small_texts=small, n_text_overlaps=len(ov), text_overlaps=ov[:30])
def legend_page(text_paragraphs, wrap=92, fontsize=10.0):
    """One Letter legend page (bold title paragraph + wrapped paragraphs) inside the content area."""
    import textwrap
    fig = letter_figure(); y = CONTENT["top"] - 0.05; lh = fontsize * 1.38 / 72.0
    for kk, para in enumerate(text_paragraphs):
        for line in textwrap.wrap(para, wrap): fig.text(fx(CONTENT["left"] + 0.05), fy(y), line, fontsize=fontsize, fontweight=("bold" if kk == 0 else "normal"), ha="left", va="top"); y -= lh
        y -= 0.12
    assert y > CONTENT["bottom"], "legend does not fit on one Letter page"
    return fig
def save_figure(name, pages, legend_paragraphs, spec, png_dpi=200):
    """Write figures/<name>.pdf (the figure pages + one legend page, all Letter), figures/<name>_pNN.png / .svg for every figure page, figures/<name>_legend.txt and
    figures/data/<name>__spec.json (spec + per-page layout audit). Asserts the page count declared in code/figure_layout.py and the Letter page size."""
    from matplotlib.backends.backend_pdf import PdfPages
    import matplotlib.pyplot as plt
    assert len(pages) == FL.n_pages(name), f"{name}: {len(pages)} pages produced, {FL.n_pages(name)} declared in figure_layout.py"
    audits = []
    for k, f in enumerate(pages):
        assert tuple(round(float(v), 6) for v in f.get_size_inches()) == (PAGE_W, PAGE_H), f"{name} page {k + 1} is not portrait US Letter"; audits.append(audit_page(f, k + 1))
    leg = legend_page(legend_paragraphs); audits.append(dict(audit_page(leg, len(pages) + 1), legend_page=True))
    with PdfPages(FIGS / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None}) as pdf:
        for k, f in enumerate(pages):
            f.savefig(FIGS / f"{name}_p{k + 1:02d}.png", dpi=png_dpi); f.savefig(FIGS / f"{name}_p{k + 1:02d}.svg", metadata={"Date": None}); pdf.savefig(f)
        pdf.savefig(leg)
    for f in pages + [leg]: plt.close(f)
    open(FIGS / f"{name}_legend.txt", "w", encoding="utf-8").write("\n\n".join(legend_paragraphs) + "\n")
    spec = dict(spec, figure=name, page_size_in=[PAGE_W, PAGE_H], content_area_in=CONTENT, n_figure_pages=len(pages), n_pdf_pages=len(pages) + 1, page_layout=FL.pages(name), layout_audit=audits)
    json.dump(spec, open(FIGS / "data" / f"{name}__spec.json", "w"), indent=1, default=str)
    bad = [a for a in audits if not a["inside_content_area"] or a["small_texts"] or a["n_text_overlaps"]]
    print(name, "pages", len(pages), "| audit:", "clean" if not bad else [(a["page"], a["content_bbox_in"], a["small_texts"][:3], a["text_overlaps"][:3]) for a in bad])
    return audits
def spot_marker_s(xy_list, scale_in_per_px, fill=0.9):
    """Marker area (pt^2) so that neighbouring spots nearly touch at the drawn magnification: (fill x median nearest-neighbour spot distance in points)^2 over all given slides."""
    from scipy.spatial import cKDTree
    d = np.concatenate([cKDTree(xy).query(xy, k=2)[0][:, 1] for xy in xy_list]); pitch_pt = float(np.median(d)) * scale_in_per_px * 72.0; return float((fill * pitch_pt) ** 2), pitch_pt
def no_legacy_names(text):
    """True when a public text contains none of the legacy public-facing names."""
    import re
    bad = [r"\bS1\b", r"SkinDepth", r"CoSpaceFold tuned", r"S1 tuned", r"S1-tuned", r"S1_tuned"]
    return not any(re.search(p, text) for p in bad)

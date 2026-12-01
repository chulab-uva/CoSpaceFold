"""cospacefold 0.2.3: figure helpers. Barcode keys of cell-type-specific Z files, the spatial map, the explicit axis of the run's figure methods, no global warning filter.
Synthetic data only (cospacefold.example); no network is trained (a finished run is written to disk directly and reloaded with load_run)."""
import os, sys, io, shutil, tempfile, unittest, warnings, importlib, contextlib
from unittest import mock
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib; matplotlib.use("Agg")
import cospacefold as cf
from cospacefold import plotting as P, _util as U


def fake_run(tmp, data, iso):
    """A finished default run written to disk without training (the result-file layout of pipeline._stage_final), reloaded with load_run and attached to `data`."""
    wd = os.path.join(tmp, "wd"); rdir = os.path.join(wd, "results", "default__e6-6__d3"); os.makedirs(rdir); N = data.n_spots; bc = data.barcode; units = data.units
    raw = np.asarray(iso, float) * 2 - 1
    np.savez_compressed(os.path.join(rdir, "axis.npz"), bc=bc, unit=data.unit, slide=data.slide, xy=data.xy, co=np.zeros((N, 2), np.float32), depth_raw=raw, depth_oriented=raw, isodepth=np.asarray(iso, float),
                        iso_anchor=np.asarray(iso, float), zt=raw.astype(np.float32), unit_order=np.array(units))
    np.savez_compressed(os.path.join(rdir, "seed_pools.npz"), seeds=np.array([0]), raw=raw[:, None], oriented=raw[:, None], rank=np.asarray(iso, float)[:, None], criterion=np.array([0.5]), flipped=np.array([False]), selected_index=np.int64(0))
    pd.DataFrame(dict(seed=[0], criterion=[0.5])).to_csv(os.path.join(rdir, "seeds.csv"), index=False)
    sel = dict(seed=0, criterion=0.5, n_candidates=1, n_tied=1, flipped=False, orientation_rho=1.0, constant=False, record_dir="fits/x", final_state_md5="0", orientation_rule=cf.orient.RULE)
    U.jdump(sel, os.path.join(rdir, "selection.json"))
    U.jdump(dict(structure=dict(encoder=[6, 6], decoder=[3]), tuned=False, selected=sel, n_fits_trained_now=1, n_fits_reused=0, versions=dict(algorithm=cf.ALGORITHM_VERSION), algorithm_version=cf.ALGORITHM_VERSION,
                 device="cpu", benchmark_grade=False, config={}, unit_order=units, n_spots=N, n_units=len(units), n_features=4, mode="raw"), os.path.join(rdir, "result.json"))
    U.jdump(dict(files={f: U.sha256_file(os.path.join(rdir, f)) for f in cf.CoSpaceFold.RESULT_FILES}), os.path.join(rdir, "RESULT_MANIFEST.json")); U.jdump(dict(default=dict(results_dir=os.path.relpath(rdir, wd))), os.path.join(wd, "RESULT.json"))
    return cf.load_run(wd, verbose=False).attach(data)


def panel_values(fig, slide):
    """(barcode-free) offsets and colour values of the scatter on the panel titled `slide`."""
    a = next(a for a in fig.axes if a.get_title().startswith(slide + " ")); c = a.collections[0]; return a, c.get_offsets().data, np.asarray(c.get_array(), float), c.norm


class BarcodeKeys(unittest.TestCase):
    def test_canonical_preserved_and_legacy_mapped(self):
        self.assertEqual(P._sfkey("A1|AAAC-1"), "A1|AAAC-1")                                  # 0.2.2 returned 'A1|AAAC-1|AAAC-1'
        self.assertEqual(P._sfkey("B1_2|TTGC-1"), "B1_2|TTGC-1")
        self.assertEqual(P._sfkey("A1Dec2024_sample|AAAC-1"), "A1|AAAC-1")                     # historical deconvolution row names, as before
        self.assertEqual(P._sfkey("A1Dec2024_x|y|AAAC-1"), "A1|AAAC-1")
        for bad in ("AAAC-1", "|AAAC-1", "A1|", "A1|x|AAAC-1"):
            with self.assertRaises(ValueError): P._sfkey(bad)

    def test_z_file_matching(self):
        data, depth = cf.example.synthetic_data(); tmp = tempfile.mkdtemp()
        try:
            z = pd.DataFrame(np.random.RandomState(0).rand(data.n_spots, 2), columns=["upper", "lower"]); z.insert(0, "barcode", data.barcode); z.to_csv(os.path.join(tmp, "GENEA_Z_raw_t.csv"), index=False)
            zs = P.CellTypeZ(tmp, "t"); got = zs.get("GeneA"); self.assertEqual(list(got["key"]), list(data.barcode))
            m = P._match_iso(got, depth.sample(frac=1, random_state=1)); self.assertEqual(len(m), data.n_spots); self.assertTrue(np.allclose(m["iso"].to_numpy(), depth.reindex(m["key"]).to_numpy()))
            legacy = z.copy(); legacy["barcode"] = [b.replace("|", "Dec2024_run|", 1) for b in data.barcode]; legacy.to_csv(os.path.join(tmp, "GENEB_Z_raw_t.csv"), index=False)
            self.assertEqual(list(zs.get("GeneB")["key"]), list(data.barcode))
            pd.concat([z, legacy.iloc[:3]]).to_csv(os.path.join(tmp, "GENEC_Z_raw_t.csv"), index=False)
            with self.assertRaisesRegex(ValueError, "duplicate"): zs.get("GeneC")                 # the same spot twice (canonical + legacy row)
            out = io.StringIO()
            with contextlib.redirect_stdout(out): m = P._match_iso(got.iloc[:100], depth)
            self.assertEqual(len(m), 100); self.assertIn("have no Z row", out.getvalue())          # partial match is reported, not silent
            other = got.copy(); other["key"] = ["C9|" + k.split("|")[1] for k in got["key"]]
            with self.assertRaisesRegex(ValueError, "no Z spots matched"): P._match_iso(other, depth)
        finally: shutil.rmtree(tmp, ignore_errors=True)

    def test_invalid_z_never_becomes_total_expression(self):
        data, depth = cf.example.synthetic_data(); tmp = tempfile.mkdtemp()
        try:
            z = pd.DataFrame(np.random.RandomState(0).rand(data.n_spots, 2), columns=["upper", "lower"]); z.insert(0, "barcode", data.barcode)
            pd.concat([z, z.iloc[:2]]).to_csv(os.path.join(tmp, "GENEUPPER1_Z_raw_t.csv"), index=False); zs = P.CellTypeZ(tmp, "t")
            with self.assertRaisesRegex(ValueError, "duplicate"): P.plot_celltype_gene_matrix(genes=["GeneUpper1"], iso=depth, zsource=zs, data=data, groups={}, outdir=tmp, tag="m")
            with self.assertRaisesRegex(ValueError, "duplicate"): P.plot_stacked_compare([dict(label="a", iso=depth, zsource=zs, data=data)], [(None, ["GeneUpper1"])], groups={}, outdir=tmp)
            out = io.StringIO()                                                                         # a gene WITHOUT a Z file still falls back to its labelled total-expression row
            with contextlib.redirect_stdout(out): fn = P.plot_celltype_gene_matrix(genes=["GeneLower1"], iso=depth, zsource=zs, data=data, groups={}, outdir=tmp, tag="m2")
            self.assertTrue(os.path.exists(fn))
        finally: shutil.rmtree(tmp, ignore_errors=True)

    def test_no_zsource_gives_total_only_rows(self):
        data, depth = cf.example.synthetic_data(); tmp = tempfile.mkdtemp()
        try:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                fn = P.plot_celltype_gene_matrix(genes=["GeneUpper1", "GeneLower1"], iso=depth, zsource=None, data=data, groups={}, outdir=tmp, tag="nz")
                fn2 = P.plot_stacked_compare([dict(label="a", iso=depth, zsource=None, data=data), dict(label="b", iso=depth, data=data)], [(None, ["GeneUpper1"])], groups={}, outdir=tmp)
            self.assertTrue(os.path.exists(fn) and os.path.exists(fn2))
        finally: shutil.rmtree(tmp, ignore_errors=True)

    def test_axis_series_duplicates_raise(self):
        data, depth = cf.example.synthetic_data(); dup = pd.concat([depth, depth.iloc[:1]])
        with self.assertRaises(ValueError): P._iso_array(data, dup)
        out = io.StringIO()
        with contextlib.redirect_stdout(out): v = P._iso_array(data, depth.iloc[10:])
        self.assertEqual(int(np.isnan(v).sum()), 10); self.assertIn("left out", out.getvalue())


class Spatial(unittest.TestCase):
    def setUp(self): self.data, self.depth = cf.example.synthetic_data()

    def test_alignment_shared_scale_and_colour(self):
        d = self.data; xy0 = d.xy.copy(); shuffled = self.depth.sample(frac=1, random_state=3); s0 = shuffled.copy()
        fig = P.plot_spatial(d, shuffled); self.assertIsInstance(fig, matplotlib.figure.Figure)
        norms = []; spans = []
        for sl in d.slides:
            a, off, val, norm = panel_values(fig, sl); m = d.slide == sl
            self.assertTrue(np.allclose(off, d.xy[m])); self.assertTrue(np.allclose(val, self.depth.reindex(d.barcode[m]).to_numpy()))   # matched by barcode, raw coordinates
            norms.append((norm.vmin, norm.vmax)); bb = a.get_position(); x0, x1 = a.get_xlim(); y0, y1 = a.get_ylim(); spans.append((abs(x1 - x0), abs(y1 - y0), bb.width, bb.height))
        self.assertEqual(len(set(norms)), 1); self.assertEqual(norms[0], (0.0, 1.0))
        self.assertEqual(len({(round(sx, 6), round(sy, 6)) for sx, sy, _, _ in spans}), 1)            # same data span per panel -> the same length scale; the small tissue is not enlarged
        a, _, _, _ = panel_values(fig, "A1"); self.assertGreater(a.get_ylim()[0], a.get_ylim()[1])    # image convention: y increases downwards
        self.assertTrue(np.array_equal(d.xy, xy0)); self.assertTrue(shuffled.equals(s0))

    def test_errors_slides_units_and_save(self):
        d = self.data
        with self.assertRaisesRegex(ValueError, "no axis value"): P.plot_spatial(d, self.depth.iloc[5:])
        with self.assertRaisesRegex(ValueError, "duplicate"): P.plot_spatial(d, pd.concat([self.depth, self.depth.iloc[:2]]))
        with self.assertRaisesRegex(ValueError, "unknown slide"): P.plot_spatial(d, self.depth, slides=["Z9"])
        fig = P.plot_spatial(d, self.depth, slides=["B1"], um_per_px={"B1": 0.5}); a, off, _, _ = panel_values(fig, "B1"); self.assertTrue(np.allclose(off, d.xy[d.slide == "B1"] * 0.5)); self.assertIn("µm", a.get_xlabel())
        tmp = tempfile.mkdtemp()
        try: P.plot_spatial(d, self.depth, path=os.path.join(tmp, "sub", "map.png")); self.assertTrue(os.path.getsize(os.path.join(tmp, "sub", "map.png")) > 0)
        finally: shutil.rmtree(tmp, ignore_errors=True)


class RunAxis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="cospacefold_plot_"); cls.data, cls.depth = cf.example.synthetic_data(); cls.fit_run = fake_run(cls.tmp, cls.data, cls.depth.reindex(cls.data.barcode).to_numpy())
    @classmethod
    def tearDownClass(cls): shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_default_and_oriented_axis(self):
        r = self.fit_run; fig = r.plot_spatial(); _, _, v, _ = panel_values(fig, "A1"); m = self.data.slide == "A1"; self.assertTrue(np.allclose(v, r.isodepth.values[m]))
        out = r.orient_output(reference_celltype="upper", reference_high=True)                      # 'upper' is high at small depth -> the view is reversed
        self.assertTrue(out.flipped); fig = r.plot_spatial(out); a, _, v, _ = panel_values(fig, "A1"); self.assertTrue(np.allclose(v, 1 - r.isodepth.values[m]))
        self.assertIn("oriented by upper", fig.axes[-1].get_ylabel())
        self.assertTrue(np.array_equal(r.isodepth.values, self.depth.reindex(self.data.barcode).to_numpy()))   # the run is unchanged

    def test_profile_wrappers_take_the_explicit_axis(self):
        r = self.fit_run; out = r.orient_output(reference_celltype="upper", reference_high=True)
        with mock.patch.object(P, "plot_celltype_fraction", return_value="x") as f:
            r.plot_celltype_fraction(iso=out, outdir=self.tmp); ax = f.call_args.args[1]
            self.assertTrue(np.allclose(ax.reindex(r.barcodes).values, 1 - r.isodepth.values)); self.assertIn("oriented by upper", f.call_args.kwargs["axis_label"])
            r.plot_celltype_fraction(outdir=self.tmp); self.assertTrue(f.call_args.args[1].equals(r.isodepth))          # default unchanged
        with mock.patch.object(P, "plot_gene_expression", return_value="x") as f:
            r.plot_gene_expression(["GeneUpper1"], iso=out.isodepth, outdir=self.tmp); self.assertTrue(np.allclose(f.call_args.args[1].values, out.isodepth.reindex(r.barcodes).values))
        with self.assertRaises(ValueError): r.plot_spatial(out.isodepth.iloc[1:])
        with self.assertRaises(ValueError): r.plot_spatial(pd.concat([out.isodepth, out.isodepth.iloc[:1]]))
        with self.assertRaises(TypeError): r.plot_spatial(out.isodepth.values)

    def test_profile_figure_runs(self):
        p = self.fit_run.plot_celltype_fraction(groups={}, outdir=self.tmp, tag="t", ncol=4); self.assertTrue(os.path.exists(p))


class Warnings(unittest.TestCase):
    def test_importing_plotting_adds_no_global_filter(self):
        with warnings.catch_warnings():
            before = list(warnings.filters); importlib.reload(P); after = list(warnings.filters)
        self.assertEqual(before, after)


if __name__ == "__main__": unittest.main()

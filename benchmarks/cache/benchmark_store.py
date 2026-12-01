"""benchmark_store.py - read-only access to the benchmark data cache (v1, 2026-10-10).

Relocatable: resolves every path relative to this file. No SSH, no model import, no fit / evaluate / rank / flip.
Every number comes from a cached table; a missing table raises FileNotFoundError and is NEVER recomputed.

    from benchmark_store import BenchmarkStore
    S = BenchmarkStore()                                  # cache root = directory of this file
    S.list_tables()                                       # DataFrame: name, kind, rows, cols, path, role
    cs = S.current_summary(dataset="skin_C1D1")           # 26 methods, primary reference + primary scale rows
    m8 = S.current_summary(methods="main8")               # the eight publication methods (fixed order / ids)
    pts = S.plot_points("negative_w1")                    # frozen publication plot tables (no Pareto recomputation)
    sv = S.spot_values("skin_A1B1_6unit", methods="main8")   # scale='primary' (default): rank__<method> for the 25 benchmark rows
                                                          # + oriented__SpaceFold_theta_default (its default no-rank output) -> exactly 8 prediction columns
    ref = S.references("SI_C1D1")                         # reference columns only (coords, zc / zlab / validity)
    S.describe("correlation_summary")                     # catalog entry + column dictionary
    S.load_table("w1_pairs", backend="sqlite")            # read-only SQLite (URI mode=ro); never creates a file, never falls back silently

Scales for spot_values: 'primary' (rank columns of the 25 benchmark rows, SpaceFold's oriented default output; mixed scales labelled in
df.attrs['prediction_columns']), 'rank' (raises ValueError if SpaceFold is requested: it has no rank output), 'oriented', 'raw'.
Loader repair 1 (2026-10-10, Codex review): silent omission of SpaceFold removed; backends validated; see qa/LOADER_REPAIR1_QA.json.
"""
import os, json, gzip, sqlite3
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
SFM = "SpaceFold_theta_default"; EXPERIMENTS = ("current_benchmark", "feature_ablation"); SCALES = ("primary", "rank", "oriented", "raw")
MAIN8 = ["S1", "S1_tuned", "VG_official_official_20_20", "VG_official_w64", "VG_official_S1tuned_structure", "VG_official_w512", "MG_authorC", "SpaceFold_theta_default"]
MAIN12 = ["S1", "S1_tuned", "SD_nowarmup_fixed", "SD_nowarmup_matched_S1tuned", "PRE_unit30", "VG_official_official_20_20", "VG_official_S1tuned_structure", "VG_shared_w64", "VG_shared_w512", "VG_shared_S1tuned_structure", "MG_authorC", "MG_shared"]
VG_OFFICIAL_SCAN = ["VG_official_official_20_20", "VG_official_w64", "VG_official_w96", "VG_official_w128", "VG_official_w192", "VG_official_w256", "VG_official_w384", "VG_official_w512", "VG_official_S1tuned_structure"]
VG_SHARED_SCAN = ["VG_shared_official_20_20", "VG_shared_w64", "VG_shared_w96", "VG_shared_w128", "VG_shared_w192", "VG_shared_w256", "VG_shared_w384", "VG_shared_w512", "VG_shared_S1tuned_structure"]
ABLATION_ARMS = ["gene", "frac", "combined"]
PRIMARY_REFERENCE = {("skin_A1B1_6unit", "krt14"): "signed|valid", ("skin_C1D1", "krt14"): "signed|valid", ("skin_A1B1_6unit", "skin_marker"): "WITHOUT_M", ("skin_C1D1", "skin_marker"): "WITH_M", ("SI_C1D1", "si_marker"): "zc"}
PRIMARY_SCALE = {"SpaceFold_theta_default": "default_oriented_no_rank"}; DEFAULT_SCALE = "global_rank"
PLOT_KINDS = {"pareto": "pareto_points", "pareto_dominance": "pareto_dominance_pairs", "w1_both": "w1_both_references_points", "w1_both_dominance": "w1_both_references_dominance", "negative_w1": "negative_w1_plot_points", "negative_w1_axis_limits": "negative_w1_axis_limits", "adaptive_axis_limits": "adaptive_axis_limits", "all_methods_metrics": "all_methods_metrics", "si_auroc_plot_data": "si_auroc_plot_data", "si_auroc_main8": "si_auroc_main8", "method_lookup": "method_lookup", "relative_advantage_all_gaston": "relative_advantage_all_gaston", "relative_advantage_summary": "relative_advantage_summary", "w1_pairs_main8": "w1_pairs_main8"}


class CacheMissing(FileNotFoundError):
    pass


def _read_csv(path):
    if not os.path.exists(path): raise CacheMissing(f"{path} is not in the cache; nothing is recomputed here - rebuild the cache with scripts/build_cache.py or check CATALOG.json")
    return pd.read_csv(path, float_precision="round_trip", low_memory=False)


class BenchmarkStore:
    def __init__(self, root=None):
        self.root = os.path.abspath(root or ROOT); cp = os.path.join(self.root, "CATALOG.json")
        if not os.path.exists(cp): raise CacheMissing(f"CATALOG.json not found under {self.root}")
        self.catalog = json.load(open(cp, encoding="utf-8")); self.tables = self.catalog["tables"]; dp = os.path.join(self.root, "DATA_DICTIONARY.json")
        self.dictionary = json.load(open(dp, encoding="utf-8")) if os.path.exists(dp) else {}

    # ------------------------------------------------------------------ discovery
    def list_tables(self, kind=None):
        rows = [dict(name=n, kind=t["kind"], rows=t["n_rows"], cols=t["n_cols"], path=t["path"], role=t.get("role", "")) for n, t in self.tables.items() if kind is None or t["kind"] == kind]
        return pd.DataFrame(rows)

    def describe(self, name):
        if name not in self.tables: raise CacheMissing(f"table {name!r} is not in CATALOG.json; known: {sorted(self.tables)[:12]} ...")
        return dict(catalog=self.tables[name], columns=self.dictionary.get("tables", {}).get(name, {}).get("columns", {}), shared_columns=self.dictionary.get("shared_columns", {}))

    def path(self, name): return os.path.join(self.root, self.tables[name]["path"]) if name in self.tables else None

    # ------------------------------------------------------------------ loading
    def load_table(self, name, backend="csv"):
        """backend 'csv' (default; no pyarrow needed) or 'sqlite' (tables/benchmark_cache.sqlite opened read-only via URI mode=ro + PRAGMA query_only;
        a missing database / table raises CacheMissing - nothing is created and there is no silent CSV fallback). Bool columns are restored from the catalog dtypes."""
        if backend not in ("csv", "sqlite"): raise ValueError(f"backend must be 'csv' or 'sqlite', got {backend!r}")
        if name not in self.tables: raise CacheMissing(f"table {name!r} is not in CATALOG.json (list_tables() shows what exists); nothing is recomputed")
        t = self.tables[name]
        if backend == "csv": return _read_csv(os.path.join(self.root, t["path"]))
        rel = self.catalog.get("sqlite"); db = os.path.join(self.root, rel) if rel else None; st = t.get("sqlite_table")
        if not rel or not os.path.isfile(db): raise CacheMissing(f"SQLite database {db or '(no sqlite entry in CATALOG.json)'} is not in the cache; use backend='csv'; no database is created")
        if not st: raise CacheMissing(f"table {name!r} has no sqlite_table entry in CATALOG.json; use backend='csv'")
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            con.execute("PRAGMA query_only = ON")
            if con.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name = ?", (st,)).fetchone() is None: raise CacheMissing(f"sqlite table {st!r} is missing from {db}; no CSV fallback - use backend='csv' explicitly or rebuild the cache")
            df = pd.read_sql_query(f'SELECT * FROM "{st}"', con)
        finally: con.close()
        for c, dt in t.get("dtypes", {}).items():
            if dt == "bool" and c in df.columns: df[c] = df[c].astype(bool)
        return df

    def source_table(self, source, relpath):
        """A CSV copied byte-for-byte from a source directory (source_snapshot/<source>/<relpath>)."""
        return _read_csv(os.path.join(self.root, "source_snapshot", source, relpath))

    # ------------------------------------------------------------------ method sets (explicit rules; no selection by score)
    def methods(self, kind="main8"):
        if kind is None: return None
        if isinstance(kind, (list, tuple)): return list(kind)
        sets = {"main8": MAIN8, "main12": MAIN12, "all26": None, "benchmark25": "benchmark25", "vg_official_scan": VG_OFFICIAL_SCAN, "vg_shared_scan": VG_SHARED_SCAN, "ablation": ABLATION_ARMS}
        if kind not in sets: raise ValueError(f"unknown method set {kind!r}; choose from {sorted(sets)} or pass a list of method ids")
        return sets[kind]

    def method_table(self, experiment="current_benchmark"):
        m = self.load_table("methods"); return m[m.experiment == experiment].copy()

    def primary_reference(self, dataset, benchmark): return PRIMARY_REFERENCE[(dataset, benchmark)]

    def _filter_methods(self, df, methods):
        sel = self.methods(methods)
        if sel is None: return df
        if sel == "benchmark25": return df[df.method != "SpaceFold_theta_default"]
        out = df[df.method.isin(sel)].copy(); out["method_order"] = out.method.map({m: i for i, m in enumerate(sel)}); return out.sort_values(["dataset", "method_order"] + [c for c in ("benchmark", "reference") if c in out.columns]).drop(columns="method_order")

    # ------------------------------------------------------------------ unified metric tables with the current rules
    def current_summary(self, dataset=None, methods="all26", primary_only=True, benchmark=None, experiment="current_benchmark"):
        """correlation_summary rows of one experiment; primary_only keeps the primary reference per benchmark (krt14 signed|valid; skin_marker WITHOUT_M for A1+B1 / WITH_M for C1+D1; si_marker zc) and the primary scale per method (global_rank; SpaceFold default_oriented_no_rank)."""
        d = self.load_table("correlation_summary"); d = d[d.experiment == experiment]
        if dataset: d = d[d.dataset == dataset]
        if benchmark: d = d[d.benchmark == benchmark]
        if primary_only: d = d[d.is_primary_reference & d.is_primary_scale]
        return self._filter_methods(d, methods).reset_index(drop=True)

    def per_unit(self, dataset=None, methods="all26", primary_only=True, experiment="current_benchmark"):
        d = self.load_table("correlation_per_unit"); d = d[d.experiment == experiment]
        if dataset: d = d[d.dataset == dataset]
        if primary_only: d = d[d.is_primary_reference & d.is_primary_scale]
        return self._filter_methods(d, methods).reset_index(drop=True)

    def skin_auroc(self, level="summary", methods="all26", experiment="current_benchmark"):
        d = self.load_table("skin_auroc_summary" if level == "summary" else "skin_auroc_per_unit"); return self._filter_methods(d[d.experiment == experiment], methods).reset_index(drop=True)

    def si_auroc(self, level="summary", methods="all26", experiment="current_benchmark"):
        d = self.load_table("si_auroc_summary" if level == "summary" else "si_auroc_per_unit"); return self._filter_methods(d[d.experiment == experiment], methods).reset_index(drop=True)

    def w1_pairs(self, dataset=None, methods="all26", primary_only=True, experiment="current_benchmark"):
        d = self.load_table("w1_pairs"); d = d[d.experiment == experiment]
        if dataset: d = d[d.dataset == dataset]
        if primary_only: d = d[d.is_primary_reference & d.is_primary_scale]
        return self._filter_methods(d, methods).reset_index(drop=True)

    # ------------------------------------------------------------------ frozen publication plot tables (eight methods); never recomputed
    def plot_points(self, kind="pareto"):
        if kind not in PLOT_KINDS: raise CacheMissing(f"plot kind {kind!r} unknown; choose from {sorted(PLOT_KINDS)}")
        return self.load_table("main8__" + PLOT_KINDS[kind])

    # ------------------------------------------------------------------ spot level
    def spot_values(self, dataset, experiment="current_benchmark", methods="main8", scale="primary", with_references=True):
        """Wide per-spot table of one cohort: key columns (+ reference columns) + exactly one prediction column per requested method.
        scale 'primary' (default): the current prediction of each method = rank__<method> (whole-dataset rank) for the 25 benchmark rows and
                 oriented__SpaceFold_theta_default (default min-max output after at most one flip, never ranked) for SpaceFold; the mixed scales are
                 labelled per column in df.attrs['prediction_columns'] (method, scale). Nothing is ranked, flipped or rescaled here.
        scale 'rank': rank__<method>; a request that contains SpaceFold raises ValueError (no rank output exists) - it is never skipped silently.
        scale 'oriented' / 'raw': the cached oriented unranked axis / the axis as fitted (SpaceFold: its default output / PHATE embedding).
        experiment 'feature_ablation': the gene / frac / combined arms (primary = rank__ablation_<arm>; 'oriented' / 'raw' also cached)."""
        if experiment not in EXPERIMENTS: raise ValueError(f"experiment must be one of {EXPERIMENTS}, got {experiment!r}")
        if scale not in SCALES: raise ValueError(f"scale must be one of {SCALES}, got {scale!r}; nothing is rescaled here")
        name = f"spot_values__{dataset}"
        if name not in self.tables: raise CacheMissing(f"{name} is not in CATALOG.json; cached cohorts: {[k[len('spot_values__'):] for k in self.tables if k.startswith('spot_values__')]}")
        t = self.load_table(name); spec = self.tables[name]; keys = spec["key_columns"]; refs = spec["reference_columns"] if with_references else []; cols = []; meta = {}
        if experiment == "feature_ablation":
            arms = ABLATION_ARMS if (methods is None or methods in ("main8", "ablation", "all26")) else list(methods); bad = [a for a in arms if a not in ABLATION_ARMS]
            if bad: raise ValueError(f"feature_ablation arms are {ABLATION_ARMS}; got {bad}")
            sc = "rank" if scale == "primary" else scale
            for a in arms: c = f"{sc}__ablation_{a}"; cols.append(c); meta[c] = dict(experiment=experiment, method=a, scale={"rank": "global_rank", "oriented": "oriented_unranked", "raw": "raw"}[sc])
        else:
            sel = self.methods(methods)
            if sel is None: sel = list(spec["methods"])
            elif sel == "benchmark25": sel = [m for m in spec["methods"] if m != SFM]
            unknown = [m for m in sel if m not in spec["methods"]]
            if unknown: raise CacheMissing(f"methods {unknown} have no cached spot predictions in {name}; cached methods: {spec['methods']}")
            for m in sel:
                if m == SFM:
                    if scale == "rank": raise ValueError(f"{SFM} has no rank output in the current convention (default_oriented_no_rank = default min-max output after at most one flip, never ranked); use scale='primary' (its oriented column next to the rank columns of the other methods), scale='oriented', or methods='benchmark25'. Nothing is ranked here.")
                    c = f"{'oriented' if scale == 'primary' else scale}__{SFM}"; meta[c] = dict(experiment=experiment, method=m, scale=("default_oriented_no_rank" if scale in ("primary", "oriented") else "raw"))
                else:
                    sc = "rank" if scale == "primary" else scale; c = f"{sc}__{m}"; meta[c] = dict(experiment=experiment, method=m, scale={"rank": "global_rank", "oriented": "oriented_unranked", "raw": "raw"}[sc])
                if c not in t.columns: raise CacheMissing(f"column {c} is not in {name}; nothing is recomputed")
                cols.append(c)
        out = t[keys + refs + cols].copy(); out.attrs["prediction_columns"] = meta; out.attrs["scale_request"] = scale; return out

    def references(self, dataset):
        spec = self.tables[f"spot_values__{dataset}"]; t = self.load_table(f"spot_values__{dataset}"); return t[spec["key_columns"] + spec["reference_columns"]].copy()


def example():
    """Smoke example: reads cached tables only (no figure / PDF is produced)."""
    S = BenchmarkStore(); print(S.list_tables().head(12).to_string())
    print(S.current_summary(dataset="skin_A1B1_6unit", methods="main8", benchmark="krt14")[["method", "display_label", "reference", "prediction_scale", "spearman_pooled", "w1_mean"]].to_string())
    print(S.plot_points("negative_w1").head(4)[["plot_group", "source_panel", "id", "method", "plotted_x", "plotted_y"]].to_string())
    sv = S.spot_values("skin_C1D1", methods="main8"); pc = sv.attrs["prediction_columns"]; print(sv.shape, len(pc), "prediction columns:", {c: v["scale"] for c, v in pc.items()})


if __name__ == "__main__":
    example()

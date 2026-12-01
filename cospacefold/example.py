"""A small SYNTHETIC dataset for trying the plotting functions without real data (0.2.3). Nothing here is biological, and no model is fitted.

    data, depth = cospacefold.example.synthetic_data()

data   SpatialData: 2 slides ('A1' with two tissue units, 'B1' with one smaller unit), 872 spots, 60 genes, 4 cell types. Barcodes are canonical 'slide|base'.
depth  pandas Series (barcode index, values in [0, 1]): the SIMULATED depth that generated the data - the known answer, not a CoSpaceFold result.

Each unit is a curved strip of spots laid out on a 100-unit grid at its own position and angle; unit A1_2 runs the other way. Cell-type fractions ('upper', 'middle',
'lower' and 'interface', which is enriched between the layers) change along the simulated depth; counts are Poisson with means = library size x (fractions @ per-cell-type gene profiles). Marker genes are named
after the cell type that expresses them (GeneUpper1, ...); Gene001 ... are background genes."""
import numpy as np, pandas as pd
from .data import SpatialData

CELLTYPES = ["upper", "middle", "lower", "interface"]
_UNITS = [("A1", "A1_1", 36, 12, (0.0, 0.0), 8.0, False), ("A1", "A1_2", 28, 10, (5600.0, -600.0), 95.0, True), ("B1", "B1_1", 20, 8, (0.0, 0.0), -25.0, False)]


def synthetic_data(seed=0):
    """Returns (SpatialData, simulated depth Series). Deterministic for a given seed."""
    rs = np.random.RandomState(seed); rows = []
    for slide, unit, nw, nd, (ox, oy), ang, rev in _UNITS:
        u, v = np.meshgrid(np.arange(nw), np.arange(nd)); u = u.ravel().astype(float); v = v.ravel().astype(float)
        u = u + 0.5 * (v % 2)                                                                          # hexagonal-like offset rows
        d = (v + 0.3 * rs.rand(len(v))) / (nd - 0.7); d = 1 - d if rev else d          # continuous simulated depth in (0, 1)
        x = 100 * u; y = 100 * v + 120 * np.sin(np.pi * u / max(nw - 1, 1))                           # gently curved strip
        t = np.deg2rad(ang); X = ox + x * np.cos(t) - y * np.sin(t) + 5000; Y = oy + x * np.sin(t) + y * np.cos(t) + 5000
        for k in range(len(u)): rows.append((slide, unit, f"s{len(rows) + 1:04d}-1", X[k], Y[k], d[k]))
    df = pd.DataFrame(rows, columns=["slide", "unit", "base", "x", "y", "depth"]); N = len(df); d = df["depth"].to_numpy()
    logit = np.column_stack([-((d - 0.05) / 0.25) ** 2, -((d - 0.5) / 0.25) ** 2, -((d - 0.95) / 0.25) ** 2, np.full(N, -0.8)]) * 2.0
    theta = np.exp(logit); theta /= theta.sum(1, keepdims=True); theta = np.vstack([rs.dirichlet(80 * t + 0.5) for t in theta])
    marker = {f"Gene{c.capitalize()}{i}": j for j, c in enumerate(CELLTYPES) for i in (1, 2, 3)}; genes = list(marker) + [f"Gene{i:03d}" for i in range(1, 61 - len(marker))]
    prof = rs.gamma(2.0, 1.0, size=(len(CELLTYPES), len(genes)))
    for g, j in marker.items(): prof[j, genes.index(g)] += 25.0
    prof /= prof.sum(1, keepdims=True); lib = rs.lognormal(np.log(2500), 0.3, N)
    counts = rs.poisson(lib[:, None] * (theta @ prof)).astype(np.float32)
    bc = (df["slide"] + "|" + df["base"]).to_numpy()
    data = SpatialData(counts, np.array(genes), df[["x", "y"]].to_numpy(float), df["unit"].to_numpy(), df["slide"].to_numpy(), bc, pd.DataFrame(theta, index=bc, columns=CELLTYPES))
    r = pd.Series(d, index=bc).rank(method="average"); depth = ((r - 1) / (N - 1)).rename("simulated depth")
    return data, depth

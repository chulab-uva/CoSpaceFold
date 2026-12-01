"""CoSpaceFold: a shared one-dimensional depth axis (isodepth) across tissue units from spatial transcriptomics. No reference cell type is needed (0.2).

    import cospacefold as cf
    data = cf.load_slides([dict(counts=..., positions=..., theta=..., units=..., slide="A1"), ...])
    run = cf.CoSpaceFold(data, workdir="runs/skin").fit()             # default (fixed structure);  .fit(tune=True): auto (staged structure scan)
    run.isodepth
    run.plot_spatial(path="isodepth_map.png"); run.plot_celltype_fraction(show=True)      # 0.2.3: the axis on the tissue; profiles (iso= for another axis)
    output = run.orient_output(reference_celltype="Suprabasal", reference_high=False)   # optional, output only (0.2.1)

The global direction of the fitted axis is a mathematical convention (the anchor's loading sign), not an anatomical orientation; run.orient_output gives an optional,
detached output view oriented by a reference (one pooled Spearman sign, whole-cohort reversal; the fit is unchanged). See README.md for the procedure, the defaults and
`fit(tune=True)`, and MIGRATION_0.2_zh.md for the changes from 0.1."""
from ._util import PACKAGE_VERSION as __version__, ALGORITHM_VERSION, CoSpaceFoldError, CacheMismatchError, FitError, LegacyOrientationWarning, AlignmentWarning, OrientationWarning
from .data import SpatialData, load_visium, load_slides, load_csv, read_theta
from .inputs import PreparedFeatures, FinalInput
from .features import compute_features
from .pipeline import CoSpaceFold, load_run, S1_DEFAULTS, accept_code_lineage, resolve_review
from .output import OrientedOutput
from . import tuning, plotting, records, example

SkinData = SpatialData          # migration alias (skindepth name)
__all__ = ["CoSpaceFold", "load_run", "example", "accept_code_lineage", "resolve_review", "SpatialData", "SkinData", "PreparedFeatures", "FinalInput", "load_visium", "load_slides", "load_csv", "read_theta", "compute_features", "S1_DEFAULTS", "tuning", "plotting", "records",
           "OrientedOutput", "CoSpaceFoldError", "CacheMismatchError", "FitError", "LegacyOrientationWarning", "AlignmentWarning", "OrientationWarning", "ALGORITHM_VERSION", "__version__"]

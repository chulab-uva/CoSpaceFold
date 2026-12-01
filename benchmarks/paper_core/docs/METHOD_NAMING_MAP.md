# Method naming map

Public names used in every figure, legend and in the supplementary note, with the legacy internal identifiers that appear only in provenance records and in the original source code (`code/source/`). The legacy identifiers are historical run names and are not public method names.

| public id | display label | figure 1 id | family | legacy internal id |
|---|---|---|---|---|
| `cospacefold_default` | CoSpaceFold default | 1 | CoSpaceFold | `S1` |
| `cospacefold_auto` | CoSpaceFold auto | 2 | CoSpaceFold | `S1_tuned` |
| `vanilla_gaston_default` | Vanilla GASTON, default | 3 | Vanilla GASTON | `VG_official_official_20_20` |
| `vanilla_gaston_cospacefold_default_structure` | Vanilla GASTON, CoSpaceFold-default structure | 4 | Vanilla GASTON | `VG_official_w64` |
| `vanilla_gaston_cospacefold_auto_structure` | Vanilla GASTON, CoSpaceFold-auto structure | 5 | Vanilla GASTON | `VG_official_S1tuned_structure` |
| `vanilla_gaston_oversized_512x3` | Vanilla GASTON, oversized [512,512,512] | 6 | Vanilla GASTON | `VG_official_w512` |
| `multi_gaston_author_input` | Multi-GASTON, author input | 7 | Multi-GASTON | `MG_authorC` |
| `spacefold_default` | SpaceFold default | 8 | SpaceFold | `SpaceFold_theta_default` |
| `cospacefold_nowarmup_default_structure` | CoSpaceFold without warm-up (default structure) |  | CoSpaceFold control | `SD_nowarmup_fixed` |
| `cospacefold_nowarmup_auto_structure` | CoSpaceFold without warm-up (auto-matched structure) |  | CoSpaceFold control | `SD_nowarmup_matched_S1tuned` |
| `cospacefold_default_gene_only` | Gene features only |  | CoSpaceFold default, feature ablation | `gene` |
| `cospacefold_default_fraction_only` | Cell-type fractions only |  | CoSpaceFold default, feature ablation | `frac` |
| `cospacefold_default_combined` | Combined features (CoSpaceFold default) |  | CoSpaceFold default, feature ablation | `combined` |
| `vanilla_gaston_w96` | Vanilla GASTON, 3-layer width 96 |  | Vanilla GASTON (Figure 10 width scan) | `VG_official_w96` |
| `vanilla_gaston_w128` | Vanilla GASTON, 3-layer width 128 |  | Vanilla GASTON (Figure 10 width scan) | `VG_official_w128` |
| `vanilla_gaston_w192` | Vanilla GASTON, 3-layer width 192 |  | Vanilla GASTON (Figure 10 width scan) | `VG_official_w192` |
| `vanilla_gaston_w256` | Vanilla GASTON, 3-layer width 256 |  | Vanilla GASTON (Figure 10 width scan) | `VG_official_w256` |
| `vanilla_gaston_w384` | Vanilla GASTON, 3-layer width 384 |  | Vanilla GASTON (Figure 10 width scan) | `VG_official_w384` |

Notes: 'CoSpaceFold default' = the fixed default procedure; 'CoSpaceFold auto' = the same procedure with the hidden-layer structure chosen by the staged 5-fold validation scan; 'CoSpaceFold without warm-up (auto-matched structure)' uses the structure chosen for CoSpaceFold auto and runs no search of its own. All Vanilla GASTON rows use the official input (GLM-PCA factors) and 10000 updates; Multi-GASTON uses the authors' input processing; SpaceFold uses cell-type fractions only with default parameters.

Figure 10: the nine Vanilla GASTON configurations of a cohort are shown as the categories Default (2-layer) = `vanilla_gaston_default`, 64 = `vanilla_gaston_cospacefold_default_structure`, 96 to 384 = `vanilla_gaston_w96` ... `vanilla_gaston_w384`, 512 = `vanilla_gaston_oversized_512x3` and Auto-matched = `vanilla_gaston_cospacefold_auto_structure` (same selected models as rows 3 to 6 of Figures 1 to 7); all drawn in one blue.

# Data dictionary

Every table of the package with its columns. Legacy identifiers appear only in columns marked as provenance (`method_legacy`, `*_legacy`, `source*`, `score`). Numeric columns keep the full double precision of the source tables (written with 17 significant digits).

## `data/benchmark_inputs/krt14_reference/physical_scale.csv`

4 rows.

| column | description |
|---|---|
| `slide` | slide id |
| `positions_csv` | original tissue_positions file (provenance path) |
| `positions_sha256` | its sha256 |
| `n_array_positions` | array positions |
| `n_in_tissue` | in-tissue positions |
| `nn_pitch_fullres_px_median` | median nearest-neighbour pitch in pixels (= 100 um) |
| `nn_pitch_min` | min pitch |
| `nn_pitch_max` | max pitch |
| `nn_pitch_mad` | median absolute deviation |
| `nn_pitch_cv` | coefficient of variation |
| `fraction_within_1_percent_of_median` | fraction of pitches within 1 % of the median |
| `um_per_fullres_px` | micrometres per full-resolution pixel of the slide |
| `source` | source table and row of the value |
| `spot_radius_fullres_px` | 27.5 um in pixels |
| `scale_fullres_px_per_level13_px` | pyramid level factor |
| `um_per_level13_px` | micrometres per pyramid-level pixel |

## `data/benchmark_inputs/label_rules/si_zone_marker_genes_kept.csv`

2005 rows.

| column | description |
|---|---|
| `gene` | gene symbol |
| `zone` | landmark zone of the gene (1-5) |

## `data/benchmark_inputs/reference__SI_C1D1.csv.gz`

4269 rows.

| column | description |
|---|---|
| `barcode` | spot barcode prefixed by the slide (slide|barcode) |
| `slide` | slide id |
| `unit` | tissue unit id |
| `x_fullres` | spot x in full-resolution image pixels |
| `y_fullres` | spot y in full-resolution image pixels |
| `zc` | continuous zone position sum_k k softmax_k(zone scores) |
| `zlab` | zone label 1-5 (argmax zone score) |
| `valid` | reference evaluable |
| `n_markers_detected` | landmark genes detected in the spot |
| `top1_minus_top2` | margin between the two highest zone scores |
| `zone_score_1` | mean z-score of zone-1 genes |
| `zone_score_2` | idem zone 2 |
| `zone_score_3` | idem zone 3 |
| `zone_score_4` | idem zone 4 |
| `zone_score_5` | idem zone 5 |

## `data/benchmark_inputs/reference__skin_A1B1_6unit.csv.gz`

1392 rows.

| column | description |
|---|---|
| `barcode` | spot barcode prefixed by the slide (slide|barcode) |
| `slide` | slide id |
| `unit` | tissue unit id |
| `x_fullres` | spot x in full-resolution image pixels |
| `y_fullres` | spot y in full-resolution image pixels |
| `krt14_d_signed_um` | signed KRT14 distance (um) |
| `krt14_d_unsigned_um` | unsigned KRT14 distance (um) |
| `krt14_side` | deep / superficial / unknown |
| `krt14_side_confidence` | confidence class |
| `krt14_reference_valid` | decided side (mask of Spearman and W1) |
| `krt14_nearest_is_open_endpoint` | nearest point is an open end |
| `krt14_footprint_may_cross_line` | within 27.5 um |
| `krt14_uncertainty_flags` | rule flags |
| `zone_label` | skin zone label E / D / A / M / uncertain |
| `zone_label_reason` | reason for 'uncertain' |
| `marker_score_E` | epidermis module score |
| `marker_score_D` | dermis module score |
| `marker_score_A` | adipose module score |
| `marker_score_M` | muscle module score |
| `marker_total_UMI` | total counts of the 17 marker genes |

## `data/benchmark_inputs/reference__skin_C1D1.csv.gz`

3888 rows.

| column | description |
|---|---|
| `barcode` | spot barcode prefixed by the slide (slide|barcode) |
| `slide` | slide id |
| `unit` | tissue unit id |
| `x_fullres` | spot x in full-resolution image pixels |
| `y_fullres` | spot y in full-resolution image pixels |
| `krt14_d_signed_um` | signed KRT14 distance (um) |
| `krt14_d_unsigned_um` | unsigned KRT14 distance (um) |
| `krt14_side` | deep / superficial / unknown |
| `krt14_side_confidence` | confidence class |
| `krt14_reference_valid` | decided side (mask of Spearman and W1) |
| `krt14_nearest_is_open_endpoint` | nearest point is an open end |
| `krt14_footprint_may_cross_line` | within 27.5 um |
| `krt14_uncertainty_flags` | rule flags |
| `zone_label` | skin zone label E / D / A / M / uncertain |
| `zone_label_reason` | reason for 'uncertain' |
| `marker_score_E` | epidermis module score |
| `marker_score_D` | dermis module score |
| `marker_score_A` | adipose module score |
| `marker_score_M` | muscle module score |
| `marker_total_UMI` | total counts of the 17 marker genes |

## `data/plot_tables/fig01_pareto_points.csv`

16 rows.

| column | description |
|---|---|
| `dataset` | cohort id: skin_A1B1_6unit, skin_C1D1, SI_C1D1 |
| `cohort` | cohort display name |
| `id` | figure-1 method number (1-8) |
| `method` | public method id (see docs/METHOD_NAMING_MAP.md) |
| `method_legacy` | legacy run identifier of the original scripts (provenance only) |
| `display_label` | public display name |
| `prediction_scale` | scale of the evaluated prediction: global_rank = cohort-wide (average rank - 1)/(N - 1) of the oriented axis; default_minmax = SpaceFold's min-max output |
| `krt14_spearman` | pooled Spearman correlation between the prediction and the signed KRT14 distance over the decided-side spots |
| `mean_adjacent_auroc` | equal-weight mean of the directed adjacent-zone AUROCs (zone-marker labels) |
| `w1_mean_allrank` | equal-weight mean over unit pairs of the Wasserstein-1 distance between the units' global-rank distributions (decided-side spots) |
| `x_auroc` | x coordinate of Figure 1 A/B (= mean_adjacent_auroc) |
| `y_krt14_spearman` | y coordinate (= krt14_spearman) |
| `z_neg_w1` | third objective (= -w1_mean_allrank) |
| `x_direction` | direction in which the objective improves |
| `y_direction` | idem |
| `z_direction` | idem |
| `on_frontier_3d` | True when no other method dominates on the three objectives |
| `n_dominators_3d` | number of dominating methods |
| `dominated_by_ids_3d` | ids of the dominating methods |
| `krt14_n_spots` | number of decided-side spots used by Spearman and W1 |
| `auroc_n_labelled_spots` | number of labelled spots used by the AUROC |
| `auroc_pairs` | adjacent pairs |
| `w1_n_unit_pairs` | number of unit pairs |
| `w1_n_spots` | spots entering W1 |
| `prediction_scale_default_version` | scale of the earlier default-scale version of the same table (provenance) |
| `w1_mean_default_version` | W1 of that version (provenance) |

## `data/plot_tables/fig01_w1_scales.csv`

16 rows.

| column | description |
|---|---|
| `dataset` | cohort id: skin_A1B1_6unit, skin_C1D1, SI_C1D1 |
| `id` | figure-1 method number (1-8) |
| `method` | public method id (see docs/METHOD_NAMING_MAP.md) |
| `method_legacy` | legacy run identifier of the original scripts (provenance only) |
| `display_label` | public display name |
| `n_cohort` | cohort spots |
| `n_valid` | decided-side spots |
| `n_units` | number of tissue units |
| `n_pairs` | number of unit pairs |
| `unranked_min` | minimum of the oriented unranked prediction over the cohort |
| `unranked_max` | maximum |
| `unranked_span` | max - min |
| `valid_min` | minimum over the decided-side spots |
| `valid_max` | maximum over the decided-side spots |
| `span_zero_flag` | True if the span is zero (constant prediction) |
| `w1_unranked` | W1 on the raw oriented scale (not comparable across methods) |
| `w1_global_minmax` | W1 after the cohort-wide linear min-max map of the oriented prediction |
| `w1_global_rank` | W1 on the global rank |
| `delta_rank_minus_minmax` | w1_global_rank - w1_global_minmax |
| `relative_change_vs_minmax_pct` | 100 x delta / w1_global_minmax |
| `unranked_scale_note` | note on the raw scale |
| `w1_rank_source` | source of the rank W1 value |

## `data/plot_tables/fig02_metrics.csv`

16 rows.

| column | description |
|---|---|
| `dataset` | cohort id: skin_A1B1_6unit, skin_C1D1, SI_C1D1 |
| `method` | public method id (see docs/METHOD_NAMING_MAP.md) |
| `id` | figure-1 method number (1-8) |
| `prediction_scale` | scale of the evaluated prediction: global_rank = cohort-wide (average rank - 1)/(N - 1) of the oriented axis; default_minmax = SpaceFold's min-max output |
| `spearman_pooled` | pooled Spearman correlation (prediction rank vs unranked reference) |
| `n_spots` | number of spots |
| `n_spots_cache` | same count in the benchmark cache (consistency) |
| `source_column` | column of the frozen axes file that was plotted |
| `axis_min` | minimum of the plotted axis |
| `axis_max` | maximum of the plotted axis |
| `method_legacy` | legacy run identifier of the original scripts (provenance only) |
| `display_label` | public display name |

## `data/plot_tables/fig02_spots__skin_A1B1_6unit.csv.gz`

11136 rows.

| column | description |
|---|---|
| `dataset` | cohort id: skin_A1B1_6unit, skin_C1D1, SI_C1D1 |
| `method` | public method id (see docs/METHOD_NAMING_MAP.md) |
| `id` | figure-1 method number (1-8) |
| `barcode` | spot barcode prefixed by the slide (slide|barcode) |
| `slide` | slide id |
| `unit` | tissue unit id |
| `x_fullres` | spot x in full-resolution image pixels |
| `y_fullres` | spot y in full-resolution image pixels |
| `krt14_d_signed_um` | signed KRT14 distance (um) |
| `krt14_reference_valid` | decided side (mask of Spearman and W1) |
| `predicted_axis` | predicted axis value on the method's default scale |
| `prediction_scale` | scale of the evaluated prediction: global_rank = cohort-wide (average rank - 1)/(N - 1) of the oriented axis; default_minmax = SpaceFold's min-max output |
| `source_column` | column of the frozen axes file that was plotted |
| `plotted_scatter` | True when the candidate is drawn as a scatter point |
| `method_legacy` | legacy run identifier of the original scripts (provenance only) |
| `display_label` | public display name |

## `data/plot_tables/fig02_spots__skin_C1D1.csv.gz`

31104 rows.

| column | description |
|---|---|
| `dataset` | cohort id: skin_A1B1_6unit, skin_C1D1, SI_C1D1 |
| `method` | public method id (see docs/METHOD_NAMING_MAP.md) |
| `id` | figure-1 method number (1-8) |
| `barcode` | spot barcode prefixed by the slide (slide|barcode) |
| `slide` | slide id |
| `unit` | tissue unit id |
| `x_fullres` | spot x in full-resolution image pixels |
| `y_fullres` | spot y in full-resolution image pixels |
| `krt14_d_signed_um` | signed KRT14 distance (um) |
| `krt14_reference_valid` | decided side (mask of Spearman and W1) |
| `predicted_axis` | predicted axis value on the method's default scale |
| `prediction_scale` | scale of the evaluated prediction: global_rank = cohort-wide (average rank - 1)/(N - 1) of the oriented axis; default_minmax = SpaceFold's min-max output |
| `source_column` | column of the frozen axes file that was plotted |
| `plotted_scatter` | True when the candidate is drawn as a scatter point |
| `method_legacy` | legacy run identifier of the original scripts (provenance only) |
| `display_label` | public display name |

## `data/plot_tables/fig04_methods.csv`

8 rows.

| column | description |
|---|---|
| `id` | figure-1 method number (1-8) |
| `panel` | figure panel letter |
| `method` | public method id (see docs/METHOD_NAMING_MAP.md) |
| `colour` | colour mapping name |
| `marker` | matplotlib marker |
| `auroc_prediction_scale` | scale on which the AUROC was computed |
| `spatial_source_column` | frozen axes column drawn in the spatial map |
| `spatial_prediction_scale` | scale of the spatial map |
| `colourbar_label` | colourbar label |
| `family` | method family |
| `input` | model input |
| `encoder` | encoder hidden layers |
| `decoder` | decoder hidden layers |
| `optimizer_updates` | number of optimizer updates |
| `n_candidates` | number of candidates |
| `selected_seed` | seed selected by the training-error rule |
| `prediction_scale_current` | scale used in the current figures |
| `output_convention` | orientation / rank convention |
| `registry_source` | source of the registry row |
| `method_legacy` | legacy run identifier of the original scripts (provenance only) |
| `display_label` | public display name |

## `data/plot_tables/fig04_si_auroc_values.csv`

40 rows.

| column | description |
|---|---|
| `id` | figure-1 method number (1-8) |
| `method` | public method id (see docs/METHOD_NAMING_MAP.md) |
| `column` | column in the page / AUROC column id |
| `column_name` | AUROC column label |
| `value` | statistic value |
| `source_file` | original file |
| `source_column` | column of the frozen axes file that was plotted |
| `prediction_scale` | scale of the evaluated prediction: global_rank = cohort-wide (average rank - 1)/(N - 1) of the oriented axis; default_minmax = SpaceFold's min-max output |
| `n_spots` | number of spots |
| `n_units` | number of tissue units |
| `definition` | definition of the statistic |
| `method_legacy` | legacy run identifier of the original scripts (provenance only) |
| `display_label` | public display name |

## `data/plot_tables/fig04_si_spatial_spots.csv.gz`

34152 rows.

| column | description |
|---|---|
| `id` | figure-1 method number (1-8) |
| `panel` | figure panel letter |
| `method` | public method id (see docs/METHOD_NAMING_MAP.md) |
| `barcode` | spot barcode prefixed by the slide (slide|barcode) |
| `slide` | slide id |
| `unit` | tissue unit id |
| `x_fullres` | spot x in full-resolution image pixels |
| `y_fullres` | spot y in full-resolution image pixels |
| `predicted_axis` | predicted axis value on the method's default scale |
| `prediction_scale` | scale of the evaluated prediction: global_rank = cohort-wide (average rank - 1)/(N - 1) of the oriented axis; default_minmax = SpaceFold's min-max output |
| `source_column` | column of the frozen axes file that was plotted |
| `method_legacy` | legacy run identifier of the original scripts (provenance only) |
| `display_label` | public display name |

## `data/plot_tables/fig05_warmup_all_candidates.csv`

2088 rows.

| column | description |
|---|---|
| `panel` | figure panel letter |
| `metric` | statistic id: rho = KRT14 Spearman, auroc = mean adjacent AUROC, negw1 = -W1 |
| `metric_label` | statistic label |
| `dataset` | cohort id: skin_A1B1_6unit, skin_C1D1, SI_C1D1 |
| `n_units` | number of tissue units |
| `row_index` | row position in Figure 5 |
| `row_id` | row label (1, 2, 1-, 2-, 3 ... 8) |
| `method` | public method id (see docs/METHOD_NAMING_MAP.md) |
| `kind` | warmup / nowarmup / vanilla / mg / spacefold |
| `seed` | random seed of the candidate |
| `lasso` | Multi-GASTON lasso value (NaN otherwise) |
| `selected` | True for the candidate selected by the method's training-error rule |
| `candidate_type` | seed_candidate / single_solution |
| `raw_value` | statistic value |
| `plot_value` | plotted value (negw1: -W1) |
| `y_plot` | vertical jitter position |
| `prediction_scale` | scale of the evaluated prediction: global_rank = cohort-wide (average rank - 1)/(N - 1) of the oriented axis; default_minmax = SpaceFold's min-max output |
| `source` | source table and row of the value |
| `method_legacy` | legacy run identifier of the original scripts (provenance only) |
| `display_label` | public display name |

## `data/plot_tables/fig06_paired_counts.csv`

8 rows.

| column | description |
|---|---|
| `panel` | figure panel letter |
| `structure` | hidden-layer structure of the pair |
| `warmup_method` | public id of the warm-up run |
| `nowarmup_method` | public id of the no-warm-up run |
| `dataset` | cohort id: skin_A1B1_6unit, skin_C1D1, SI_C1D1 |
| `metric` | statistic id: rho = KRT14 Spearman, auroc = mean adjacent AUROC, negw1 = -W1 |
| `metric_label` | statistic label |
| `n` | number of pairs |
| `warmup_higher` | True / count: warm-up scores higher |
| `nowarmup_higher` | True / count: no warm-up scores higher |
| `ties` | count of exact ties |
| `warmup_selected_seed` | selected seed of the warm-up run |
| `nowarmup_selected_seed` | selected seed of the no-warm-up run |
| `same_selected_seed` | True when both rules selected the same seed |
| `x_source` | source of x |
| `y_source` | source of y |

## `data/plot_tables/fig06_panel_mapping.csv`

8 rows.

| column | description |
|---|---|
| `source_panel_updated_metrics` | panel letter in the earlier 16-panel figure |
| `source_panel_previous_layout` | panel letter in the earlier paired layout |
| `new_panel` | panel letter in Figure 6 |
| `page` | Figure 6 page |
| `row` | row in the page of the previous layout (statistics as rows); the US Letter page 1 is transposed (rows = cohorts, columns = statistics; placement recorded in `figures/data/Figure06_warmup_paired_default_structure__spec.json`) |
| `column` | column in the page of the previous layout (cohorts as columns on page 1); see `row` for the US Letter placement |
| `dataset` | cohort id: skin_A1B1_6unit, skin_C1D1, SI_C1D1 |
| `metric` | statistic id: rho = KRT14 Spearman, auroc = mean adjacent AUROC, negw1 = -W1 |
| `metric_label` | statistic label |
| `structure` | hidden-layer structure of the pair |
| `warmup_method` | public id of the warm-up run |
| `nowarmup_method` | public id of the no-warm-up run |
| `xlim_lo` | shared axis limit |
| `xlim_hi` | shared axis limit |
| `ylim_lo` | shared axis limit |
| `ylim_hi` | shared axis limit |
| `n` | number of pairs |
| `warmup_higher` | True / count: warm-up scores higher |
| `nowarmup_higher` | True / count: no warm-up scores higher |
| `ties` | count of exact ties |
| `warmup_selected_seed` | selected seed of the warm-up run |
| `nowarmup_selected_seed` | selected seed of the no-warm-up run |

## `data/plot_tables/fig06_warmup_paired_default.csv`

240 rows.

| column | description |
|---|---|
| `panel` | figure panel letter |
| `structure` | hidden-layer structure of the pair |
| `warmup_method` | public id of the warm-up run |
| `nowarmup_method` | public id of the no-warm-up run |
| `dataset` | cohort id: skin_A1B1_6unit, skin_C1D1, SI_C1D1 |
| `metric` | statistic id: rho = KRT14 Spearman, auroc = mean adjacent AUROC, negw1 = -W1 |
| `metric_label` | statistic label |
| `seed` | random seed of the candidate |
| `x_warmup_raw` | statistic of the warm-up run |
| `y_nowarmup_raw` | statistic of the no-warm-up run |
| `x_plot` | plotted x |
| `y_plot` | vertical jitter position |
| `nowarmup_minus_warmup_plot` | y - x |
| `warmup_higher` | True / count: warm-up scores higher |
| `nowarmup_higher` | True / count: no warm-up scores higher |
| `warmup_selected` | seed selected in the warm-up run |
| `nowarmup_selected` | seed selected in the no-warm-up run |
| `x_source` | source of x |
| `y_source` | source of y |
| `warmup_method_legacy` | legacy id (provenance) |
| `nowarmup_method_legacy` | legacy id (provenance) |

## `data/plot_tables/fig07_feature_ablation_seeds.csv`

180 rows.

| column | description |
|---|---|
| `experiment` | current_benchmark / feature_ablation |
| `dataset` | cohort id: skin_A1B1_6unit, skin_C1D1, SI_C1D1 |
| `method` | public method id (see docs/METHOD_NAMING_MAP.md) |
| `method_legacy` | legacy run identifier of the original scripts (provenance only) |
| `display_label` | public display name |
| `seed` | random seed of the candidate |
| `selected` | True for the candidate selected by the method's training-error rule |
| `selection_criterion` | training-error criterion value of the candidate (or its description) |
| `flipped` | True when the whole-cohort orientation flipped the axis |
| `constant` | True when the axis is constant |
| `krt14__signed_valid__spearman_pooled` | pooled Spearman with the signed KRT14 distance (decided-side spots) |
| `krt14__signed_valid__w1_mean` | mean pairwise W1 on the decided-side spots |
| `neg_w1_mean` | -W1 |
| `n_features` | number of decoder targets (features) |
| `source_file` | original file |
| `source_row` | row in the original file |

## `data/plot_tables/fig07_feature_ablation_selected.csv`

6 rows.

| column | description |
|---|---|
| `experiment` | current_benchmark / feature_ablation |
| `dataset` | cohort id: skin_A1B1_6unit, skin_C1D1, SI_C1D1 |
| `arm` | ablation arm (gene / frac / combined) |
| `method` | public method id (see docs/METHOD_NAMING_MAP.md) |
| `benchmark` | reference family |
| `reference` | reference version |
| `prediction_scale` | scale of the evaluated prediction: global_rank = cohort-wide (average rank - 1)/(N - 1) of the oriented axis; default_minmax = SpaceFold's min-max output |
| `n_spots` | number of spots |
| `n_units` | number of tissue units |
| `n_unit_pairs` | number of unit pairs |
| `raw_spots_in_cohort` | cohort spots |
| `n_features` | number of decoder targets (features) |
| `x_spearman` | selected model's Spearman |
| `y_negative_w1` | -W1 of the selected model |
| `w1_mean` | W1 of the selected model |
| `w1_mean_explicit` | W1 by the second implementation |
| `selected_seed` | seed selected by the training-error rule |
| `n_candidates` | number of candidates |
| `selection_criterion` | training-error criterion value of the candidate (or its description) |
| `selected_value` | criterion value of the selected candidate |
| `input_features` | feature list |
| `encoder` | encoder hidden layers |
| `decoder` | decoder hidden layers |
| `source_file` | original file |
| `source_row` | row in the original file |
| `methods_source` | source of the structure record |
| `method_legacy` | legacy run identifier of the original scripts (provenance only) |
| `display_label` | public display name |

## `data/plot_tables/fig08_krt14_spots.csv`

5280 rows.

| column | description |
|---|---|
| `barcode` | spot barcode prefixed by the slide (slide|barcode) |
| `dataset` | cohort id: skin_A1B1_6unit, skin_C1D1, SI_C1D1 |
| `slide` | slide id |
| `unit` | tissue unit id |
| `x_fullres` | spot x in full-resolution image pixels |
| `y_fullres` | spot y in full-resolution image pixels |
| `d_signed_um` | signed shortest distance to the KRT14 line in micrometres (+ deep, - superficial) |
| `d_unsigned_um` | unsigned distance |
| `side` | deep / superficial / unknown |
| `side_confidence` | annotation confidence class |
| `reference_valid` | True when the signed KRT14 side is decided |
| `nearest_is_open_endpoint` | nearest point is an open end of a line |
| `footprint_may_cross_line` | within 27.5 um of the line (spot radius) |
| `uncertainty_flags` | flags of the signed-distance rules |
| `um_per_fullres_px` | micrometres per full-resolution pixel of the slide |
| `reference_version` | krt14_signed_v1 |
| `x_um` | x in micrometres |
| `y_um` | y in micrometres |
| `in_main_figure_example` | spot in a Figure 8 example unit |
| `main_figure_panel` | Figure 8 panel |
| `distribution_panel` | Figure 8 distribution panel |
| `plotted_in_distribution` | spot drawn in the distribution panel |
| `atlas_page` | Figure 9 page |
| `colour_value_um` | value mapped to colour |
| `colour` | colour mapping name |

## `data/plot_tables/fig08_unit_coverage.csv`

15 rows.

| column | description |
|---|---|
| `unit` | tissue unit id |
| `n_spots` | number of spots |
| `n_reference_valid` | decided-side spots of the unit |
| `n_deep_positive` | spots with positive signed distance |
| `n_superficial_negative` | spots with negative signed distance |
| `n_unknown_NA` | undecided spots |
| `n_open_endpoint` | spots whose nearest point is an open line end |
| `n_near_line_27p5um` | spots within 27.5 um of the line |
| `d_signed_min_um` | minimum signed distance |
| `d_signed_median_um` | median signed distance |
| `d_signed_max_um` | maximum signed distance |
| `dataset` | cohort id: skin_A1B1_6unit, skin_C1D1, SI_C1D1 |

## `data/plot_tables/fig10_vanilla_width_scan_points.csv`

88 rows. Figure 10: one row per cohort x statistic x configuration (9 Vanilla GASTON configurations + the 2 CoSpaceFold lines); values of the selected models read from the benchmark data cache, unchanged from the approved figure table.

| column | description |
|---|---|
| `dataset` | cohort id: skin_A1B1_6unit, skin_C1D1, SI_C1D1 |
| `cohort` | cohort display name |
| `method` | public method id (see docs/METHOD_NAMING_MAP.md) |
| `method_legacy` | legacy run identifier of the original scripts (provenance only) |
| `configuration` | Figure 10 configuration: default_2layer, w64 ... w512, auto_matched; cospacefold_default / cospacefold_auto for the two horizontal lines |
| `configuration_label` | x-axis category of Figure 10 (Default (2-layer), 64 ... 512, Auto-matched) or the baseline name |
| `display_label` | public display name |
| `figure1_id` | number of the same selected model in Figures 1 to 5 (empty for the five widths that appear only in Figure 10) |
| `public_label` | public family label (Vanilla GASTON / CoSpaceFold default / CoSpaceFold auto) |
| `role` | vanilla_default_2layer, vanilla_width_3layer, vanilla_auto_matched, baseline_default, baseline_auto |
| `category_index` | x position in Figure 10 (0 = Default, 1-7 = widths 64-512, 8 = Auto-matched; empty for the baselines) |
| `width` | encoder width w of the three-layer configurations |
| `encoder` | encoder hidden layers |
| `decoder` | decoder hidden layers |
| `n_params` | number of network parameters (registry value) |
| `optimizer_updates` | optimizer updates of every candidate (registry value) |
| `n_candidates` | candidates trained (seeds 0-29) |
| `selected_seed` | seed of the selected model |
| `selection_rule` | rule that locked the selected model (smallest final training criterion among the 30 seeds; cached selection) |
| `selection_criterion` | training criterion as recorded by the original selection script |
| `selected_criterion_value` | criterion of the selected seed |
| `methods_cache_row` | row of the method registry in the benchmark data cache |
| `seed_level_cache_row` | row of the selected seed in the cached seed-level table |
| `metric` | rho = pooled Spearman with the signed KRT14 distance; auroc = mean adjacent-zone AUROC; neg_w1 = -mean pairwise W1 |
| `benchmark` | reference family (krt14, skin_marker, si_marker) |
| `reference` | reference version and spot set |
| `prediction_scale` | global_rank = whole-cohort rank of the oriented axis |
| `source_column` | cached column read (spearman_pooled, pooled_mean_adjacent, fixed_mean4, w1_mean) |
| `value_cached` | cached value (full precision) |
| `display_transform` | none, or negate (W1 shown as -W1) |
| `value_plotted` | plotted value (= value_cached, or -value_cached for W1) |
| `n_spots_mask` | spots entering the statistic (decided-side KRT14 spots for rho and W1 in the skin; labelled spots for the AUROC; all spots in the small intestine) |
| `n_units` | tissue units of the cohort |
| `n_unit_pairs` | unordered unit pairs of the W1 mean |
| `cache_table` | table of the benchmark data cache the value was read from |
| `cache_row` | 0-based row of that cached table |
| `source_file` | original result table (snapshot-relative path) |
| `source_row` | 0-based row in that table |

## `data/plot_tables/fig10_vanilla_width_scan_methods.csv`

33 rows. Figure 10: one row per cohort x configuration (33 models): structures, candidates, optimizer updates and the selected seed.

| column | description |
|---|---|
| `dataset` | cohort id: skin_A1B1_6unit, skin_C1D1, SI_C1D1 |
| `method` | public method id (see docs/METHOD_NAMING_MAP.md) |
| `method_legacy` | legacy run identifier of the original scripts (provenance only) |
| `configuration` | Figure 10 configuration: default_2layer, w64 ... w512, auto_matched; cospacefold_default / cospacefold_auto for the two horizontal lines |
| `configuration_label` | x-axis category of Figure 10 (Default (2-layer), 64 ... 512, Auto-matched) or the baseline name |
| `display_label` | public display name |
| `figure1_id` | number of the same selected model in Figures 1 to 5 (empty for the five widths that appear only in Figure 10) |
| `public_label` | public family label (Vanilla GASTON / CoSpaceFold default / CoSpaceFold auto) |
| `role` | vanilla_default_2layer, vanilla_width_3layer, vanilla_auto_matched, baseline_default, baseline_auto |
| `category_index` | x position in Figure 10 (0 = Default, 1-7 = widths 64-512, 8 = Auto-matched; empty for the baselines) |
| `width` | encoder width w of the three-layer configurations |
| `input` | input of the Vanilla GASTON configurations (official = 5 Poisson GLM-PCA factors + coordinates) |
| `encoder` | encoder hidden layers |
| `decoder` | decoder hidden layers |
| `n_params` | number of network parameters (registry value) |
| `optimizer_updates` | optimizer updates of every candidate (registry value) |
| `optimizer_steps_in_training_criteria` | distinct n_optimizer_steps over the 30 candidates in the training-criteria table |
| `n_candidates` | candidates trained (seeds 0-29) |
| `n_candidate_rows` | candidate rows found in the training-criteria table |
| `selected_seed` | seed of the selected model |
| `selection_criterion` | training criterion as recorded by the original selection script |
| `selected_criterion_value` | criterion of the selected seed |
| `criterion_median_over_30` | median of the criterion over the 30 seeds |
| `argmin_seed_check` | seed with the smallest cached criterion (check: equals selected_seed) |
| `methods_cache_row` | row of the method registry in the benchmark data cache |
| `methods_source_file` | original method-registry table |
| `methods_source_row` | row in that table |
| `seed_level_cache_row` | row of the selected seed in the cached seed-level table |

## `data/results/correlation_summary__used.csv`

36 rows.

| column | description |
|---|---|
| `experiment` | current_benchmark / feature_ablation |
| `dataset` | cohort id: skin_A1B1_6unit, skin_C1D1, SI_C1D1 |
| `benchmark` | reference family |
| `reference` | reference version |
| `prediction_scale` | scale of the evaluated prediction: global_rank = cohort-wide (average rank - 1)/(N - 1) of the oriented axis; default_minmax = SpaceFold's min-max output |
| `row` | row in the page |
| `method` | public method id (see docs/METHOD_NAMING_MAP.md) |
| `in_main12` | membership flag of the original table |
| `is_main_reference` | membership flag of the original table |
| `n_spots` | number of spots |
| `n_units` | number of tissue units |
| `pooled_valid` | pooled statistic defined |
| `pooled_NA_reason` | reason when the pooled statistic is NA |
| `spearman_pooled` | pooled Spearman correlation (prediction rank vs unranked reference) |
| `pearson_pooled` | pooled Pearson correlation (original table; not plotted) |
| `spearman_pooled_explicit` | cross-check difference between two implementations (expected ~0) |
| `pearson_pooled_explicit` | cross-check difference between two implementations (expected ~0) |
| `spearman_unit_mean` | within-unit statistic summary of the original table (not plotted) |
| `spearman_unit_mean_explicit` | cross-check difference between two implementations (expected ~0) |
| `n_valid_units_spearman` | within-unit statistic summary of the original table (not plotted) |
| `unit_mean_spearman_covers_all_units` | equal-weight mean over units of spearman_covers_all_units |
| `n_units_negative_spearman` | within-unit statistic summary of the original table (not plotted) |
| `units_negative_spearman` | within-unit statistic summary of the original table (not plotted) |
| `neg_units_spearman` | within-unit statistic summary of the original table (not plotted) |
| `spearman_unit_min` | within-unit statistic summary of the original table (not plotted) |
| `spearman_unit_min_unit` | within-unit statistic summary of the original table (not plotted) |
| `spearman_unit_max` | within-unit statistic summary of the original table (not plotted) |
| `spearman_unit_max_unit` | within-unit statistic summary of the original table (not plotted) |
| `pearson_unit_mean` | within-unit statistic summary of the original table (not plotted) |
| `pearson_unit_mean_explicit` | cross-check difference between two implementations (expected ~0) |
| `n_valid_units_pearson` | within-unit statistic summary of the original table (not plotted) |
| `unit_mean_pearson_covers_all_units` | equal-weight mean over units of pearson_covers_all_units |
| `n_units_negative_pearson` | within-unit statistic summary of the original table (not plotted) |
| `units_negative_pearson` | within-unit statistic summary of the original table (not plotted) |
| `neg_units_pearson` | within-unit statistic summary of the original table (not plotted) |
| `pearson_unit_min` | within-unit statistic summary of the original table (not plotted) |
| `pearson_unit_min_unit` | within-unit statistic summary of the original table (not plotted) |
| `pearson_unit_max` | within-unit statistic summary of the original table (not plotted) |
| `pearson_unit_max_unit` | within-unit statistic summary of the original table (not plotted) |
| `invalid_units` | within-unit statistic summary of the original table (not plotted) |
| `n_pairs` | number of unit pairs |
| `w1_mean` | W1 of the selected model |
| `w1_mean_explicit` | W1 by the second implementation |
| `w1_max_pair` | W1 summary of the original table |
| `w1_max` | W1 summary of the original table |
| `scale_description` | description of the prediction scale |
| `source_file` | original file |
| `source_row` | row in the original file |
| `arm` | ablation arm (gene / frac / combined) |
| `n_features` | number of decoder targets (features) |
| `is_primary_reference` | membership flag of the original table |
| `is_primary_scale` | membership flag of the original table |
| `method_legacy` | legacy run identifier of the original scripts (provenance only) |
| `display_label` | public display name |

## `data/results/seed_level_metrics__used.csv`

960 rows.

| column | description |
|---|---|
| `experiment` | current_benchmark / feature_ablation |
| `dataset` | cohort id: skin_A1B1_6unit, skin_C1D1, SI_C1D1 |
| `method` | public method id (see docs/METHOD_NAMING_MAP.md) |
| `method_legacy` | legacy run identifier of the original scripts (provenance only) |
| `display_label` | public display name |
| `seed` | random seed of the candidate |
| `lasso` | Multi-GASTON lasso value (NaN otherwise) |
| `selected` | True for the candidate selected by the method's training-error rule |
| `selection_criterion` | training-error criterion value of the candidate (or its description) |
| `flipped` | True when the whole-cohort orientation flipped the axis |
| `constant` | True when the axis is constant |
| `krt14__signed_valid__spearman_pooled` | pooled Spearman with the signed KRT14 distance (decided-side spots) |
| `krt14__signed_valid__w1_mean` | mean pairwise W1 on the decided-side spots |
| `si_marker__zc__w1_mean` | W1 of the selected model |
| `si_marker__AUC1v2` | directed AUROC zone 1 < 2 |
| `si_marker__AUC2v3` | zone 2 < 3 |
| `si_marker__AUC3v4` | zone 3 < 4 |
| `si_marker__AUC4v5` | zone 4 < 5 |
| `si_marker__fixed_mean4` | equal-weight mean of the four pairs (NA unless all four formal) |
| `n_features` | number of decoder targets (features) |
| `source_file` | original file |
| `source_row` | row in the original file |

## `data/results/selection_records.csv`

36 rows.

| column | description |
|---|---|
| `experiment` | current_benchmark / feature_ablation |
| `dataset` | cohort id: skin_A1B1_6unit, skin_C1D1, SI_C1D1 |
| `method` | public method id (see docs/METHOD_NAMING_MAP.md) |
| `family` | method family |
| `input` | model input |
| `encoder` | encoder hidden layers |
| `decoder` | decoder hidden layers |
| `n_params` | number of trainable parameters of the structure |
| `optimizer_updates` | number of optimizer updates |
| `n_candidates` | number of candidates |
| `selected_seed` | seed selected by the training-error rule |
| `selected_lasso` | lasso value of the selected Multi-GASTON candidate |
| `selection_criterion` | training-error criterion value of the candidate (or its description) |
| `selected_value` | criterion value of the selected candidate |
| `criterion_median_over_candidates` | median of the training criterion over the candidates |
| `flipped_whole_dataset` | orientation flip of the selected axis |
| `n_features` | number of decoder targets (features) |
| `prediction_scale_current` | scale used in the current figures |
| `in_main12` | membership flag of the original table |
| `in_main8` | membership flag of the original table |
| `main8_id` | number in Figure 1 (1-8) |
| `main8_order` | row order in the figures |
| `colour` | colour mapping name |
| `marker` | matplotlib marker |
| `output_convention` | orientation / rank convention |
| `source_file` | original file |
| `source_row` | row in the original file |
| `method_legacy` | legacy run identifier of the original scripts (provenance only) |
| `display_label` | public display name |

## `data/results/si_auroc_summary__used.csv`

10 rows.

| column | description |
|---|---|
| `experiment` | current_benchmark / feature_ablation |
| `dataset` | cohort id: skin_A1B1_6unit, skin_C1D1, SI_C1D1 |
| `row` | row in the page |
| `method` | public method id (see docs/METHOD_NAMING_MAP.md) |
| `in_main12` | membership flag of the original table |
| `prediction_scale` | scale of the evaluated prediction: global_rank = cohort-wide (average rank - 1)/(N - 1) of the oriented axis; default_minmax = SpaceFold's min-max output |
| `AUC1v2` | directed AUROC zone 1 < 2 |
| `AUC2v3` | zone 2 < 3 |
| `AUC3v4` | zone 3 < 4 |
| `AUC4v5` | zone 4 < 5 |
| `fixed_mean4` | equal-weight mean of the four pairs (NA unless all four formal) |
| `min4` | minimum of the four |
| `min4_boundary` | pair of the minimum |
| `n_boundaries_scored` | formal pairs |
| `unit_macro_valid_units_AUC1v2` | per-unit (macro) summary: unit_macro_valid_units_AUC1v2 |
| `unit_macro_valid_units_n_1v2` | per-unit (macro) summary: unit_macro_valid_units_n_1v2 |
| `unit_macro_valid_units_excluded_1v2` | per-unit (macro) summary: unit_macro_valid_units_excluded_1v2 |
| `unit_macro_valid_units_AUC2v3` | per-unit (macro) summary: unit_macro_valid_units_AUC2v3 |
| `unit_macro_valid_units_n_2v3` | per-unit (macro) summary: unit_macro_valid_units_n_2v3 |
| `unit_macro_valid_units_excluded_2v3` | per-unit (macro) summary: unit_macro_valid_units_excluded_2v3 |
| `unit_macro_valid_units_AUC3v4` | per-unit (macro) summary: unit_macro_valid_units_AUC3v4 |
| `unit_macro_valid_units_n_3v4` | per-unit (macro) summary: unit_macro_valid_units_n_3v4 |
| `unit_macro_valid_units_excluded_3v4` | per-unit (macro) summary: unit_macro_valid_units_excluded_3v4 |
| `unit_macro_valid_units_AUC4v5` | per-unit (macro) summary: unit_macro_valid_units_AUC4v5 |
| `unit_macro_valid_units_n_4v5` | per-unit (macro) summary: unit_macro_valid_units_n_4v5 |
| `unit_macro_valid_units_excluded_4v5` | per-unit (macro) summary: unit_macro_valid_units_excluded_4v5 |
| `complete4_n_units` | per-unit (macro) summary: complete4_n_units |
| `complete4_excluded_units` | per-unit (macro) summary: complete4_excluded_units |
| `complete4_mean_fixed_mean4` | per-unit (macro) summary: complete4_mean_fixed_mean4 |
| `complete4_mean_min4` | per-unit (macro) summary: complete4_mean_min4 |
| `auroc_note` | note on the AUROC scale invariance |
| `source_file` | original file |
| `source_row` | row in the original file |
| `arm` | ablation arm (gene / frac / combined) |
| `method_legacy` | legacy run identifier of the original scripts (provenance only) |
| `display_label` | public display name |

## `data/results/skin_auroc_summary__used.csv`

20 rows.

| column | description |
|---|---|
| `experiment` | current_benchmark / feature_ablation |
| `dataset` | cohort id: skin_A1B1_6unit, skin_C1D1, SI_C1D1 |
| `row` | row in the page |
| `method` | public method id (see docs/METHOD_NAMING_MAP.md) |
| `in_main12` | membership flag of the original table |
| `in_main13` | membership flag of the original table |
| `prediction_scale` | scale of the evaluated prediction: global_rank = cohort-wide (average rank - 1)/(N - 1) of the oriented axis; default_minmax = SpaceFold's min-max output |
| `labels_version` | label rule version |
| `modules` | modules used |
| `pairs` | pairs used |
| `mean_name` | name of the mean |
| `mean_weights` | weights |
| `AUROC_E<D` | directed AUROC of the pair E<D (later zone positive) |
| `AUROC_D<A` | directed AUROC of the pair D<A (later zone positive) |
| `n_low_E<D` | spots of the earlier zone of pair E<D |
| `n_low_D<A` | spots of the earlier zone of pair D<A |
| `n_high_E<D` | spots of the later zone of pair E<D |
| `n_high_D<A` | spots of the later zone of pair D<A |
| `valid_E<D` | pair E<D formal (>= 10 spots per side) |
| `valid_D<A` | pair D<A formal (>= 10 spots per side) |
| `pooled_mean_adjacent` | equal-weight mean of the skin pairs (pooled) |
| `pooled_mean_valid` | all pairs formal |
| `unit_mean_complete` | equal-weight mean over units of complete |
| `n_complete_units` | number of units with every pair formal |
| `n_units` | number of tissue units |
| `complete_units` | units with every pair formal |
| `excluded_units` | units excluded from the unit mean, with the reason |
| `unit_mean_E<D` | equal-weight mean over units of E<D |
| `unit_mean_D<A` | equal-weight mean over units of D<A |
| `unit_mean_E<D_n_units` | equal-weight mean over units of E<D_n_units |
| `unit_mean_D<A_n_units` | equal-weight mean over units of D<A_n_units |
| `n_labelled_spots` | labelled spots |
| `n_uncertain_spots` | spots labelled uncertain |
| `n_spots` | number of spots |
| `max_abs_diff_pairs_vs_sklearn` | cross-check difference between two implementations (expected ~0) |
| `max_abs_diff_pairs_vs_ranksum` | cross-check difference between two implementations (expected ~0) |
| `AUROC_A<M` | directed AUROC of the pair A<M (later zone positive) |
| `n_low_A<M` | spots of the earlier zone of pair A<M |
| `n_high_A<M` | spots of the later zone of pair A<M |
| `valid_A<M` | pair A<M formal (>= 10 spots per side) |
| `unit_mean_A<M` | equal-weight mean over units of A<M |
| `unit_mean_A<M_n_units` | equal-weight mean over units of A<M_n_units |
| `source_file` | original file |
| `source_row` | row in the original file |
| `arm` | ablation arm (gene / frac / combined) |
| `n_features` | number of decoder targets (features) |
| `oriented_vs_rank_max_abs_diff` | max |AUROC(oriented) - AUROC(rank)| (expected 0) |
| `method_legacy` | legacy run identifier of the original scripts (provenance only) |
| `display_label` | public display name |

## `data/results/skin_candidate_auroc.csv`

520 rows.

| column | description |
|---|---|
| `dataset` | cohort id: skin_A1B1_6unit, skin_C1D1, SI_C1D1 |
| `method` | public method id (see docs/METHOD_NAMING_MAP.md) |
| `candidate_index` | candidate position in the pool |
| `seed` | random seed of the candidate |
| `lasso` | Multi-GASTON lasso value (NaN otherwise) |
| `selection_criterion` | training-error criterion value of the candidate (or its description) |
| `flipped` | True when the whole-cohort orientation flipped the axis |
| `selected` | True for the candidate selected by the method's training-error rule |
| `AUROC_E<D` | directed AUROC of the pair E<D (later zone positive) |
| `n_low_E<D` | spots of the earlier zone of pair E<D |
| `n_high_E<D` | spots of the later zone of pair E<D |
| `valid_E<D` | pair E<D formal (>= 10 spots per side) |
| `ranksum_abs_diff_E<D` | cross-check difference between two implementations (expected ~0) |
| `rank_vs_oriented_abs_diff_E<D` | cross-check difference between two implementations (expected ~0) |
| `AUROC_D<A` | directed AUROC of the pair D<A (later zone positive) |
| `n_low_D<A` | spots of the earlier zone of pair D<A |
| `n_high_D<A` | spots of the later zone of pair D<A |
| `valid_D<A` | pair D<A formal (>= 10 spots per side) |
| `ranksum_abs_diff_D<A` | cross-check difference between two implementations (expected ~0) |
| `rank_vs_oriented_abs_diff_D<A` | cross-check difference between two implementations (expected ~0) |
| `pooled_mean_adjacent` | equal-weight mean of the skin pairs (pooled) |
| `pooled_mean_valid` | all pairs formal |
| `n_valid_pairs` | number of formal pairs |
| `mean_name` | name of the mean |
| `mean_weights` | weights |
| `pairs` | pairs used |
| `min_side` | minimum spots per side |
| `n_labelled_spots` | labelled spots |
| `n_uncertain_spots` | spots labelled uncertain |
| `n_spots` | number of spots |
| `labels_version` | label rule version |
| `labels_source` | source of the zone labels (provenance) |
| `labels_source_sha256` | its sha256 |
| `score` | frozen axis used as score (provenance description) |
| `seed_pools_sha256` | sha256 of the frozen candidate pool file (provenance) |
| `AUROC_A<M` | directed AUROC of the pair A<M (later zone positive) |
| `n_low_A<M` | spots of the earlier zone of pair A<M |
| `n_high_A<M` | spots of the later zone of pair A<M |
| `valid_A<M` | pair A<M formal (>= 10 spots per side) |
| `ranksum_abs_diff_A<M` | cross-check difference between two implementations (expected ~0) |
| `rank_vs_oriented_abs_diff_A<M` | cross-check difference between two implementations (expected ~0) |
| `method_legacy` | legacy run identifier of the original scripts (provenance only) |
| `display_label` | public display name |

## `data/results/spacefold_global_rank_summary.csv`

3 rows.

| column | description |
|---|---|
| `dataset` | cohort id: skin_A1B1_6unit, skin_C1D1, SI_C1D1 |
| `benchmark` | reference family |
| `reference` | reference version |
| `prediction_scale` | scale of the evaluated prediction: global_rank = cohort-wide (average rank - 1)/(N - 1) of the oriented axis; default_minmax = SpaceFold's min-max output |
| `method` | public method id (see docs/METHOD_NAMING_MAP.md) |
| `n_spots` | number of spots |
| `n_units` | number of tissue units |
| `spearman_pooled` | pooled Spearman correlation (prediction rank vs unranked reference) |
| `pearson_pooled` | pooled Pearson correlation (original table; not plotted) |
| `n_pairs` | number of unit pairs |
| `w1_mean` | W1 of the selected model |
| `w1_mean_explicit` | W1 by the second implementation |
| `method_legacy` | legacy run identifier of the original scripts (provenance only) |
| `display_label` | public display name |

## `figures/data/Figure01_benchmark_summary_pareto__points_AB.csv`

16 rows.

| column | description |
|---|---|
| `panel` | figure panel letter |
| `dataset` | cohort id: skin_A1B1_6unit, skin_C1D1, SI_C1D1 |
| `cohort` | cohort display name |
| `id` | figure-1 method number (1-8) |
| `method` | public method id (see docs/METHOD_NAMING_MAP.md) |
| `method_legacy` | legacy run identifier of the original scripts (provenance only) |
| `display_label` | public display name |
| `prediction_scale` | scale of the evaluated prediction: global_rank = cohort-wide (average rank - 1)/(N - 1) of the oriented axis; default_minmax = SpaceFold's min-max output |
| `krt14_spearman` | pooled Spearman correlation between the prediction and the signed KRT14 distance over the decided-side spots |
| `mean_adjacent_auroc` | equal-weight mean of the directed adjacent-zone AUROCs (zone-marker labels) |
| `w1_mean_allrank` | equal-weight mean over unit pairs of the Wasserstein-1 distance between the units' global-rank distributions (decided-side spots) |
| `x_auroc` | x coordinate of Figure 1 A/B (= mean_adjacent_auroc) |
| `y_krt14_spearman` | y coordinate (= krt14_spearman) |
| `z_neg_w1` | third objective (= -w1_mean_allrank) |
| `x_direction` | direction in which the objective improves |
| `y_direction` | idem |
| `z_direction` | idem |
| `on_frontier_3d` | True when no other method dominates on the three objectives |
| `n_dominators_3d` | number of dominating methods |
| `dominated_by_ids_3d` | ids of the dominating methods |
| `krt14_n_spots` | number of decided-side spots used by Spearman and W1 |
| `auroc_n_labelled_spots` | number of labelled spots used by the AUROC |
| `auroc_pairs` | adjacent pairs |
| `w1_n_unit_pairs` | number of unit pairs |
| `w1_n_spots` | spots entering W1 |
| `prediction_scale_default_version` | scale of the earlier default-scale version of the same table (provenance) |
| `w1_mean_default_version` | W1 of that version (provenance) |

## `figures/data/Figure01_benchmark_summary_pareto__points_CD.csv`

16 rows.

| column | description |
|---|---|
| `panel` | figure panel letter |
| `dataset` | cohort id: skin_A1B1_6unit, skin_C1D1, SI_C1D1 |
| `id` | figure-1 method number (1-8) |
| `method` | public method id (see docs/METHOD_NAMING_MAP.md) |
| `method_legacy` | legacy run identifier of the original scripts (provenance only) |
| `display_label` | public display name |
| `n_cohort` | cohort spots |
| `n_valid` | decided-side spots |
| `n_units` | number of tissue units |
| `n_pairs` | number of unit pairs |
| `unranked_min` | minimum of the oriented unranked prediction over the cohort |
| `unranked_max` | maximum |
| `unranked_span` | max - min |
| `valid_min` | minimum over the decided-side spots |
| `valid_max` | maximum over the decided-side spots |
| `span_zero_flag` | True if the span is zero (constant prediction) |
| `w1_unranked` | W1 on the raw oriented scale (not comparable across methods) |
| `w1_global_minmax` | W1 after the cohort-wide linear min-max map of the oriented prediction |
| `w1_global_rank` | W1 on the global rank |
| `delta_rank_minus_minmax` | w1_global_rank - w1_global_minmax |
| `relative_change_vs_minmax_pct` | 100 x delta / w1_global_minmax |
| `unranked_scale_note` | note on the raw scale |
| `w1_rank_source` | source of the rank W1 value |
| `x` | plotted x value |
| `y` | plotted y value |

## `figures/data/Figure02_native_axes_skin_A1B1__metrics.csv`

8 rows.

| column | description |
|---|---|
| `method` | public method id (see docs/METHOD_NAMING_MAP.md) |
| `dataset` | cohort id: skin_A1B1_6unit, skin_C1D1, SI_C1D1 |
| `id` | figure-1 method number (1-8) |
| `prediction_scale` | scale of the evaluated prediction: global_rank = cohort-wide (average rank - 1)/(N - 1) of the oriented axis; default_minmax = SpaceFold's min-max output |
| `spearman_pooled` | pooled Spearman correlation (prediction rank vs unranked reference) |
| `n_spots` | number of spots |
| `n_spots_cache` | same count in the benchmark cache (consistency) |
| `source_column` | column of the frozen axes file that was plotted |
| `axis_min` | minimum of the plotted axis |
| `axis_max` | maximum of the plotted axis |
| `method_legacy` | legacy run identifier of the original scripts (provenance only) |
| `display_label` | public display name |

## `figures/data/Figure03_native_axes_skin_C1D1__metrics.csv`

8 rows.

| column | description |
|---|---|
| `method` | public method id (see docs/METHOD_NAMING_MAP.md) |
| `dataset` | cohort id: skin_A1B1_6unit, skin_C1D1, SI_C1D1 |
| `id` | figure-1 method number (1-8) |
| `prediction_scale` | scale of the evaluated prediction: global_rank = cohort-wide (average rank - 1)/(N - 1) of the oriented axis; default_minmax = SpaceFold's min-max output |
| `spearman_pooled` | pooled Spearman correlation (prediction rank vs unranked reference) |
| `n_spots` | number of spots |
| `n_spots_cache` | same count in the benchmark cache (consistency) |
| `source_column` | column of the frozen axes file that was plotted |
| `axis_min` | minimum of the plotted axis |
| `axis_max` | maximum of the plotted axis |
| `method_legacy` | legacy run identifier of the original scripts (provenance only) |
| `display_label` | public display name |

## `figures/data/Figure04_small_intestine_auroc_spatial__auroc_values.csv`

40 rows.

| column | description |
|---|---|
| `id` | figure-1 method number (1-8) |
| `method` | public method id (see docs/METHOD_NAMING_MAP.md) |
| `column` | column in the page / AUROC column id |
| `column_name` | AUROC column label |
| `value` | statistic value |
| `source_file` | original file |
| `source_column` | column of the frozen axes file that was plotted |
| `prediction_scale` | scale of the evaluated prediction: global_rank = cohort-wide (average rank - 1)/(N - 1) of the oriented axis; default_minmax = SpaceFold's min-max output |
| `n_spots` | number of spots |
| `n_units` | number of tissue units |
| `definition` | definition of the statistic |
| `method_legacy` | legacy run identifier of the original scripts (provenance only) |
| `display_label` | public display name |

## `figures/data/Figure05_warmup_all_candidates__points.csv`

2088 rows.

| column | description |
|---|---|
| `panel` | figure panel letter |
| `metric` | statistic id: rho = KRT14 Spearman, auroc = mean adjacent AUROC, negw1 = -W1 |
| `metric_label` | statistic label |
| `dataset` | cohort id: skin_A1B1_6unit, skin_C1D1, SI_C1D1 |
| `n_units` | number of tissue units |
| `row_index` | row position in Figure 5 |
| `row_id` | row label (1, 2, 1-, 2-, 3 ... 8) |
| `method` | public method id (see docs/METHOD_NAMING_MAP.md) |
| `kind` | warmup / nowarmup / vanilla / mg / spacefold |
| `seed` | random seed of the candidate |
| `lasso` | Multi-GASTON lasso value (NaN otherwise) |
| `selected` | True for the candidate selected by the method's training-error rule |
| `candidate_type` | seed_candidate / single_solution |
| `raw_value` | statistic value |
| `plot_value` | plotted value (negw1: -W1) |
| `y_plot` | vertical jitter position |
| `prediction_scale` | scale of the evaluated prediction: global_rank = cohort-wide (average rank - 1)/(N - 1) of the oriented axis; default_minmax = SpaceFold's min-max output |
| `source` | source table and row of the value |
| `method_legacy` | legacy run identifier of the original scripts (provenance only) |
| `display_label` | public display name |

## `figures/data/Figure06_warmup_paired_default_structure__counts.csv`

8 rows.

| column | description |
|---|---|
| `panel` | figure panel letter |
| `structure` | hidden-layer structure of the pair |
| `warmup_method` | public id of the warm-up run |
| `nowarmup_method` | public id of the no-warm-up run |
| `dataset` | cohort id: skin_A1B1_6unit, skin_C1D1, SI_C1D1 |
| `metric` | statistic id: rho = KRT14 Spearman, auroc = mean adjacent AUROC, negw1 = -W1 |
| `metric_label` | statistic label |
| `n` | number of pairs |
| `warmup_higher` | True / count: warm-up scores higher |
| `nowarmup_higher` | True / count: no warm-up scores higher |
| `ties` | count of exact ties |
| `warmup_selected_seed` | selected seed of the warm-up run |
| `nowarmup_selected_seed` | selected seed of the no-warm-up run |
| `same_selected_seed` | True when both rules selected the same seed |
| `x_source` | source of x |
| `y_source` | source of y |

## `figures/data/Figure06_warmup_paired_default_structure__pairs.csv`

240 rows.

| column | description |
|---|---|
| `panel` | figure panel letter |
| `structure` | hidden-layer structure of the pair |
| `warmup_method` | public id of the warm-up run |
| `nowarmup_method` | public id of the no-warm-up run |
| `dataset` | cohort id: skin_A1B1_6unit, skin_C1D1, SI_C1D1 |
| `metric` | statistic id: rho = KRT14 Spearman, auroc = mean adjacent AUROC, negw1 = -W1 |
| `metric_label` | statistic label |
| `seed` | random seed of the candidate |
| `x_warmup_raw` | statistic of the warm-up run |
| `y_nowarmup_raw` | statistic of the no-warm-up run |
| `x_plot` | plotted x |
| `y_plot` | vertical jitter position |
| `nowarmup_minus_warmup_plot` | y - x |
| `warmup_higher` | True / count: warm-up scores higher |
| `nowarmup_higher` | True / count: no warm-up scores higher |
| `warmup_selected` | seed selected in the warm-up run |
| `nowarmup_selected` | seed selected in the no-warm-up run |
| `x_source` | source of x |
| `y_source` | source of y |
| `warmup_method_legacy` | legacy id (provenance) |
| `nowarmup_method_legacy` | legacy id (provenance) |

## `figures/data/Figure07_feature_ablation_all_seeds__seeds.csv`

180 rows.

| column | description |
|---|---|
| `experiment` | current_benchmark / feature_ablation |
| `dataset` | cohort id: skin_A1B1_6unit, skin_C1D1, SI_C1D1 |
| `method` | public method id (see docs/METHOD_NAMING_MAP.md) |
| `method_legacy` | legacy run identifier of the original scripts (provenance only) |
| `display_label` | public display name |
| `seed` | random seed of the candidate |
| `selected` | True for the candidate selected by the method's training-error rule |
| `selection_criterion` | training-error criterion value of the candidate (or its description) |
| `flipped` | True when the whole-cohort orientation flipped the axis |
| `constant` | True when the axis is constant |
| `krt14__signed_valid__spearman_pooled` | pooled Spearman with the signed KRT14 distance (decided-side spots) |
| `krt14__signed_valid__w1_mean` | mean pairwise W1 on the decided-side spots |
| `neg_w1_mean` | -W1 |
| `n_features` | number of decoder targets (features) |
| `source_file` | original file |
| `source_row` | row in the original file |

## `figures/data/Figure07_feature_ablation_all_seeds__selected_summary.csv`

12 rows.

| column | description |
|---|---|
| `panel` | figure panel letter |
| `dataset` | cohort id: skin_A1B1_6unit, skin_C1D1, SI_C1D1 |
| `method` | public method id (see docs/METHOD_NAMING_MAP.md) |
| `metric` | statistic id: rho = KRT14 Spearman, auroc = mean adjacent AUROC, negw1 = -W1 |
| `selected_seed` | seed selected by the training-error rule |
| `selected_value` | criterion value of the selected candidate |
| `seed_min` | minimum over the seeds |
| `seed_max` | maximum over the seeds |
| `seed_median` | median over the seeds |
| `n_seeds` | number of seeds |

## `figures/data/Figure08_krt14_reference__unit_coverage.csv`

15 rows.

| column | description |
|---|---|
| `unit` | tissue unit id |
| `n_spots` | number of spots |
| `n_reference_valid` | decided-side spots of the unit |
| `n_deep_positive` | spots with positive signed distance |
| `n_superficial_negative` | spots with negative signed distance |
| `n_unknown_NA` | undecided spots |
| `n_open_endpoint` | spots whose nearest point is an open line end |
| `n_near_line_27p5um` | spots within 27.5 um of the line |
| `d_signed_min_um` | minimum signed distance |
| `d_signed_median_um` | median signed distance |
| `d_signed_max_um` | maximum signed distance |
| `dataset` | cohort id: skin_A1B1_6unit, skin_C1D1, SI_C1D1 |

## `figures/data/Figure10_vanilla_gaston_architecture_scan__points.csv`

88 rows. The exact table plotted by code/plotting/fig10_vanilla_width_scan.py (same rows and columns as data/plot_tables/fig10_vanilla_width_scan_points.csv).

| column | description |
|---|---|
| `dataset` | cohort id: skin_A1B1_6unit, skin_C1D1, SI_C1D1 |
| `cohort` | cohort display name |
| `method` | public method id (see docs/METHOD_NAMING_MAP.md) |
| `method_legacy` | legacy run identifier of the original scripts (provenance only) |
| `configuration` | Figure 10 configuration: default_2layer, w64 ... w512, auto_matched; cospacefold_default / cospacefold_auto for the two horizontal lines |
| `configuration_label` | x-axis category of Figure 10 (Default (2-layer), 64 ... 512, Auto-matched) or the baseline name |
| `display_label` | public display name |
| `figure1_id` | number of the same selected model in Figures 1 to 5 (empty for the five widths that appear only in Figure 10) |
| `public_label` | public family label (Vanilla GASTON / CoSpaceFold default / CoSpaceFold auto) |
| `role` | vanilla_default_2layer, vanilla_width_3layer, vanilla_auto_matched, baseline_default, baseline_auto |
| `category_index` | x position in Figure 10 (0 = Default, 1-7 = widths 64-512, 8 = Auto-matched; empty for the baselines) |
| `width` | encoder width w of the three-layer configurations |
| `encoder` | encoder hidden layers |
| `decoder` | decoder hidden layers |
| `n_params` | number of network parameters (registry value) |
| `optimizer_updates` | optimizer updates of every candidate (registry value) |
| `n_candidates` | candidates trained (seeds 0-29) |
| `selected_seed` | seed of the selected model |
| `selection_rule` | rule that locked the selected model (smallest final training criterion among the 30 seeds; cached selection) |
| `selection_criterion` | training criterion as recorded by the original selection script |
| `selected_criterion_value` | criterion of the selected seed |
| `methods_cache_row` | row of the method registry in the benchmark data cache |
| `seed_level_cache_row` | row of the selected seed in the cached seed-level table |
| `metric` | rho = pooled Spearman with the signed KRT14 distance; auroc = mean adjacent-zone AUROC; neg_w1 = -mean pairwise W1 |
| `benchmark` | reference family (krt14, skin_marker, si_marker) |
| `reference` | reference version and spot set |
| `prediction_scale` | global_rank = whole-cohort rank of the oriented axis |
| `source_column` | cached column read (spearman_pooled, pooled_mean_adjacent, fixed_mean4, w1_mean) |
| `value_cached` | cached value (full precision) |
| `display_transform` | none, or negate (W1 shown as -W1) |
| `value_plotted` | plotted value (= value_cached, or -value_cached for W1) |
| `n_spots_mask` | spots entering the statistic (decided-side KRT14 spots for rho and W1 in the skin; labelled spots for the AUROC; all spots in the small intestine) |
| `n_units` | tissue units of the cohort |
| `n_unit_pairs` | unordered unit pairs of the W1 mean |
| `cache_table` | table of the benchmark data cache the value was read from |
| `cache_row` | 0-based row of that cached table |
| `source_file` | original result table (snapshot-relative path) |
| `source_row` | 0-based row in that table |

## `data/benchmark_inputs/axes__SI_C1D1.npz`

| key | shape | dtype | description |
|---|---|---|---|
| `barcode` | (4269,) | object | spot barcodes (slide|barcode), cohort order |
| `unit` | (4269,) | object | tissue unit per spot |
| `slide` | (4269,) | object | slide per spot |
| `x_fullres` | (4269,) | float64 | x pixel |
| `y_fullres` | (4269,) | float64 | y pixel |
| `orient_ref` | (4269,) | float64 | frozen orientation fraction per spot (skin: Suprabasal; SI: top zone enterocyte) |
| `oriented__cospacefold_default` | (4269,) | float64 | oriented (at most one whole-cohort flip) unranked axis of the selected model of cospacefold_default |
| `rank__cospacefold_default` | (4269,) | float64 | global rank (average rank - 1)/(N - 1) of the oriented axis of cospacefold_default |
| `oriented__cospacefold_auto` | (4269,) | float64 | oriented (at most one whole-cohort flip) unranked axis of the selected model of cospacefold_auto |
| `rank__cospacefold_auto` | (4269,) | float64 | global rank (average rank - 1)/(N - 1) of the oriented axis of cospacefold_auto |
| `oriented__vanilla_gaston_default` | (4269,) | float64 | oriented (at most one whole-cohort flip) unranked axis of the selected model of vanilla_gaston_default |
| `rank__vanilla_gaston_default` | (4269,) | float64 | global rank (average rank - 1)/(N - 1) of the oriented axis of vanilla_gaston_default |
| `oriented__vanilla_gaston_cospacefold_default_structure` | (4269,) | float64 | oriented (at most one whole-cohort flip) unranked axis of the selected model of vanilla_gaston_cospacefold_default_structure |
| `rank__vanilla_gaston_cospacefold_default_structure` | (4269,) | float64 | global rank (average rank - 1)/(N - 1) of the oriented axis of vanilla_gaston_cospacefold_default_structure |
| `oriented__vanilla_gaston_cospacefold_auto_structure` | (4269,) | float64 | oriented (at most one whole-cohort flip) unranked axis of the selected model of vanilla_gaston_cospacefold_auto_structure |
| `rank__vanilla_gaston_cospacefold_auto_structure` | (4269,) | float64 | global rank (average rank - 1)/(N - 1) of the oriented axis of vanilla_gaston_cospacefold_auto_structure |
| `oriented__vanilla_gaston_oversized_512x3` | (4269,) | float64 | oriented (at most one whole-cohort flip) unranked axis of the selected model of vanilla_gaston_oversized_512x3 |
| `rank__vanilla_gaston_oversized_512x3` | (4269,) | float64 | global rank (average rank - 1)/(N - 1) of the oriented axis of vanilla_gaston_oversized_512x3 |
| `oriented__multi_gaston_author_input` | (4269,) | float64 | oriented (at most one whole-cohort flip) unranked axis of the selected model of multi_gaston_author_input |
| `rank__multi_gaston_author_input` | (4269,) | float64 | global rank (average rank - 1)/(N - 1) of the oriented axis of multi_gaston_author_input |
| `oriented__spacefold_default` | (4269,) | float64 | oriented (at most one whole-cohort flip) unranked axis of the selected model of spacefold_default |
| `rank__spacefold_default` | (4269,) | float64 | global rank (average rank - 1)/(N - 1) of the oriented axis of spacefold_default |
| `spacefold_flipped` | () | bool | whether SpaceFold's raw min-max axis was flipped by the whole-cohort orientation rule |
| `spacefold_default_minmax` | (4269,) | float64 | SpaceFold's raw default min-max output BEFORE the orientation flip (oriented__spacefold_default = the oriented version plotted in the figures; equal when spacefold_flipped is False) |

## `data/benchmark_inputs/axes__skin_A1B1_6unit.npz`

| key | shape | dtype | description |
|---|---|---|---|
| `barcode` | (1392,) | object | spot barcodes (slide|barcode), cohort order |
| `unit` | (1392,) | object | tissue unit per spot |
| `slide` | (1392,) | object | slide per spot |
| `x_fullres` | (1392,) | float64 | x pixel |
| `y_fullres` | (1392,) | float64 | y pixel |
| `orient_ref` | (1392,) | float64 | frozen orientation fraction per spot (skin: Suprabasal; SI: top zone enterocyte) |
| `oriented__cospacefold_default` | (1392,) | float64 | oriented (at most one whole-cohort flip) unranked axis of the selected model of cospacefold_default |
| `rank__cospacefold_default` | (1392,) | float64 | global rank (average rank - 1)/(N - 1) of the oriented axis of cospacefold_default |
| `oriented__cospacefold_auto` | (1392,) | float64 | oriented (at most one whole-cohort flip) unranked axis of the selected model of cospacefold_auto |
| `rank__cospacefold_auto` | (1392,) | float64 | global rank (average rank - 1)/(N - 1) of the oriented axis of cospacefold_auto |
| `oriented__vanilla_gaston_default` | (1392,) | float64 | oriented (at most one whole-cohort flip) unranked axis of the selected model of vanilla_gaston_default |
| `rank__vanilla_gaston_default` | (1392,) | float64 | global rank (average rank - 1)/(N - 1) of the oriented axis of vanilla_gaston_default |
| `oriented__vanilla_gaston_cospacefold_default_structure` | (1392,) | float64 | oriented (at most one whole-cohort flip) unranked axis of the selected model of vanilla_gaston_cospacefold_default_structure |
| `rank__vanilla_gaston_cospacefold_default_structure` | (1392,) | float64 | global rank (average rank - 1)/(N - 1) of the oriented axis of vanilla_gaston_cospacefold_default_structure |
| `oriented__vanilla_gaston_cospacefold_auto_structure` | (1392,) | float64 | oriented (at most one whole-cohort flip) unranked axis of the selected model of vanilla_gaston_cospacefold_auto_structure |
| `rank__vanilla_gaston_cospacefold_auto_structure` | (1392,) | float64 | global rank (average rank - 1)/(N - 1) of the oriented axis of vanilla_gaston_cospacefold_auto_structure |
| `oriented__vanilla_gaston_oversized_512x3` | (1392,) | float64 | oriented (at most one whole-cohort flip) unranked axis of the selected model of vanilla_gaston_oversized_512x3 |
| `rank__vanilla_gaston_oversized_512x3` | (1392,) | float64 | global rank (average rank - 1)/(N - 1) of the oriented axis of vanilla_gaston_oversized_512x3 |
| `oriented__multi_gaston_author_input` | (1392,) | float64 | oriented (at most one whole-cohort flip) unranked axis of the selected model of multi_gaston_author_input |
| `rank__multi_gaston_author_input` | (1392,) | float64 | global rank (average rank - 1)/(N - 1) of the oriented axis of multi_gaston_author_input |
| `oriented__spacefold_default` | (1392,) | float64 | oriented (at most one whole-cohort flip) unranked axis of the selected model of spacefold_default |
| `rank__spacefold_default` | (1392,) | float64 | global rank (average rank - 1)/(N - 1) of the oriented axis of spacefold_default |
| `spacefold_flipped` | () | bool | whether SpaceFold's raw min-max axis was flipped by the whole-cohort orientation rule |
| `spacefold_default_minmax` | (1392,) | float64 | SpaceFold's raw default min-max output BEFORE the orientation flip (oriented__spacefold_default = the oriented version plotted in the figures; equal when spacefold_flipped is False) |
| `oriented__cospacefold_default_gene_only` | (1392,) | float64 | oriented (at most one whole-cohort flip) unranked axis of the selected model of cospacefold_default_gene_only |
| `rank__cospacefold_default_gene_only` | (1392,) | float64 | global rank (average rank - 1)/(N - 1) of the oriented axis of cospacefold_default_gene_only |
| `oriented__cospacefold_default_fraction_only` | (1392,) | float64 | oriented (at most one whole-cohort flip) unranked axis of the selected model of cospacefold_default_fraction_only |
| `rank__cospacefold_default_fraction_only` | (1392,) | float64 | global rank (average rank - 1)/(N - 1) of the oriented axis of cospacefold_default_fraction_only |
| `oriented__cospacefold_default_combined` | (1392,) | float64 | oriented (at most one whole-cohort flip) unranked axis of the selected model of cospacefold_default_combined |
| `rank__cospacefold_default_combined` | (1392,) | float64 | global rank (average rank - 1)/(N - 1) of the oriented axis of cospacefold_default_combined |

## `data/benchmark_inputs/axes__skin_C1D1.npz`

| key | shape | dtype | description |
|---|---|---|---|
| `barcode` | (3888,) | object | spot barcodes (slide|barcode), cohort order |
| `unit` | (3888,) | object | tissue unit per spot |
| `slide` | (3888,) | object | slide per spot |
| `x_fullres` | (3888,) | float64 | x pixel |
| `y_fullres` | (3888,) | float64 | y pixel |
| `orient_ref` | (3888,) | float64 | frozen orientation fraction per spot (skin: Suprabasal; SI: top zone enterocyte) |
| `oriented__cospacefold_default` | (3888,) | float64 | oriented (at most one whole-cohort flip) unranked axis of the selected model of cospacefold_default |
| `rank__cospacefold_default` | (3888,) | float64 | global rank (average rank - 1)/(N - 1) of the oriented axis of cospacefold_default |
| `oriented__cospacefold_auto` | (3888,) | float64 | oriented (at most one whole-cohort flip) unranked axis of the selected model of cospacefold_auto |
| `rank__cospacefold_auto` | (3888,) | float64 | global rank (average rank - 1)/(N - 1) of the oriented axis of cospacefold_auto |
| `oriented__vanilla_gaston_default` | (3888,) | float64 | oriented (at most one whole-cohort flip) unranked axis of the selected model of vanilla_gaston_default |
| `rank__vanilla_gaston_default` | (3888,) | float64 | global rank (average rank - 1)/(N - 1) of the oriented axis of vanilla_gaston_default |
| `oriented__vanilla_gaston_cospacefold_default_structure` | (3888,) | float64 | oriented (at most one whole-cohort flip) unranked axis of the selected model of vanilla_gaston_cospacefold_default_structure |
| `rank__vanilla_gaston_cospacefold_default_structure` | (3888,) | float64 | global rank (average rank - 1)/(N - 1) of the oriented axis of vanilla_gaston_cospacefold_default_structure |
| `oriented__vanilla_gaston_cospacefold_auto_structure` | (3888,) | float64 | oriented (at most one whole-cohort flip) unranked axis of the selected model of vanilla_gaston_cospacefold_auto_structure |
| `rank__vanilla_gaston_cospacefold_auto_structure` | (3888,) | float64 | global rank (average rank - 1)/(N - 1) of the oriented axis of vanilla_gaston_cospacefold_auto_structure |
| `oriented__vanilla_gaston_oversized_512x3` | (3888,) | float64 | oriented (at most one whole-cohort flip) unranked axis of the selected model of vanilla_gaston_oversized_512x3 |
| `rank__vanilla_gaston_oversized_512x3` | (3888,) | float64 | global rank (average rank - 1)/(N - 1) of the oriented axis of vanilla_gaston_oversized_512x3 |
| `oriented__multi_gaston_author_input` | (3888,) | float64 | oriented (at most one whole-cohort flip) unranked axis of the selected model of multi_gaston_author_input |
| `rank__multi_gaston_author_input` | (3888,) | float64 | global rank (average rank - 1)/(N - 1) of the oriented axis of multi_gaston_author_input |
| `oriented__spacefold_default` | (3888,) | float64 | oriented (at most one whole-cohort flip) unranked axis of the selected model of spacefold_default |
| `rank__spacefold_default` | (3888,) | float64 | global rank (average rank - 1)/(N - 1) of the oriented axis of spacefold_default |
| `spacefold_flipped` | () | bool | whether SpaceFold's raw min-max axis was flipped by the whole-cohort orientation rule |
| `spacefold_default_minmax` | (3888,) | float64 | SpaceFold's raw default min-max output BEFORE the orientation flip (oriented__spacefold_default = the oriented version plotted in the figures; equal when spacefold_flipped is False) |
| `oriented__cospacefold_default_gene_only` | (3888,) | float64 | oriented (at most one whole-cohort flip) unranked axis of the selected model of cospacefold_default_gene_only |
| `rank__cospacefold_default_gene_only` | (3888,) | float64 | global rank (average rank - 1)/(N - 1) of the oriented axis of cospacefold_default_gene_only |
| `oriented__cospacefold_default_fraction_only` | (3888,) | float64 | oriented (at most one whole-cohort flip) unranked axis of the selected model of cospacefold_default_fraction_only |
| `rank__cospacefold_default_fraction_only` | (3888,) | float64 | global rank (average rank - 1)/(N - 1) of the oriented axis of cospacefold_default_fraction_only |
| `oriented__cospacefold_default_combined` | (3888,) | float64 | oriented (at most one whole-cohort flip) unranked axis of the selected model of cospacefold_default_combined |
| `rank__cospacefold_default_combined` | (3888,) | float64 | global rank (average rank - 1)/(N - 1) of the oriented axis of cospacefold_default_combined |

## `data/benchmark_inputs/candidates__SI_C1D1.npz`

| key | shape | dtype | description |
|---|---|---|---|
| `barcode` | (4269,) | object | spot barcodes (slide|barcode), cohort order |
| `unit` | (4269,) | object | tissue unit per spot |
| `cospacefold_default__oriented` | (4269, 30) | float64 | oriented unranked axes of every candidate of cospacefold_default (spots x candidates) |
| `cospacefold_default__seeds` | (30,) | int64 | seed per candidate |
| `cospacefold_default__lasso` | (30,) | float64 | lasso per candidate (NaN when not applicable) |
| `cospacefold_default__criterion` | (30,) | float64 | training-error criterion per candidate (selection minimises it) |
| `cospacefold_default__flipped` | (30,) | bool | orientation flip per candidate |
| `cospacefold_default__selected_index` | () | int64 | index of the selected candidate |
| `cospacefold_auto__oriented` | (4269, 30) | float64 | oriented unranked axes of every candidate of cospacefold_auto (spots x candidates) |
| `cospacefold_auto__seeds` | (30,) | int64 | seed per candidate |
| `cospacefold_auto__lasso` | (30,) | float64 | lasso per candidate (NaN when not applicable) |
| `cospacefold_auto__criterion` | (30,) | float64 | training-error criterion per candidate (selection minimises it) |
| `cospacefold_auto__flipped` | (30,) | bool | orientation flip per candidate |
| `cospacefold_auto__selected_index` | () | int64 | index of the selected candidate |
| `cospacefold_nowarmup_default_structure__oriented` | (4269, 30) | float64 | oriented unranked axes of every candidate of cospacefold_nowarmup_default_structure (spots x candidates) |
| `cospacefold_nowarmup_default_structure__seeds` | (30,) | int64 | seed per candidate |
| `cospacefold_nowarmup_default_structure__lasso` | (30,) | float64 | lasso per candidate (NaN when not applicable) |
| `cospacefold_nowarmup_default_structure__criterion` | (30,) | float64 | training-error criterion per candidate (selection minimises it) |
| `cospacefold_nowarmup_default_structure__flipped` | (30,) | bool | orientation flip per candidate |
| `cospacefold_nowarmup_default_structure__selected_index` | () | int64 | index of the selected candidate |
| `cospacefold_nowarmup_auto_structure__oriented` | (4269, 30) | float64 | oriented unranked axes of every candidate of cospacefold_nowarmup_auto_structure (spots x candidates) |
| `cospacefold_nowarmup_auto_structure__seeds` | (30,) | int64 | seed per candidate |
| `cospacefold_nowarmup_auto_structure__lasso` | (30,) | float64 | lasso per candidate (NaN when not applicable) |
| `cospacefold_nowarmup_auto_structure__criterion` | (30,) | float64 | training-error criterion per candidate (selection minimises it) |
| `cospacefold_nowarmup_auto_structure__flipped` | (30,) | bool | orientation flip per candidate |
| `cospacefold_nowarmup_auto_structure__selected_index` | () | int64 | index of the selected candidate |
| `vanilla_gaston_default__oriented` | (4269, 30) | float64 | oriented unranked axes of every candidate of vanilla_gaston_default (spots x candidates) |
| `vanilla_gaston_default__seeds` | (30,) | int64 | seed per candidate |
| `vanilla_gaston_default__lasso` | (30,) | float64 | lasso per candidate (NaN when not applicable) |
| `vanilla_gaston_default__criterion` | (30,) | float64 | training-error criterion per candidate (selection minimises it) |
| `vanilla_gaston_default__flipped` | (30,) | bool | orientation flip per candidate |
| `vanilla_gaston_default__selected_index` | () | int64 | index of the selected candidate |
| `vanilla_gaston_cospacefold_default_structure__oriented` | (4269, 30) | float64 | oriented unranked axes of every candidate of vanilla_gaston_cospacefold_default_structure (spots x candidates) |
| `vanilla_gaston_cospacefold_default_structure__seeds` | (30,) | int64 | seed per candidate |
| `vanilla_gaston_cospacefold_default_structure__lasso` | (30,) | float64 | lasso per candidate (NaN when not applicable) |
| `vanilla_gaston_cospacefold_default_structure__criterion` | (30,) | float64 | training-error criterion per candidate (selection minimises it) |
| `vanilla_gaston_cospacefold_default_structure__flipped` | (30,) | bool | orientation flip per candidate |
| `vanilla_gaston_cospacefold_default_structure__selected_index` | () | int64 | index of the selected candidate |
| `vanilla_gaston_cospacefold_auto_structure__oriented` | (4269, 30) | float64 | oriented unranked axes of every candidate of vanilla_gaston_cospacefold_auto_structure (spots x candidates) |
| `vanilla_gaston_cospacefold_auto_structure__seeds` | (30,) | int64 | seed per candidate |
| `vanilla_gaston_cospacefold_auto_structure__lasso` | (30,) | float64 | lasso per candidate (NaN when not applicable) |
| `vanilla_gaston_cospacefold_auto_structure__criterion` | (30,) | float64 | training-error criterion per candidate (selection minimises it) |
| `vanilla_gaston_cospacefold_auto_structure__flipped` | (30,) | bool | orientation flip per candidate |
| `vanilla_gaston_cospacefold_auto_structure__selected_index` | () | int64 | index of the selected candidate |
| `vanilla_gaston_oversized_512x3__oriented` | (4269, 30) | float64 | oriented unranked axes of every candidate of vanilla_gaston_oversized_512x3 (spots x candidates) |
| `vanilla_gaston_oversized_512x3__seeds` | (30,) | int64 | seed per candidate |
| `vanilla_gaston_oversized_512x3__lasso` | (30,) | float64 | lasso per candidate (NaN when not applicable) |
| `vanilla_gaston_oversized_512x3__criterion` | (30,) | float64 | training-error criterion per candidate (selection minimises it) |
| `vanilla_gaston_oversized_512x3__flipped` | (30,) | bool | orientation flip per candidate |
| `vanilla_gaston_oversized_512x3__selected_index` | () | int64 | index of the selected candidate |
| `multi_gaston_author_input__oriented` | (4269, 20) | float64 | oriented unranked axes of every candidate of multi_gaston_author_input (spots x candidates) |
| `multi_gaston_author_input__seeds` | (20,) | int64 | seed per candidate |
| `multi_gaston_author_input__lasso` | (20,) | float64 | lasso per candidate (NaN when not applicable) |
| `multi_gaston_author_input__criterion` | (20,) | float64 | training-error criterion per candidate (selection minimises it) |
| `multi_gaston_author_input__flipped` | (20,) | bool | orientation flip per candidate |
| `multi_gaston_author_input__selected_index` | () | int64 | index of the selected candidate |

## `data/benchmark_inputs/candidates__skin_A1B1_6unit.npz`

| key | shape | dtype | description |
|---|---|---|---|
| `barcode` | (1392,) | object | spot barcodes (slide|barcode), cohort order |
| `unit` | (1392,) | object | tissue unit per spot |
| `cospacefold_default__oriented` | (1392, 30) | float64 | oriented unranked axes of every candidate of cospacefold_default (spots x candidates) |
| `cospacefold_default__seeds` | (30,) | int64 | seed per candidate |
| `cospacefold_default__lasso` | (30,) | float64 | lasso per candidate (NaN when not applicable) |
| `cospacefold_default__criterion` | (30,) | float64 | training-error criterion per candidate (selection minimises it) |
| `cospacefold_default__flipped` | (30,) | bool | orientation flip per candidate |
| `cospacefold_default__selected_index` | () | int64 | index of the selected candidate |
| `cospacefold_auto__oriented` | (1392, 30) | float64 | oriented unranked axes of every candidate of cospacefold_auto (spots x candidates) |
| `cospacefold_auto__seeds` | (30,) | int64 | seed per candidate |
| `cospacefold_auto__lasso` | (30,) | float64 | lasso per candidate (NaN when not applicable) |
| `cospacefold_auto__criterion` | (30,) | float64 | training-error criterion per candidate (selection minimises it) |
| `cospacefold_auto__flipped` | (30,) | bool | orientation flip per candidate |
| `cospacefold_auto__selected_index` | () | int64 | index of the selected candidate |
| `cospacefold_nowarmup_default_structure__oriented` | (1392, 30) | float64 | oriented unranked axes of every candidate of cospacefold_nowarmup_default_structure (spots x candidates) |
| `cospacefold_nowarmup_default_structure__seeds` | (30,) | int64 | seed per candidate |
| `cospacefold_nowarmup_default_structure__lasso` | (30,) | float64 | lasso per candidate (NaN when not applicable) |
| `cospacefold_nowarmup_default_structure__criterion` | (30,) | float64 | training-error criterion per candidate (selection minimises it) |
| `cospacefold_nowarmup_default_structure__flipped` | (30,) | bool | orientation flip per candidate |
| `cospacefold_nowarmup_default_structure__selected_index` | () | int64 | index of the selected candidate |
| `cospacefold_nowarmup_auto_structure__oriented` | (1392, 30) | float64 | oriented unranked axes of every candidate of cospacefold_nowarmup_auto_structure (spots x candidates) |
| `cospacefold_nowarmup_auto_structure__seeds` | (30,) | int64 | seed per candidate |
| `cospacefold_nowarmup_auto_structure__lasso` | (30,) | float64 | lasso per candidate (NaN when not applicable) |
| `cospacefold_nowarmup_auto_structure__criterion` | (30,) | float64 | training-error criterion per candidate (selection minimises it) |
| `cospacefold_nowarmup_auto_structure__flipped` | (30,) | bool | orientation flip per candidate |
| `cospacefold_nowarmup_auto_structure__selected_index` | () | int64 | index of the selected candidate |
| `vanilla_gaston_default__oriented` | (1392, 30) | float64 | oriented unranked axes of every candidate of vanilla_gaston_default (spots x candidates) |
| `vanilla_gaston_default__seeds` | (30,) | int64 | seed per candidate |
| `vanilla_gaston_default__lasso` | (30,) | float64 | lasso per candidate (NaN when not applicable) |
| `vanilla_gaston_default__criterion` | (30,) | float64 | training-error criterion per candidate (selection minimises it) |
| `vanilla_gaston_default__flipped` | (30,) | bool | orientation flip per candidate |
| `vanilla_gaston_default__selected_index` | () | int64 | index of the selected candidate |
| `vanilla_gaston_cospacefold_default_structure__oriented` | (1392, 30) | float64 | oriented unranked axes of every candidate of vanilla_gaston_cospacefold_default_structure (spots x candidates) |
| `vanilla_gaston_cospacefold_default_structure__seeds` | (30,) | int64 | seed per candidate |
| `vanilla_gaston_cospacefold_default_structure__lasso` | (30,) | float64 | lasso per candidate (NaN when not applicable) |
| `vanilla_gaston_cospacefold_default_structure__criterion` | (30,) | float64 | training-error criterion per candidate (selection minimises it) |
| `vanilla_gaston_cospacefold_default_structure__flipped` | (30,) | bool | orientation flip per candidate |
| `vanilla_gaston_cospacefold_default_structure__selected_index` | () | int64 | index of the selected candidate |
| `vanilla_gaston_cospacefold_auto_structure__oriented` | (1392, 30) | float64 | oriented unranked axes of every candidate of vanilla_gaston_cospacefold_auto_structure (spots x candidates) |
| `vanilla_gaston_cospacefold_auto_structure__seeds` | (30,) | int64 | seed per candidate |
| `vanilla_gaston_cospacefold_auto_structure__lasso` | (30,) | float64 | lasso per candidate (NaN when not applicable) |
| `vanilla_gaston_cospacefold_auto_structure__criterion` | (30,) | float64 | training-error criterion per candidate (selection minimises it) |
| `vanilla_gaston_cospacefold_auto_structure__flipped` | (30,) | bool | orientation flip per candidate |
| `vanilla_gaston_cospacefold_auto_structure__selected_index` | () | int64 | index of the selected candidate |
| `vanilla_gaston_oversized_512x3__oriented` | (1392, 30) | float64 | oriented unranked axes of every candidate of vanilla_gaston_oversized_512x3 (spots x candidates) |
| `vanilla_gaston_oversized_512x3__seeds` | (30,) | int64 | seed per candidate |
| `vanilla_gaston_oversized_512x3__lasso` | (30,) | float64 | lasso per candidate (NaN when not applicable) |
| `vanilla_gaston_oversized_512x3__criterion` | (30,) | float64 | training-error criterion per candidate (selection minimises it) |
| `vanilla_gaston_oversized_512x3__flipped` | (30,) | bool | orientation flip per candidate |
| `vanilla_gaston_oversized_512x3__selected_index` | () | int64 | index of the selected candidate |
| `multi_gaston_author_input__oriented` | (1392, 20) | float64 | oriented unranked axes of every candidate of multi_gaston_author_input (spots x candidates) |
| `multi_gaston_author_input__seeds` | (20,) | int64 | seed per candidate |
| `multi_gaston_author_input__lasso` | (20,) | float64 | lasso per candidate (NaN when not applicable) |
| `multi_gaston_author_input__criterion` | (20,) | float64 | training-error criterion per candidate (selection minimises it) |
| `multi_gaston_author_input__flipped` | (20,) | bool | orientation flip per candidate |
| `multi_gaston_author_input__selected_index` | () | int64 | index of the selected candidate |
| `cospacefold_default_gene_only__oriented` | (1392, 30) | float64 | oriented unranked axes of every candidate of cospacefold_default_gene_only (spots x candidates) |
| `cospacefold_default_gene_only__seeds` | (30,) | int64 | seed per candidate |
| `cospacefold_default_gene_only__criterion` | (30,) | float64 | training-error criterion per candidate (selection minimises it) |
| `cospacefold_default_gene_only__flipped` | (30,) | bool | orientation flip per candidate |
| `cospacefold_default_gene_only__selected_index` | () | int64 | index of the selected candidate |
| `cospacefold_default_fraction_only__oriented` | (1392, 30) | float64 | oriented unranked axes of every candidate of cospacefold_default_fraction_only (spots x candidates) |
| `cospacefold_default_fraction_only__seeds` | (30,) | int64 | seed per candidate |
| `cospacefold_default_fraction_only__criterion` | (30,) | float64 | training-error criterion per candidate (selection minimises it) |
| `cospacefold_default_fraction_only__flipped` | (30,) | bool | orientation flip per candidate |
| `cospacefold_default_fraction_only__selected_index` | () | int64 | index of the selected candidate |
| `cospacefold_default_combined__oriented` | (1392, 30) | float64 | oriented unranked axes of every candidate of cospacefold_default_combined (spots x candidates) |
| `cospacefold_default_combined__seeds` | (30,) | int64 | seed per candidate |
| `cospacefold_default_combined__criterion` | (30,) | float64 | training-error criterion per candidate (selection minimises it) |
| `cospacefold_default_combined__flipped` | (30,) | bool | orientation flip per candidate |
| `cospacefold_default_combined__selected_index` | () | int64 | index of the selected candidate |

## `data/benchmark_inputs/candidates__skin_C1D1.npz`

| key | shape | dtype | description |
|---|---|---|---|
| `barcode` | (3888,) | object | spot barcodes (slide|barcode), cohort order |
| `unit` | (3888,) | object | tissue unit per spot |
| `cospacefold_default__oriented` | (3888, 30) | float64 | oriented unranked axes of every candidate of cospacefold_default (spots x candidates) |
| `cospacefold_default__seeds` | (30,) | int64 | seed per candidate |
| `cospacefold_default__lasso` | (30,) | float64 | lasso per candidate (NaN when not applicable) |
| `cospacefold_default__criterion` | (30,) | float64 | training-error criterion per candidate (selection minimises it) |
| `cospacefold_default__flipped` | (30,) | bool | orientation flip per candidate |
| `cospacefold_default__selected_index` | () | int64 | index of the selected candidate |
| `cospacefold_auto__oriented` | (3888, 30) | float64 | oriented unranked axes of every candidate of cospacefold_auto (spots x candidates) |
| `cospacefold_auto__seeds` | (30,) | int64 | seed per candidate |
| `cospacefold_auto__lasso` | (30,) | float64 | lasso per candidate (NaN when not applicable) |
| `cospacefold_auto__criterion` | (30,) | float64 | training-error criterion per candidate (selection minimises it) |
| `cospacefold_auto__flipped` | (30,) | bool | orientation flip per candidate |
| `cospacefold_auto__selected_index` | () | int64 | index of the selected candidate |
| `cospacefold_nowarmup_default_structure__oriented` | (3888, 30) | float64 | oriented unranked axes of every candidate of cospacefold_nowarmup_default_structure (spots x candidates) |
| `cospacefold_nowarmup_default_structure__seeds` | (30,) | int64 | seed per candidate |
| `cospacefold_nowarmup_default_structure__lasso` | (30,) | float64 | lasso per candidate (NaN when not applicable) |
| `cospacefold_nowarmup_default_structure__criterion` | (30,) | float64 | training-error criterion per candidate (selection minimises it) |
| `cospacefold_nowarmup_default_structure__flipped` | (30,) | bool | orientation flip per candidate |
| `cospacefold_nowarmup_default_structure__selected_index` | () | int64 | index of the selected candidate |
| `cospacefold_nowarmup_auto_structure__oriented` | (3888, 30) | float64 | oriented unranked axes of every candidate of cospacefold_nowarmup_auto_structure (spots x candidates) |
| `cospacefold_nowarmup_auto_structure__seeds` | (30,) | int64 | seed per candidate |
| `cospacefold_nowarmup_auto_structure__lasso` | (30,) | float64 | lasso per candidate (NaN when not applicable) |
| `cospacefold_nowarmup_auto_structure__criterion` | (30,) | float64 | training-error criterion per candidate (selection minimises it) |
| `cospacefold_nowarmup_auto_structure__flipped` | (30,) | bool | orientation flip per candidate |
| `cospacefold_nowarmup_auto_structure__selected_index` | () | int64 | index of the selected candidate |
| `vanilla_gaston_default__oriented` | (3888, 30) | float64 | oriented unranked axes of every candidate of vanilla_gaston_default (spots x candidates) |
| `vanilla_gaston_default__seeds` | (30,) | int64 | seed per candidate |
| `vanilla_gaston_default__lasso` | (30,) | float64 | lasso per candidate (NaN when not applicable) |
| `vanilla_gaston_default__criterion` | (30,) | float64 | training-error criterion per candidate (selection minimises it) |
| `vanilla_gaston_default__flipped` | (30,) | bool | orientation flip per candidate |
| `vanilla_gaston_default__selected_index` | () | int64 | index of the selected candidate |
| `vanilla_gaston_cospacefold_default_structure__oriented` | (3888, 30) | float64 | oriented unranked axes of every candidate of vanilla_gaston_cospacefold_default_structure (spots x candidates) |
| `vanilla_gaston_cospacefold_default_structure__seeds` | (30,) | int64 | seed per candidate |
| `vanilla_gaston_cospacefold_default_structure__lasso` | (30,) | float64 | lasso per candidate (NaN when not applicable) |
| `vanilla_gaston_cospacefold_default_structure__criterion` | (30,) | float64 | training-error criterion per candidate (selection minimises it) |
| `vanilla_gaston_cospacefold_default_structure__flipped` | (30,) | bool | orientation flip per candidate |
| `vanilla_gaston_cospacefold_default_structure__selected_index` | () | int64 | index of the selected candidate |
| `vanilla_gaston_cospacefold_auto_structure__oriented` | (3888, 30) | float64 | oriented unranked axes of every candidate of vanilla_gaston_cospacefold_auto_structure (spots x candidates) |
| `vanilla_gaston_cospacefold_auto_structure__seeds` | (30,) | int64 | seed per candidate |
| `vanilla_gaston_cospacefold_auto_structure__lasso` | (30,) | float64 | lasso per candidate (NaN when not applicable) |
| `vanilla_gaston_cospacefold_auto_structure__criterion` | (30,) | float64 | training-error criterion per candidate (selection minimises it) |
| `vanilla_gaston_cospacefold_auto_structure__flipped` | (30,) | bool | orientation flip per candidate |
| `vanilla_gaston_cospacefold_auto_structure__selected_index` | () | int64 | index of the selected candidate |
| `vanilla_gaston_oversized_512x3__oriented` | (3888, 30) | float64 | oriented unranked axes of every candidate of vanilla_gaston_oversized_512x3 (spots x candidates) |
| `vanilla_gaston_oversized_512x3__seeds` | (30,) | int64 | seed per candidate |
| `vanilla_gaston_oversized_512x3__lasso` | (30,) | float64 | lasso per candidate (NaN when not applicable) |
| `vanilla_gaston_oversized_512x3__criterion` | (30,) | float64 | training-error criterion per candidate (selection minimises it) |
| `vanilla_gaston_oversized_512x3__flipped` | (30,) | bool | orientation flip per candidate |
| `vanilla_gaston_oversized_512x3__selected_index` | () | int64 | index of the selected candidate |
| `multi_gaston_author_input__oriented` | (3888, 20) | float64 | oriented unranked axes of every candidate of multi_gaston_author_input (spots x candidates) |
| `multi_gaston_author_input__seeds` | (20,) | int64 | seed per candidate |
| `multi_gaston_author_input__lasso` | (20,) | float64 | lasso per candidate (NaN when not applicable) |
| `multi_gaston_author_input__criterion` | (20,) | float64 | training-error criterion per candidate (selection minimises it) |
| `multi_gaston_author_input__flipped` | (20,) | bool | orientation flip per candidate |
| `multi_gaston_author_input__selected_index` | () | int64 | index of the selected candidate |
| `cospacefold_default_gene_only__oriented` | (3888, 30) | float64 | oriented unranked axes of every candidate of cospacefold_default_gene_only (spots x candidates) |
| `cospacefold_default_gene_only__seeds` | (30,) | int64 | seed per candidate |
| `cospacefold_default_gene_only__criterion` | (30,) | float64 | training-error criterion per candidate (selection minimises it) |
| `cospacefold_default_gene_only__flipped` | (30,) | bool | orientation flip per candidate |
| `cospacefold_default_gene_only__selected_index` | () | int64 | index of the selected candidate |
| `cospacefold_default_fraction_only__oriented` | (3888, 30) | float64 | oriented unranked axes of every candidate of cospacefold_default_fraction_only (spots x candidates) |
| `cospacefold_default_fraction_only__seeds` | (30,) | int64 | seed per candidate |
| `cospacefold_default_fraction_only__criterion` | (30,) | float64 | training-error criterion per candidate (selection minimises it) |
| `cospacefold_default_fraction_only__flipped` | (30,) | bool | orientation flip per candidate |
| `cospacefold_default_fraction_only__selected_index` | () | int64 | index of the selected candidate |
| `cospacefold_default_combined__oriented` | (3888, 30) | float64 | oriented unranked axes of every candidate of cospacefold_default_combined (spots x candidates) |
| `cospacefold_default_combined__seeds` | (30,) | int64 | seed per candidate |
| `cospacefold_default_combined__criterion` | (30,) | float64 | training-error criterion per candidate (selection minimises it) |
| `cospacefold_default_combined__flipped` | (30,) | bool | orientation flip per candidate |
| `cospacefold_default_combined__selected_index` | () | int64 | index of the selected candidate |

## Other files

- `data/benchmark_inputs/krt14_reference/`: `crops/*.png` (immunofluorescence crops of the 15 units, raw 8-bit RGB, no stretch applied), `crops.json` (crop geometry per unit), `boundary_used_polylines.json` (frozen line geometry in full-resolution pixels), `display_stretch.json` (frozen per-slide display divisors), `physical_scale.csv`, `REFERENCE_LOCK.json`, `channel_confirmation.json`, and three provenance exports restricted to the 15 cohort units, each with an `_extraction` block (source sha256, rule, original and recomputed aggregates): `candidate_lines_auto.json` (automatic candidate lines and the parameters of the semi-automatic step), `annotation_decisions.json` (visual vetting decisions), `deep_side_orientation_manifest.json` (per-polyline deep-side evidence E1-E3, thresholds, visual review, rule history).
- `data/benchmark_inputs/label_rules/`: `skin_zone_label_rule.json` (label thresholds and AUROC coverage rule), `si_zone_reference_manifest.json` (small-intestine reference construction record), `si_zone_marker_genes_kept.csv`, `benchmark_reference_lock.json`.
- `figures/data/*.json`: per-figure specification (layout constants, limits, colours) written by the figure scripts; in this US Letter edition each spec also records the page size, the content area, the page layout of the figure (from `code/figure_layout.py`) and a per-page layout audit (drawn extent, smallest font, text overlaps).

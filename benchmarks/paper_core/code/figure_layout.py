"""US Letter edition: the single figure-page mapping of the package.
Every figure page is a portrait US Letter page (8.5 x 11 in). This list fixes, for each of the ten figures, its output name, its plotting script, a short title (bookmarks) and what each
of its Letter pages shows. It is read by the plotting scripts (each asserts that it produced exactly these pages), by code/make_benchmark_figures_pdf.py (order and bookmarks of
Benchmark_figures.pdf) and by code/note_content.py / code/build_note.py (inline figure pages of the Supplementary Note). No page count is hard-coded anywhere else."""
FIGURES = [
    dict(number=1, name="Figure01_benchmark_summary_pareto", script="fig01_summary_pareto.py", short="Benchmark summary: three-objective views and W1 scale dependence (skin)",
         pages=["panels A-D: three-objective views (A, B) and W1 on two output scales (C, D)"]),
    dict(number=2, name="Figure02_native_axes_skin_A1B1", script="fig02_fig03_native_axes.py", short="Default predicted axes vs KRT14 distance and spatial organization, skin A1+B1",
         pages=["methods 1-4", "methods 5-8"]),
    dict(number=3, name="Figure03_native_axes_skin_C1D1", script="fig02_fig03_native_axes.py", short="Default predicted axes vs KRT14 distance and spatial organization, skin C1+D1",
         pages=["methods 1-4", "methods 5-8"]),
    dict(number=4, name="Figure04_small_intestine_auroc_spatial", script="fig04_small_intestine.py", short="Small intestine C1+D1: adjacent-zone AUROC and spatial organization",
         pages=["panel A: adjacent-zone AUROC, eight methods", "panels B-E: spatial maps, methods 1-4", "panels F-I: spatial maps, methods 5-8"]),
    dict(number=5, name="Figure05_warmup_all_candidates", script="fig05_warmup_all_candidates.py", short="Initialization sensitivity: all trained candidates, ten method rows",
         pages=["panels A, B: KRT14 pooled Spearman", "panels C-E: mean adjacent-zone AUROC", "panels F-H: negative mean pairwise W1"]),
    dict(number=6, name="Figure06_warmup_paired_default_structure", script="fig06_warmup_paired_default.py", short="Warm-up vs no warm-up, same seeds, default structure",
         pages=["panels A-F: mean adjacent-zone AUROC and negative mean pairwise W1, three cohorts", "panels G, H: KRT14 pooled Spearman, two skin cohorts"]),
    dict(number=7, name="Figure07_feature_ablation_all_seeds", script="fig07_feature_ablation_all_seeds.py", short="Input-feature ablation of CoSpaceFold default, all 30 seeds per arm",
         pages=["panels A, B: all 30 seeds per feature arm, two skin cohorts"]),
    dict(number=8, name="Figure08_krt14_reference", script="fig08_fig09_krt14_reference.py", short="Image-based approximate KRT14 depth reference",
         pages=["panels A-C: skin A1+B1", "panels D-F: skin C1+D1"]),
    dict(number=9, name="Figure09_krt14_reference_atlas", script="fig08_fig09_krt14_reference.py", short="KRT14 reference atlas (all 15 cohort units)",
         pages=["slide A1 (4 tissue units)", "slide B1 (2 tissue units)", "slide C1 (5 tissue units)", "slide D1 (4 tissue units)"]),
    dict(number=10, name="Figure10_vanilla_gaston_architecture_scan", script="fig10_vanilla_width_scan.py", short="Vanilla GASTON architecture scan (official input) versus CoSpaceFold",
         pages=["panels A-C: skin A1+B1 (6 tissue units)", "panels D-F: skin C1+D1 (9 tissue units)", "panels G, H: small intestine C1+D1 (12 tissue units)"]),
]
BY_NAME = {f["name"]: f for f in FIGURES}
def n_pages(name): return len(BY_NAME[name]["pages"])
def pages(name): return list(BY_NAME[name]["pages"])
def page_desc(name, k): return BY_NAME[name]["pages"][k - 1]
TOTAL_FIGURE_PAGES = sum(len(f["pages"]) for f in FIGURES)
NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}   # page counts written out in the note's figure titles

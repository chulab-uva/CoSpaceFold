# CoSpaceFold tutorials

- [`current/`](current/README.md): **start here.** A complete analysis, from loading your files to saving the results. Without data it runs on a small simulated example in seconds and does not fit a model.
- [`small_intestine/`](small_intestine/README.md): a worked example on real data, CoSpaceFold auto on two Visium slides of mouse small intestine (12 tissue units, 4,269 spots). It loads a saved fit by default; its data are a separate download from the GitHub release. The notebook can be read on GitHub with all results without downloading anything.
- `developer/CoSpaceFold_solver_reference.ipynb`: checks of the method for developers (the alignment step and a very short test fit). You do not need it to analyse data.

Tutorials of CoSpaceFold 0.1 are not part of this repository; they used settings (`ref_celltype`, `ref_high`) that version 0.2 no longer accepts.

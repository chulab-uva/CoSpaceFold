# Examples

For a guided introduction, start with the [small-intestine tutorial](../tutorials/small_intestine/README.md).

- `run_skin.py`: CoSpaceFold default (or auto with `--tune`) from the command line, from raw Visium slides (`--mode raw`, needs scanpy), a stage-1 feature file (`--mode features`, the `cospacefold.PreparedFeatures.to_npz` layout) or a final-input file (`--mode final`, the `cospacefold.FinalInput.to_npz` layout). Nothing in it is specific to skin. No reference cell type is used.
- `run_small_intestine.py`: the same call for prepared feature or final-input files. For a complete small-intestine analysis from raw data, use [`../tutorials/small_intestine/`](../tutorials/small_intestine/README.md).

A final-input file of version 0.1 keeps the alignment it was made with; fitting it does not give a version 0.2 result (see [Starting from prepared inputs](../docs/REFERENCE.md#starting-from-prepared-inputs-advanced)).

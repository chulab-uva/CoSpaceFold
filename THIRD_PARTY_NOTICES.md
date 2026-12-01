# Third-party notices

## GASTON (`cospacefold/_vendor/gaston_neural_net.py`)

Verbatim copy of `gaston/neural_net.py` from the GASTON repository (https://github.com/raphael-group/GASTON), snapshot commit 79577c45111b3442b808c8e620711b822965493b, used for the per-unit rough-axis network. Only a provenance header was added. License of that file:

```
BSD 3-Clause License

Copyright (c) 2023, Princeton University
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

```

## skindepth

The modules data.py, rdata.py, features.py, select.py, align.py and plotting.py of cospacefold are adapted from the project's own `skindepth` package (same authors; that package declares no license text, so none is reproduced here and none is invented). Sources and hashes: PROVENANCE.md.

## SpaceFold plotting code (small-intestine tutorial data download only)

The folder `official_spacefold/` of the small-intestine tutorial data download holds eight unmodified R source files (`classes.R`, `generic.R`, `util.R`, `set.background.R`, `denoise.R`, `get.plot.data.R`, `plot.cartography.R`, `run.phate.functions.R`) of SpaceFold (https://github.com/dpeerlab/SpaceFold), revision 47374ecc5b06a3f43e2aa025df1a75be7709b70d. They are not part of this repository or of the `cospacefold` package. SpaceFold's `DESCRIPTION` at that revision declares `License: GPL-2 | GPL-3`; the download ships that `DESCRIPTION` and the GPL-2 and GPL-3 texts with every copy of the code. `tutorials/small_intestine/scripts/spacefold_cartography_new_axis.R` sources copies of these files in which only axis-label strings are replaced; each figure folder keeps the original and the relabelled files with their checksums. Details: `tutorials/small_intestine/DATA_NOTICE.md`.

## SpaceFold study data (small-intestine tutorial data download only)

The Visium count and position files and the BayesPrism output (`SI.sig.bp.rdata`) of the small-intestine tutorial come from: Chu, Tinyi (2022). *code from SpaceFold paper.* figshare. Dataset. https://doi.org/10.6084/m9.figshare.19715029.v4, licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). The changes made for the tutorial are listed in `tutorials/small_intestine/DATA_NOTICE.md`.

## Benchmark materials

`benchmarks/` and the benchmark archive call, but do not include, SPARK-X (R package SPARK, https://github.com/xzhoulab/SPARK, commit a8b4bf27b804604dfda53da42992f100b8e4e727). The archive's `historical_implementation/package_0_1_0/` keeps its own copy of the GASTON notice above.

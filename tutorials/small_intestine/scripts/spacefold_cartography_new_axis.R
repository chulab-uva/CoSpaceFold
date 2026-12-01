# SpaceFold visualizations (official SpaceFold plotting code, revision 47374ecc) drawn on the NEW CoSpaceFold auto coordinate of the small-intestine tutorial.
# This is not a SpaceFold fit: run.phate is not called; the SpaceFold axis slot is replaced by the oriented CoSpaceFold auto isodepth, matched by spot barcode.
#
#   Rscript scripts/spacefold_cartography_new_axis.R <task> <SI.sig.bp.rdata> <official_spacefold_R_dir> <axis.csv> <output_dir>
#   (normally called through scripts/si_native.py, which writes the axis file, renders the PDFs and checks that the figures belong to the current coordinate)
#
# Inputs   <task>/inputs/cohort.csv, <task>/inputs/{C1,D1}_theta.csv (the fractions CoSpaceFold was fitted with), <task>/inputs/features.tsv (export_gene_table.py),
#          <axis.csv> (columns barcode, isodepth: the oriented coordinate of the run being plotted), SI.sig.bp.rdata (BayesPrism output of the SpaceFold vignette; 4,487 spots, 3,908 genes, 26 cell types)
# Outputs  <output_dir> (must not exist): AXIS_USED.csv (the coordinate as read, %.17g), PDFs, plotted data (.rds), background cutoffs, spots above background, gene check, per-gene cell-type expression CSVs
#
# Steps, following the official vignette exactly except where stated:
#  1. theta  = posterior.theta_f@theta and Z = posterior.initial.cellType@Z of the BayesPrism object (SpaceFold's get.theta / get.Z for a "BayesPrism" object);
#     slots are read with attr() so the BayesPrism package need not be installed. Znk = sum of Z over ALL 3,908 genes (SpaceFold's compute.Znk).
#  2. Only the vignette's genes are kept AFTER Znk is computed, to save memory; Z.normed = Z / Znk (SpaceFold's norm.by.sf) is therefore identical to the full object's.
#  3. Spot IDs "<barcode>_1" / "<barcode>_2" are mapped to "C1|<barcode>" / "D1|<barcode>"; the object is subset to the 4,269 cohort spots in cohort order (218 spots of the
#     vignette object are not in the cohort). theta is checked against the fractions CoSpaceFold used.
#  4. The axis slot is set to the oriented CoSpaceFold auto isodepth (top zone enterocyte toward 1).
#  5. compute.background.level(theta.cutoffs.user=0.001, Znk.cutoffs.user=20, posterior.cutoff=0.7) as in the vignette, fitted on the 4,269 cohort spots.
#  6. plot.beeswarm (cell-type distribution), merge.cell.type(enterocytes = bottom + mid + top zone), denoise.cartography(ka=5, tansition=1000, force.recompute=TRUE)
#     on the NEW axis, then the vignette's plot.cartography calls (v1: binned + LOESS; v2: denoised + LOESS).
#  Label-only adapter: the official R files are copied to results/spacefold_cartography/spacefold_source/original and, with only the axis labels changed
#     ("SpaceFold cordinate" / "projected coordinate" -> "CoSpaceFold auto coordinate"), to .../label_adapted, which is what is sourced. Checksums in RUN_LOG.json.
#  7. NOT done: the vignette's final manual restriction (Paneth / Lgr5+ stem at axis < 0.5, top zone enterocyte at axis > 0.5) - it would impose the expected localisation.
suppressPackageStartupMessages({
  need <- c("mixtools", "mclust", "expm", "beeswarm", "RColorBrewer", "msir", "jsonlite")
  miss <- need[!sapply(need, requireNamespace, quietly = TRUE)]
  if (length(miss)) stop("missing R packages: ", paste(miss, collapse = ", "))
  for (p in need) library(p, character.only = TRUE)
})
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 5) stop("usage: Rscript spacefold_cartography_new_axis.R <task> <SI.sig.bp.rdata> <official_spacefold_R_dir> <axis.csv> <output_dir>")
task <- args[1]; bp.file <- args[2]; sf.dir <- args[3]; axis.file <- args[4]; out <- args[5]
if (dir.exists(out)) stop("output folder exists: ", out); dir.create(out, recursive = TRUE)
log <- list()
# Label-only adapter: the official source files are copied unchanged except for the axis labels, which name the SpaceFold coordinate. Exact string replacements, counted
# and checked; the original and adapted files and their md5 checksums are recorded. No computation is changed.
labels <- list(c("projected coordinate,colored by selected theta", "CoSpaceFold auto coordinate"),
               c("projected coordinate", "CoSpaceFold auto coordinate"), c("SpaceFold cordinate", "CoSpaceFold auto coordinate"))
expected <- c(plot.cartography.R = 7, run.phate.functions.R = 2)
src <- file.path(out, "spacefold_source"); dir.create(file.path(src, "original"), recursive = TRUE); dir.create(file.path(src, "label_adapted"))
log$source_files <- list()
for (f in c("classes.R", "generic.R", "util.R", "set.background.R", "denoise.R", "get.plot.data.R", "plot.cartography.R", "run.phate.functions.R")) {
  file.copy(file.path(sf.dir, f), file.path(src, "original", f))
  x <- readLines(file.path(sf.dir, f), warn = FALSE); n <- 0
  for (r in labels) { hit <- grepl(r[1], x, fixed = TRUE); n <- n + sum(hit); x[hit] <- gsub(r[1], r[2], x[hit], fixed = TRUE) }
  if (n != ifelse(f %in% names(expected), expected[[f]], 0)) stop("unexpected number of label replacements in ", f, ": ", n)
  writeLines(x, file.path(src, "label_adapted", f))
  log$source_files[[f]] <- list(md5_original = unname(tools::md5sum(file.path(src, "original", f))), md5_adapted = unname(tools::md5sum(file.path(src, "label_adapted", f))), label_lines_changed = n)
  source(file.path(src, "label_adapted", f))
}
set.seed(1)

genes.top <- c("Apoa4", "Apoc3", "Clca4a", "Krt20", "S100a10", "S100a6", "Slc25a22", "Tmsb4x")
genes.bottom <- c("Atp5a1", "Atp5g3", "Ccl25", "Cox4i1", "Cox6c", "Gpx2", "Lgals4", "Plac8")
genes.endo <- c("Lyve1", "Ntn1", "Il33", "Wnt2", "Ccl21a", "Rspo3", "Reln")
genes.crypt <- c("Lyz1", "Lgr5", "Sox9")
myorder <- c("myofibroblast", "glial", "stromal 3", "stromal 1/2", "blood endothelium", "lymphatic", "Paneth", "Lgr5+ stem", "Lgr5+ progenitor", "TA", "bottom zone enterocyte",
             "mid zone enterocyte", "top zone enterocyte", "secretory progenitor", "goblet cycling", "goblet 1", "goblet 2", "tuft", "neurons/enteroendocrine", "resting B cell",
             "cycling/GC B cell", "plasma", "T cell", "cDC/monocyte", "macrophage", "pDC")

# 1-2. BayesPrism output
e <- new.env(); load(bp.file, envir = e); bp <- get(ls(e)[1], envir = e); rm(e)
log$bp_object_class <- as.character(class(bp))
theta <- as.matrix(attr(attr(bp, "posterior.theta_f"), "theta"))
Z <- attr(attr(bp, "posterior.initial.cellType"), "Z"); rm(bp); gc()
stopifnot(length(dim(Z)) == 3, identical(dimnames(Z)[[1]], rownames(theta)), identical(dimnames(Z)[[3]], colnames(theta)))
log$bp_dims <- list(spots = dim(Z)[1], genes = dim(Z)[2], cell_types = dim(Z)[3])
Znk <- apply(Z, c(1, 3), sum)
feat <- read.delim(file.path(task, "inputs", "features.tsv"), check.names = FALSE, stringsAsFactors = FALSE); rownames(feat) <- feat$id
zg <- dimnames(Z)[[2]]
if (!all(zg %in% feat$id)) stop("BayesPrism gene names are not the Ensembl IDs of features.tsv; e.g. ", paste(head(zg[!zg %in% feat$id]), collapse = ", "))
wanted <- unique(c(genes.top, genes.bottom, genes.endo, genes.crypt))
f.z <- feat[zg, ]
gene.check <- data.frame(symbol = wanted, n_ids_in_bayesprism = sapply(wanted, function(g) sum(f.z$symbol == g)), stringsAsFactors = FALSE)
gene.check$id <- sapply(wanted, function(g) if (sum(f.z$symbol == g) == 1) f.z$id[f.z$symbol == g] else NA)
write.csv(gene.check, file.path(out, "gene_check.csv"), row.names = FALSE)
if (any(gene.check$n_ids_in_bayesprism > 1)) stop("a vignette gene symbol has several IDs: ", paste(gene.check$symbol[gene.check$n_ids_in_bayesprism > 1], collapse = ", "))
present <- gene.check$symbol[gene.check$n_ids_in_bayesprism == 1]; log$genes_absent <- setdiff(wanted, present)
Zs <- Z[, gene.check$id[match(present, gene.check$symbol)], , drop = FALSE]; rm(Z); gc()

# 3. spot names and cohort
bp.ids <- rownames(theta); ok <- grepl("^[ACGTN]+-1_[12]$", bp.ids)
if (!all(ok)) stop("unexpected BayesPrism spot IDs, e.g. ", paste(head(bp.ids[!ok]), collapse = ", "))
canon <- paste0(ifelse(sub("^.*_", "", bp.ids) == "1", "C1", "D1"), "|", sub("_[12]$", "", bp.ids)); stopifnot(!anyDuplicated(canon))
rownames(theta) <- canon; rownames(Znk) <- canon; dimnames(Zs)[[1]] <- canon
coh <- read.csv(file.path(task, "inputs", "cohort.csv"), stringsAsFactors = FALSE)
idx <- match(coh$barcode, canon); if (anyNA(idx)) stop(sum(is.na(idx)), " cohort spots are not in the BayesPrism object")
log$spots_in_bp_not_in_cohort <- length(canon) - length(idx)
th.used <- rbind(as.matrix(read.csv(file.path(task, "inputs", "C1_theta.csv"), row.names = 1, check.names = FALSE)),
                 as.matrix(read.csv(file.path(task, "inputs", "D1_theta.csv"), row.names = 1, check.names = FALSE)))[coh$barcode, colnames(theta)]
log$max_abs_diff_theta_vs_cospacefold_input <- max(abs(theta[idx, ] - th.used))
stopifnot(log$max_abs_diff_theta_vs_cospacefold_input < 1e-5)          # the CoSpaceFold fractions are the same BayesPrism fractions, saved with 6 decimals

dat <- new("SpaceFoldData", theta = theta, Z = Zs, Znk = Znk); dat <- norm.by.sf(dat)
sf.obj <- new("SpaceFold", data = dat); sf.obj <- add.feature(sf.obj, feat); sf.obj <- add.meta(sf.obj)
sf.obj <- subset.spot(sf.obj, sub.idx = as.integer(idx), drop = FALSE)    # SpaceFold's own spot subset, BEFORE the axis is set
stopifnot(identical(rownames(sf.obj@data@theta), coh$barcode))

# 4. the new axis
ax <- read.csv(axis.file, stringsAsFactors = FALSE)
stopifnot(!anyDuplicated(ax$barcode), setequal(ax$barcode, coh$barcode))
a <- ax$isodepth[match(coh$barcode, ax$barcode)]; stopifnot(all(is.finite(a)))
sf.obj@SpaceFold.axis <- matrix(a, ncol = 1, dimnames = list(coh$barcode, "CoSpaceFold auto isodepth (oriented: top zone enterocyte toward 1)"))
log$axis <- list(file = normalizePath(axis.file), md5 = unname(tools::md5sum(axis.file)), column = "isodepth", matched_by = "barcode")
writeLines(c("barcode,isodepth", paste0('"', coh$barcode, '",', sprintf("%.17g", a))), file.path(out, "AXIS_USED.csv"))

# 5. background (vignette settings)
# seed: the official function calls set.seed(seed) only when seed is NULL (which would reseed randomly); passing seed = 1 keeps the set.seed(1) made just before.
set.seed(1); log$background_seed <- "set.seed(1) immediately before compute.background.level(..., seed = 1)"
sf.obj <- compute.background.level(sf.obj, theta.cutoffs.user = 0.001, Znk.cutoffs.user = 20, posterior.cutoff = 0.7, seed = 1)
log$posterior_cutoff_final <- sf.obj@control_param$posterior.cutoff     # starts at 0.7; SpaceFold lowers it in steps of 0.05 when no spot passes
write.csv(data.frame(cell_type = colnames(sf.obj@data@theta), theta_cutoff = sf.obj@control_param$theta.cutoffs, Znk_cutoff = sf.obj@control_param$Znk.cutoffs,
                     spots_above_background = colSums(sf.obj@data@selected.spot.matrix)), file.path(out, "background_cutoffs.csv"), row.names = FALSE)
write.csv(data.frame(barcode = coh$barcode, sf.obj@data@selected.spot.matrix, check.names = FALSE), file.path(out, "spots_above_background.csv"), row.names = FALSE)

# exports for the Python plots of the notebook (unchanged deconvolved values; per gene: spot x 26 cell types)
zdir <- file.path(out, "celltype_expression"); dir.create(zdir)
for (g in present) write.csv(data.frame(barcode = coh$barcode, sf.obj@data@Z[, match(g, sf.obj@feature$symbol), ], check.names = FALSE),
                             file.path(zdir, paste0(toupper(g), "_Z_raw_si.csv")), row.names = FALSE)
write.csv(data.frame(barcode = coh$barcode, sf.obj@data@Znk, check.names = FALSE), file.path(zdir, "Znk_si.csv"), row.names = FALSE)

# 6. official plots on the new axis
old <- setwd(out)
plot.beeswarm(sf.obj, cell.type.order = myorder, pdf.prefix = "SI_new_axis", mar = c(8, 5, 1, 1))
sf.obj <- merge.cell.type(sf.obj = sf.obj, grouping.list = list(enterocytes = c("bottom zone enterocyte", "mid zone enterocyte", "top zone enterocyte")))
sf.obj <- denoise.cartography(sf.obj = sf.obj, ka = 5, tansition = 1000, force.recompute = TRUE)
pc <- function(genes, cts, norm, denoise, span, prefix, ...) {
  g <- genes[genes %in% present]
  if (length(g)) saveRDS(plot.cartography(sf.obj = sf.obj, raw.or.norm = norm, denoise = denoise, selected.genes = g, selected.cell.types = cts, show.raw = FALSE,
                                          overlay.hist = TRUE, span = span, pdf.prefix = prefix, return.raw = TRUE, ...), paste0(prefix, "_plotdata.rds"))
}
pc(genes.top, "enterocytes", "raw", FALSE, 0.75, "SI.topzone.v1"); pc(genes.top, "enterocytes", "raw", TRUE, 0.25, "SI.topzone.v2")
pc(genes.bottom, "enterocytes", "raw", FALSE, 0.75, "SI.bottomzone.v1"); pc(genes.bottom, "enterocytes", "raw", TRUE, 0.25, "SI.bottomzone.v2")
pc(genes.endo, c("lymphatic", "blood endothelium"), "norm", TRUE, 0.25, "SI.secreted_factors.v2")
pc(genes.endo, c("lymphatic", "blood endothelium"), "norm", FALSE, 0.75, "SI.secreted_factors.v1", bin.by = "equal.size")
crypt.cts <- c("Paneth", "Lgr5+ stem", "Lgr5+ progenitor", "TA", "enterocytes")
pc(genes.crypt, crypt.cts, "norm", FALSE, 0.75, "SI.Lyz1_Lgr5_Sox9.v1"); pc(genes.crypt, crypt.cts, "norm", TRUE, 0.25, "SI.Lyz1_Lgr5_Sox9.v2")
# smaller versions of the same v2 figures for the notebook: the first two vignette genes found in each zone list, Lyve1 (lymphatic marker) and Rspo3 for the endothelium
first2 <- function(g) head(g[g %in% present], 2)
log$notebook_genes <- list(top = first2(genes.top), bottom = first2(genes.bottom), endothelium = intersect(c("Lyve1", "Rspo3"), present))
pc(first2(genes.top), "enterocytes", "raw", TRUE, 0.25, "NB.topzone.v2"); pc(first2(genes.bottom), "enterocytes", "raw", TRUE, 0.25, "NB.bottomzone.v2")
pc(intersect(c("Lyve1", "Rspo3"), present), c("lymphatic", "blood endothelium"), "norm", TRUE, 0.25, "NB.endothelium.v2")
setwd(old)
log$not_done <- "the vignette's final axis < 0.5 / > 0.5 spot restriction for Paneth, Lgr5+ stem and top zone enterocyte"
log$pdfjam_available <- tryCatch(system("pdfjam -V", ignore.stdout = TRUE, ignore.stderr = TRUE) == 0, error = function(e) FALSE, warning = function(w) FALSE)
log$session <- capture.output(sessionInfo())
writeLines(jsonlite::toJSON(log, auto_unbox = TRUE, pretty = TRUE), file.path(out, "RUN_LOG.json"))
cat("done:", out, "\n")

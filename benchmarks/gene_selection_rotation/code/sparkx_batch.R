# Method A — official SPARK-X (SPARK package, task library env/Rlib, commit recorded in ENVIRONMENT.json).
# Usage: Rscript sparkx_batch.R <tasks.tsv>
# tasks.tsv columns: counts_mtx  genes  barcodes  coords  out
#   counts_mtx : MatrixMarket, GENES x SPOTS raw counts (orientation asserted against genes / barcodes lengths)
#   coords     : CSV with columns barcode,x,y in the same spot order as barcodes (asserted)
#   out        : output prefix -> <out>.csv.gz (per gene: 11 kernel stats + 11 kernel P + combinedPval + adjustedPval)
#                and <out>.meta.tsv (genes/spots in and kept, seconds, warnings, error); <out>.done written last.
# Existing <out>.done -> task skipped (resumable). Errors are recorded per task, never replaced by P = 1.
args <- commandArgs(trailingOnly = TRUE)
lib <- Sys.getenv("SVG_RLIB"); .libPaths(c(lib, .libPaths()))
suppressPackageStartupMessages({ library(Matrix); library(SPARK) })
tasks <- read.delim(args[1], stringsAsFactors = FALSE)
fmt <- function(x) ifelse(is.na(x), "NA", sprintf("%.17g", x))
cache <- list()
for (i in seq_len(nrow(tasks))) {
  tk <- tasks[i, ]
  if (file.exists(paste0(tk$out, ".done"))) next
  key <- tk$counts_mtx
  if (is.null(cache[[key]])) {
    g <- readLines(tk$genes); b <- readLines(tk$barcodes)
    if (grepl("\\.i32$", tk$counts_mtx)) {             # dense int32, genes fastest (= column-major genes x spots)
      con <- file(tk$counts_mtx, "rb"); v <- readBin(con, what = "integer", size = 4, n = length(g) * length(b) + 1, endian = "little"); close(con)
      stopifnot(length(v) == length(g) * length(b))
      cnt <- as(matrix(as.numeric(v), nrow = length(g), ncol = length(b)), "CsparseMatrix")
      if (!is.null(tk$checksum) && !is.na(tk$checksum)) stopifnot(sum(cnt) == as.numeric(tk$checksum))
    } else cnt <- as(readMM(tk$counts_mtx), "CsparseMatrix")
    stopifnot(nrow(cnt) == length(g), ncol(cnt) == length(b))      # genes x spots
    rownames(cnt) <- g; colnames(cnt) <- b
    cache <- list(); cache[[key]] <- cnt
  }
  cnt <- cache[[key]]
  co <- read.csv(tk$coords, stringsAsFactors = FALSE, colClasses = c("character", "numeric", "numeric"))
  stopifnot(identical(co$barcode, colnames(cnt)))
  loc <- as.matrix(co[, c("x", "y")]); rownames(loc) <- co$barcode
  warns <- character(0)
  t0 <- proc.time()[["elapsed"]]
  res <- withCallingHandlers(
    tryCatch(sparkx(cnt, loc, X_in = NULL, numCores = 1, option = "mixture", verbose = FALSE), error = function(e) e),
    warning = function(w) { warns <<- c(warns, conditionMessage(w)); invokeRestart("muffleWarning") })
  sec <- proc.time()[["elapsed"]] - t0
  err <- if (inherits(res, "error")) conditionMessage(res) else ""
  if (err == "") {
    st <- res$stats; pv <- res$res_stest; mt <- res$res_mtest
    stopifnot(identical(rownames(st), rownames(mt)))
    df <- data.frame(gene_id = rownames(mt), stringsAsFactors = FALSE)
    for (k in colnames(st)) df[[paste0("stat_", k)]] <- fmt(st[, k])
    for (k in colnames(pv)) df[[paste0("p_", k)]] <- fmt(pv[, k])
    df$combinedPval <- fmt(mt$combinedPval); df$adjustedPval <- fmt(mt$adjustedPval)
    gz <- gzfile(paste0(tk$out, ".csv.gz"), "w"); write.csv(df, gz, row.names = FALSE, quote = FALSE); close(gz)
    n_out <- nrow(mt)
  } else n_out <- NA
  tot <- Matrix::colSums(cnt)
  meta <- data.frame(n_genes_in = nrow(cnt), n_spots_in = ncol(cnt), n_genes_out = n_out, n_spots_zero_total = sum(tot == 0),
                     n_genes_zero_total = sum(Matrix::rowSums(cnt) == 0), seconds = sec,
                     n_warnings = length(warns), warnings = paste(unique(substr(warns, 1, 120)), collapse = " | "), error = err,
                     spark_version = as.character(packageVersion("SPARK")), r_version = R.version.string)
  write.table(meta, paste0(tk$out, ".meta.tsv"), sep = "\t", row.names = FALSE, quote = TRUE)
  writeLines(if (err == "") "ok" else "error", paste0(tk$out, ".done"))
  cat(sprintf("[%s] %s  %.2fs  genes %s  %s\n", format(Sys.time(), "%H:%M:%S"), basename(tk$out), sec, as.character(n_out), err))
}
cat("BATCH_DONE\n")

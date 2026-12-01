"""Optional R bridge (adapted from skindepth/rutils.py): deconvolution theta from a BayesPrism / PrismST .RData, cell-type-specific expression Z from a SpaceFold sf.obj .RData,
and the analytic fallback E[Z | X, theta, phi] for genes the deconvolution did not include. Shells out to Rscript; the R code is embedded and written to a temporary file.

Rscript lookup: the `rscript` argument, else the environment variable COSPACEFOLD_RSCRIPT, else `Rscript` on PATH. Nothing is hard-coded; R is an optional external dependency
(needed only for these three functions)."""
import os, subprocess, tempfile, shutil
import pandas as pd


def _rscript_bin(rscript=None):
    if rscript: return rscript
    env = os.environ.get("COSPACEFOLD_RSCRIPT")
    if env: return env
    found = shutil.which("Rscript")
    if found: return found
    raise FileNotFoundError("Rscript not found: pass rscript=... or set COSPACEFOLD_RSCRIPT (R is needed only to read .RData inputs)")


def _run_r(code, rscript=None):
    with tempfile.NamedTemporaryFile("w", suffix=".R", delete=False) as f: f.write(code); path = f.name
    try:
        r = subprocess.run([_rscript_bin(rscript), path], capture_output=True, text=True)
        if r.returncode != 0: raise RuntimeError(f"Rscript failed:\n{r.stdout}\n{r.stderr}")
        return r.stdout
    finally: os.unlink(path)


# theta lives at res$theta (PrismST list / S3), obj@theta (simple S4), or at a BayesPrism / BayesPrismST posterior slot. Slots are read via slot()-then-attr() so the S4 class need not be installed.
_THETA_R = r'''
args <- commandArgs(trailingOnly=TRUE); infile <- args[1]; outfile <- args[2]
objname <- if (length(args)>=3 && nzchar(args[3])) args[3] else ""
e <- new.env(); load(infile, envir=e)
nm <- ls(e); obj <- if (nzchar(objname)) get(objname, envir=e) else get(nm[1], envir=e)
gslot <- function(o,name) tryCatch(slot(o,name), error=function(err) attr(o,name))
walk <- function(o, paths){ for(p in paths){ v <- tryCatch({x<-o; for(s in p) x<-gslot(x,s); x}, error=function(err) NULL); if(!is.null(v)) return(v) }; NULL }
get_theta <- function(o){
  if (is.matrix(o) || is.data.frame(o)) return(as.matrix(o))
  v <- walk(o, list(c("posterior.theta_f","theta"), c("posterior.cellType","theta"),
                    c("posterior.initial.cellType","theta"), c("theta"), c("Theta"), c("data","theta")))
  if (!is.null(v)) return(as.matrix(v))
  if (is.list(o)) { for (s in c("theta","Theta","theta.cv","res")) if (!is.null(o[[s]])) return(get_theta(o[[s]])) }
  stop("could not locate a theta matrix in the object")
}
th <- get_theta(obj)
write.csv(data.frame(barcode=rownames(th), th, check.names=FALSE), outfile, row.names=FALSE)
cat("THETA", nrow(th), ncol(th), "\n")
'''


def theta_from_rdata(path, out_csv=None, object_name="", rscript=None):
    """Extract the deconvolution theta (spots x cell types) from a BayesPrism / PrismST .RData -> DataFrame (index = barcode). Writes a CSV if out_csv is given."""
    tmp = out_csv or tempfile.NamedTemporaryFile(suffix=".csv", delete=False).name
    _run_r(_THETA_R.replace("commandArgs(trailingOnly=TRUE)", f"c({repr(path)},{repr(tmp)},{repr(object_name)})"), rscript)
    df = pd.read_csv(tmp, index_col=0)
    if out_csv is None: os.unlink(tmp)
    return df


_Z_R = r'''
.args <- .ARGS.
classes <- .args[[1]]; if (nzchar(classes) && file.exists(classes)) source(classes)
genes <- toupper(.args[[2]]); outdir <- .args[[3]]; tag <- .args[[4]]; files <- .args[[5]]
ext <- function(fn, genes){
  e <- new.env(); load(fn, envir=e); obj <- get(ls(e)[1], envir=e)
  Z <- obj@data@Z; znk <- obj@data@Znk; g <- dimnames(Z)[[2]]; bc <- dimnames(Z)[[1]]; rownames(znk) <- bc
  present <- genes[genes %in% g]; raw <- lapply(present, function(x) Z[,x,]); names(raw) <- present
  rm(obj,Z,e); gc(); list(raw=raw, znk=znk, bc=bc, present=present)
}
parts <- lapply(files, ext, genes=genes); present <- parts[[1]]$present; bc <- unlist(lapply(parts,`[[`,"bc"))
for (gene in present){
  raw <- do.call(rbind, lapply(parts, function(p) p$raw[[gene]]))
  write.csv(data.frame(barcode=bc, raw, check.names=FALSE), file.path(outdir, paste0(gene,"_Z_raw_",tag,".csv")), row.names=FALSE)
}
if (!file.exists(file.path(outdir, paste0("Znk_",tag,".csv")))){
  znk <- do.call(rbind, lapply(parts,`[[`,"znk"))
  write.csv(data.frame(barcode=rownames(znk), znk, check.names=FALSE), file.path(outdir, paste0("Znk_",tag,".csv")), row.names=FALSE)
}
cat("Z", tag, "PRESENT:", paste(present, collapse=", "), "\n")
cat("Z", tag, "ABSENT :", paste(setdiff(genes, present), collapse=", "), "\n")
'''


def z_from_sfobj(genes, sf_files, tag, outdir, classes="", rscript=None):
    """Extract raw cell-type-specific expression Z (spot x cell type) for `genes` from one or more SpaceFold sf.obj .RData files (concatenated over spots), plus the gene-independent Znk.
    Writes {GENE}_Z_raw_{tag}.csv and Znk_{tag}.csv into outdir. `classes` = path to the SpaceFold R/classes.R that defines the S4 classes."""
    if isinstance(genes, str): genes = [genes]
    if isinstance(sf_files, str): sf_files = [sf_files]
    args = [classes, list(genes), outdir, tag, list(sf_files)]
    def rlit(x):
        if isinstance(x, list): return "list(" + ",".join(rlit(v) for v in x) + ")"
        return repr(str(x))
    return _run_r(_Z_R.replace(".ARGS.", "list(" + ",".join(rlit(a) for a in args) + ")"), rscript)


_EZ_R = r"""
# E[Z | X, theta, phi] -- cell-type-specific expression for genes the deconvolution never included:
#     Z[n,g,k] = phi[k,g] * theta[n,k] * X[n,g] / sum_k'( theta[n,k'] * phi[k',g] )
# phi is built from the reference: pool every cell of a type, sum over ALL genes, normalise each cell type to sum to 1.
suppressMessages(library(Matrix))
a <- .ARGS.
ref <- a[[1]]; stf <- a[[2]]; thf <- a[[3]]; phase <- a[[4]]; genes <- toupper(a[[5]]); outdir <- a[[6]]; tag <- a[[7]]
re <- new.env(); load(ref, envir = re)
rna <- get("rna_count", envir = re); md <- get("meta.data", envir = re)
rownames(rna) <- toupper(rownames(rna))
md$ct <- as.character(md$Jun2025clusterIDs); md$ct[md$ct == "UB EpdSC"] <- "EpdSC"
load(stf); colnames(st.dat.dedup) <- toupper(colnames(st.dat.dedup))
th <- as.matrix(read.csv(thf, row.names = 1, check.names = FALSE)); K <- colnames(th)
keep <- md[[phase]] & md$ct %in% K
lab <- factor(md$ct[keep], levels = K)
agg <- as.matrix(rna[, keep] %*% sparse.model.matrix(~ 0 + lab)); colnames(agg) <- K
phi <- t(t(agg) / colSums(agg))
sp <- intersect(rownames(th), rownames(st.dat.dedup))
not_st  <- genes[!genes %in% colnames(st.dat.dedup)]
not_ref <- setdiff(genes[!genes %in% rownames(phi)], not_st)
have <- genes[genes %in% rownames(phi) & genes %in% colnames(st.dat.dedup)]
wrote <- c(); noref <- c(); partial <- list()
for (g in have) {
  x <- as.numeric(st.dat.dedup[sp, g])
  w <- sweep(th[sp, K, drop = FALSE], 2, phi[g, K], "*"); d <- rowSums(w)
  bad <- d <= 0
  if (all(bad)) { noref <- c(noref, g); next }
  z <- matrix(0, length(sp), length(K), dimnames = list(sp, K))
  z[!bad, ] <- w[!bad, , drop = FALSE] / d[!bad] * x[!bad]
  stopifnot(max(abs(rowSums(z)[!bad] - x[!bad])) < 1e-8)
  lost <- sum(x[bad]) / max(sum(x), 1e-12)
  if (lost > 1e-9) partial[[g]] <- lost
  write.csv(cbind(barcode = rownames(z), as.data.frame(z)),
            file.path(outdir, sprintf("%s_Z_raw_%s.csv", g, tag)), row.names = FALSE)
  wrote <- c(wrote, g)
}
cat("EZ", tag, "WROTE:", paste(wrote, collapse = ", "), "\n")
cat("EZ", tag, "NO REFERENCE EXPRESSION (skipped):", paste(noref, collapse = ", "), "\n")
if (length(partial)) cat("EZ", tag, "UNATTRIBUTABLE COUNTS:",
    paste(sprintf("%s %.1f%%", names(partial), unlist(partial) * 100), collapse = ", "), "\n")
cat("EZ", tag, "NOT IN SPATIAL ANNOTATION:", paste(not_st, collapse = ", "), "\n")
cat("EZ", tag, "NOT IN REFERENCE:", paste(not_ref, collapse = ", "), "\n")
"""


def ez_from_reference(genes, ref_rdata, st_counts_rdata, theta_csv, phase_col, tag, outdir, rscript=None):
    """Compute E[Z | X, theta, phi] for `genes` and write {GENE}_Z_raw_{tag}.csv (the format z_from_sfobj writes). `phase_col` selects the reference cells (a logical column of meta.data)."""
    if isinstance(genes, str): genes = [genes]
    args = [ref_rdata, st_counts_rdata, theta_csv, phase_col, list(genes), outdir, tag]
    def rlit(x):
        if isinstance(x, list): return "list(" + ",".join(rlit(v) for v in x) + ")"
        return repr(str(x))
    return _run_r(_EZ_R.replace(".ARGS.", "list(" + ",".join(rlit(a) for a in args) + ")"), rscript)

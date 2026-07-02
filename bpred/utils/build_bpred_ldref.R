#!/usr/bin/env Rscript
# Export the LDpred2 hm3_plus reference for build_bpred_ldref.py.
#
# The LD reference ships as S4 sparse Matrix objects (.rds) that Python can't
# read, so this step is intentionally thin: it just reads each chromosome's LD
# and hands it to Python in a numpy-readable form. ALL the heavy compute --
# the greedy within-block R^2>0.99 pruning and the windowing/banding -- now lives
# in build_bpred_ldref.py (numba), which also writes the final layout.
#
# Outputs TRANSIENT files per chromosome (consumed and deleted by the .py step):
#   chr{c}.ld_x.bin   CSC nonzero values            (float64)
#   chr{c}.ld_i.bin   CSC row indices, 0-based      (int32)
#   chr{c}.ld_p.bin   CSC column pointers, len n+1  (int32)
#   chr{c}.maf.bin    per-variant minor-allele freq, chr order (float64; the
#                     pruning key, exported at full precision so the kept set
#                     does not depend on text rounding)
#   chr{c}.meta.tsv   per-variant rows, chr order, no header:
#                       block_id  chr  pos  pos_hg38  a0  a1  rsid  af_UKBB
#                     (pos is GRCh37/hg19; pos_hg38 is GRCh38, NA where the
#                      variant has no hg38 mapping in the LDpred2 map)
# Require the CRAN packages this script uses, failing fast with the exact
# install command if any are missing. `parallel` and `Matrix` ship with R.
require_pkgs <- function(pkgs) {
  missing <- pkgs[!vapply(pkgs, requireNamespace, logical(1), quietly = TRUE)]
  if (length(missing))
    stop("Missing R package(s): ", paste(missing, collapse = ", "),
         ". Install with: Rscript -e 'install.packages(c(",
         paste0('"', missing, '"', collapse = ", "), "))'", call. = FALSE)
}
require_pkgs(c("Matrix", "jsonlite"))

suppressMessages(library(Matrix))
suppressMessages(library(parallel))

# Read ld_dir from the repo's config.json (located relative to this script), so
# R and build_bpred_ldref.py derive the same SRC/OUT. Falls back to the same
# default as bpred/core/config.py if config.json is absent.
read_config <- function() {
  defaults <- list(ld_dir="working_dir/ld")
  fa <- sub("^--file=", "", commandArgs(FALSE)[grep("^--file=", commandArgs(FALSE))])
  script_dir <- if (length(fa)) dirname(normalizePath(fa[1])) else getwd()
  cfg_path <- file.path(script_dir, "..", "..", "config.json")
  if (file.exists(cfg_path)) {
    user <- jsonlite::fromJSON(cfg_path)
    defaults[names(user)] <- user
  }
  defaults
}

cfg <- read_config()
args <- commandArgs(trailingOnly=TRUE)
SRC <- file.path(cfg$ld_dir, "ldref_hm3_plus")   # raw LDpred2 hm3_plus reference (download_ldpred2_ldref dest)
OUT <- file.path(cfg$ld_dir, "bpred_ldref")  # built panel; must match build_bpred_ldref.py
chroms <- if(length(args)) args else as.character(1:22)
BD <- file.path(OUT, "blocks")
dir.create(BD, recursive=TRUE, showWarnings=FALSE)
map <- readRDS(file.path(SRC, "map.rds"))

export_chr <- function(cc) {
  ci <- which(map$chr == as.integer(cc))
  cmap <- map[ci, ]
  ld <- readRDS(file.path(SRC, sprintf("LD_with_blocks_chr%s.rds", cc)))
  stopifnot(ld@Dim[1] == length(ci))
  g <- as(ld, "generalMatrix")          # full CSC (both triangles), dgCMatrix
  writeBin(as.double(g@x),  file.path(BD, sprintf("chr%s.ld_x.bin", cc)), size=8)
  writeBin(as.integer(g@i), file.path(BD, sprintf("chr%s.ld_i.bin", cc)), size=4)
  writeBin(as.integer(g@p), file.path(BD, sprintf("chr%s.ld_p.bin", cc)), size=4)
  maf <- pmin(cmap$af_UKBB, 1 - cmap$af_UKBB)
  writeBin(as.double(maf), file.path(BD, sprintf("chr%s.maf.bin", cc)), size=8)
  meta <- cmap[, c("block_id", "chr", "pos", "pos_hg38", "a0", "a1", "rsid", "af_UKBB")]
  write.table(meta, file.path(BD, sprintf("chr%s.meta.tsv", cc)),
              sep="\t", quote=FALSE, row.names=FALSE, col.names=FALSE)
  cat(sprintf("chr%s: n=%d nnz=%d blocks=%d\n",
      cc, length(ci), length(g@x), length(rle(cmap$block_id)$lengths)))
  rm(ld, g); gc()
  cc
}

# The five transient files export_chr writes per chromosome. A chromosome is
# only truly exported once all five exist; presence is the authoritative success
# signal (see below).
TRANSIENT_EXT <- c("ld_x.bin", "ld_i.bin", "ld_p.bin", "maf.bin", "meta.tsv")

# Chromosomes whose transient set is incomplete (some/all files missing).
missing_chroms <- function(chroms) {
  Filter(function(cc) !all(file.exists(
    file.path(BD, sprintf("chr%s.%s", cc, TRANSIENT_EXT)))), chroms)
}

# Chromosomes are independent; export them in parallel. Each worker loads one
# chromosome's LD at a time (chr2, the largest, peaks well over a core's worth of
# RAM), so peak memory scales with the core count -- cap it at 8 by default, and
# lower BUILD_CORES further on a memory-constrained machine.
ncores <- suppressWarnings(as.integer(Sys.getenv("BUILD_CORES",
            as.character(min(detectCores(), length(chroms), 8L)))))
if (is.na(ncores) || ncores < 1L) ncores <- 1L
ncores <- min(ncores, length(chroms))

if (ncores > 1L) {
  cat(sprintf("Exporting %d chromosomes on %d cores\n", length(chroms), ncores))
  mclapply(chroms, export_chr, mc.cores=ncores, mc.preschedule=FALSE)
} else {
  for (cc in chroms) export_chr(cc)
}

# Verify by side-effect, not by return value: an mclapply worker killed by a
# signal (e.g. the OOM killer on the memory-hungry chr2 fork) does NOT come back
# as a try-error -- it returns NULL, indistinguishable from a success return, so
# a return-value check silently passes a dropped chromosome. The transient files
# a worker leaves behind are the only trustworthy evidence it finished.
bad <- missing_chroms(chroms)
if (length(bad))
  stop("export did not complete for chr: ", paste(bad, collapse=", "),
       " (a worker likely ran out of memory and was killed; ",
       "retry with fewer BUILD_CORES)", call.=FALSE)

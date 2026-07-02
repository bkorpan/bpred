#!/usr/bin/env Rscript
# Run LDpred2-auto on GWAS summary statistics
#
# Usage: Rscript run_ldpred2.R input.csv output.csv [h2_init] [ncores] [burn_in] [num_iter] [num_chains] [shrink_corr]
#
# Input CSV must have columns: rsid, chr, pos, ref, alt, beta, se, af, N_eff
# Output CSV has columns: rsid, beta_ldpred2

# Require the R packages this baseline uses, failing fast with the exact install
# command if any are missing or not loadable.
required_pkgs <- c("bigsnpr", "bigreadr", "data.table")

loadable <- function(pkg) suppressWarnings(suppressMessages(
  tryCatch({ library(pkg, character.only = TRUE); TRUE },
           error = function(e) FALSE)))

not_loadable <- required_pkgs[!vapply(required_pkgs, loadable, logical(1))]
if (length(not_loadable))
  stop("R package(s) not loadable: ", paste(not_loadable, collapse = ", "),
       ". Install with: Rscript -e 'install.packages(c(",
       paste0('"', not_loadable, '"', collapse = ", "), "))'", call. = FALSE)

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) {
  stop("Usage: Rscript run_ldpred2.R input.csv output.csv [h2_init] [ncores] [burn_in] [num_iter] [num_chains] [shrink_corr]")
}

input_file <- args[1]
output_file <- args[2]
h2_init <- if (length(args) >= 3 && args[3] != "NA") as.numeric(args[3]) else NULL
NCORES <- if (length(args) >= 4) as.integer(args[4]) else 4
BURN_IN <- if (length(args) >= 5) as.integer(args[5]) else 500
NUM_ITER <- if (length(args) >= 6) as.integer(args[6]) else 500
NUM_CHAINS <- if (length(args) >= 7) as.integer(args[7]) else 30
SHRINK_CORR <- if (length(args) >= 8) as.numeric(args[8]) else 0.95

cat("LDpred2-auto\n")
cat("============\n")
cat("Input:", input_file, "\n")
cat("Output:", output_file, "\n")
cat("h2_init:", ifelse(is.null(h2_init), "LDSC estimate", h2_init), "\n")
cat("NCORES:", NCORES, "\n")
cat("burn_in:", BURN_IN, "\n")
cat("num_iter:", NUM_ITER, "\n")
cat("num_chains:", NUM_CHAINS, "\n")
cat("shrink_corr:", SHRINK_CORR, "\n\n")

# LD reference path (the LDpred2 HapMap3+ reference). Set via the Python wrapper
# from config.ldpred2_dir() ({ld_dir}/ldref_hm3_plus); when running this script
# directly, export BPRED_LDREF_HM3_PLUS_DIR to point at that directory.
ld_dir <- Sys.getenv("BPRED_LDREF_HM3_PLUS_DIR")
if (ld_dir == "") {
  stop("Set BPRED_LDREF_HM3_PLUS_DIR to the LDpred2 hm3_plus LD reference directory")
}

# Load HapMap3+ LD reference map
map_file <- file.path(ld_dir, "map.rds")
map_ldref <- readRDS(map_file)
cat("LD reference:", nrow(map_ldref), "SNPs\n")

# Read input summary statistics
cat("\nReading summary statistics...\n")
sumstats <- fread(input_file)
cat("Input SNPs:", nrow(sumstats), "\n")

# Rename columns to match LDpred2 expectations
# Input: rsid, chr, pos, ref, alt, beta, se, af, N_eff
# LDpred2: chr, pos, a0 (ref), a1 (alt), beta, beta_se, n_eff
sumstats_ldpred <- data.frame(
  chr = as.integer(sumstats$chr),
  pos = sumstats$pos,
  a0 = sumstats$ref,
  a1 = sumstats$alt,
  beta = sumstats$beta,
  beta_se = sumstats$se,
  n_eff = sumstats$N_eff,
  rsid = sumstats$rsid
)

# Match to LD reference
cat("\nMatching to LD reference...\n")
info_snp <- snp_match(sumstats_ldpred, map_ldref, strand_flip = FALSE)
info_snp <- info_snp[complete.cases(info_snp), ]
cat("Matched SNPs:", nrow(info_snp), "\n")

# Quality control: filter based on SD consistency
cat("\nApplying QC filters...\n")
sd_ldref <- with(info_snp, sqrt(2 * af_UKBB * (1 - af_UKBB)))
sd_ss <- with(info_snp, 1 / sqrt(n_eff * beta_se^2))

is_bad <- sd_ss < (0.5 * sd_ldref) | sd_ss > (sd_ldref + 0.1) |
          sd_ss < 0.05 | sd_ldref < 0.05

df_beta <- info_snp[!is_bad, ]
cat("SNPs after QC:", nrow(df_beta), "\n")

# Load LD matrices per chromosome
cat("\nLoading LD matrices...\n")
tmp <- tempfile(tmpdir = "working_dir")
dir.create("working_dir", showWarnings = FALSE)

for (chr in 1:22) {
  ld_chr_file <- file.path(ld_dir, paste0("LD_with_blocks_chr", chr, ".rds"))

  ind.chr <- which(df_beta$chr == chr)
  if (length(ind.chr) == 0) next

  ind.chr2 <- df_beta$`_NUM_ID_`[ind.chr]
  ind.chr3 <- match(ind.chr2, which(map_ldref$chr == chr))

  corr_chr <- readRDS(ld_chr_file)[ind.chr3, ind.chr3]

  if (chr == 1) {
    ld <- Matrix::colSums(corr_chr^2)
    corr <- as_SFBM(corr_chr, tmp, compact = TRUE)
  } else {
    ld <- c(ld, Matrix::colSums(corr_chr^2))
    corr$add_columns(corr_chr, nrow(corr))
  }
  cat("  chr", chr, ":", length(ind.chr), "SNPs\n")
}

# Estimate h2 using LDSC if not provided
if (is.null(h2_init)) {
  cat("\nEstimating h2 using LDSC...\n")
  ldsc <- with(df_beta, snp_ldsc(ld, ld_size = nrow(map_ldref),
                                  chi2 = (beta / beta_se)^2,
                                  sample_size = n_eff,
                                  ncores = NCORES))
  h2_est <- ldsc[["h2"]]
  cat("LDSC h2 estimate:", h2_est, "\n")
} else {
  h2_est <- h2_init
  cat("\nUsing provided h2:", h2_est, "\n")
}

# Run LDpred2-auto
cat("\nRunning LDpred2-auto...\n")
cat("  burn_in =", BURN_IN, ", num_iter =", NUM_ITER, ", num_chains =", NUM_CHAINS, "\n")

multi_auto <- snp_ldpred2_auto(
  corr, df_beta,
  h2_init = h2_est,
  vec_p_init = rep(0.01, NUM_CHAINS),
  allow_jump_sign = TRUE,
  shrink_corr = SHRINK_CORR,
  burn_in = BURN_IN,
  num_iter = NUM_ITER,
  ncores = NCORES
)

# Filter best chains and average effect sizes
cat("\nFiltering chains...\n")
range_vals <- sapply(multi_auto, function(auto) diff(range(auto$corr_est)))
keep <- which(range_vals > (0.95 * quantile(range_vals, 0.95, na.rm = TRUE)))
cat("Kept", length(keep), "of", length(multi_auto), "chains\n")

if (length(keep) == 0) {
  cat("WARNING: No chains passed filtering, using all chains\n")
  keep <- seq_along(multi_auto)
}

# Average effect sizes across kept chains
beta_auto <- rowMeans(sapply(multi_auto[keep], function(auto) auto$beta_est))

# Get parameter estimates
h2_estimates <- sapply(multi_auto[keep], function(auto) tail(auto$h2_est, 1))
p_estimates <- sapply(multi_auto[keep], function(auto) tail(auto$p_est, 1))
alpha_estimates <- sapply(multi_auto[keep], function(auto) tail(auto$alpha_est, 1))

cat("\nLDpred2-auto estimates:\n")
cat("  h2 =", mean(h2_estimates), "[", quantile(h2_estimates, 0.025), ",",
    quantile(h2_estimates, 0.975), "]\n")
cat("  p =", mean(p_estimates), "[", quantile(p_estimates, 0.025), ",",
    quantile(p_estimates, 0.975), "]\n")
cat("  alpha =", mean(alpha_estimates), "[", quantile(alpha_estimates, 0.025), ",",
    quantile(alpha_estimates, 0.975), "]\n")

# Create output dataframe with rsid and beta_ldpred2
output_df <- data.frame(
  rsid = df_beta$rsid,
  beta_ldpred2 = beta_auto,
  h2_est = mean(h2_estimates),
  p_est = mean(p_estimates),
  alpha_est = mean(alpha_estimates)
)

# Write output
fwrite(output_df, output_file)
cat("\nWrote", nrow(output_df), "SNPs to", output_file, "\n")

# Clean up temporary SFBM files
cat("Cleaning up temporary files...\n")
unlink(paste0(tmp, ".sbk"))
cat("Done.\n")

"""
Python wrapper for running LDpred2-auto via R script.
"""

import pandas as pd
import subprocess
import os

from ..core import config


def run_ldpred2(gwas_df, h2_init=None, ncores=4, burn_in=500, num_iter=500, num_chains=30, shrink_corr=0.95):
    """
    Run LDpred2-auto on GWAS summary statistics.

    Parameters:
    -----------
    gwas_df : pandas.DataFrame
        GWAS summary statistics with columns:
        rsid, chr, pos_hg19, ref, alt, beta, se, af, N_eff
        (pos_hg19 is written out as `pos` for the R script, whose LD reference
        is GRCh37)
    h2_init : float, optional
        Initial heritability estimate. If None, LDSC will be used.
    ncores : int
        Number of cores for parallel processing.
    burn_in : int
        Number of burn-in iterations.
    num_iter : int
        Number of MCMC iterations after burn-in.
    num_chains : int
        Number of chains (different p initializations).
    shrink_corr : float
        Shrinkage coefficient for LD correlations (0.95 = 5% shrinkage).

    Returns:
    --------
    results : dict
        Dictionary with keys:
        - 'weights': posterior effect sizes (aligned to input)
        - 'h2_est': heritability estimate
        - 'p_est': polygenicity estimate
        - 'alpha_est': alpha estimate
        - 'n_snps': number of SNPs in output
    """
    cfg = config.get_config()
    working_dir = cfg["working_dir"]
    ldpred2_dir = os.path.join(working_dir, "ldpred2_files")
    os.makedirs(ldpred2_dir, exist_ok=True)

    input_file = os.path.join(ldpred2_dir, "input.csv")
    output_file = os.path.join(ldpred2_dir, "output.csv")

    # Write input file. The R script (and its GRCh37 LD reference) expects a
    # `pos` column, so feed it the hg19 coordinate under that name.
    gwas_df.rename(columns={'pos_hg19': 'pos'}).to_csv(input_file, index=False)

    # Build command
    script_path = os.path.join(os.path.dirname(__file__), "run_ldpred2.R")
    cmd = [
        "Rscript", script_path, input_file, output_file,
        str(h2_init) if h2_init is not None else "NA",
        str(ncores), str(burn_in), str(num_iter), str(num_chains), str(shrink_corr)
    ]

    # Run LDpred2. Pass the LD reference directory through the environment so
    # config.json stays the single source of truth (run_ldpred2.R reads
    # BPRED_LDREF_HM3_PLUS_DIR).
    env = dict(os.environ, BPRED_LDREF_HM3_PLUS_DIR=config.ldpred2_dir())
    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True, env=env)

    if result.returncode != 0:
        print("Error running LDpred2:")
        print(result.stdout)
        print(result.stderr)
        raise RuntimeError("LDpred2 failed")

    print(result.stdout)
    if result.stderr:
        print(result.stderr)

    # Read output
    output_df = pd.read_csv(output_file)

    # Align output to input order
    # Create mapping from rsid to beta_ldpred2
    beta_map = dict(zip(output_df['rsid'], output_df['beta_ldpred2']))

    # Get aligned beta values (0 for missing SNPs)
    weights = gwas_df['rsid'].map(beta_map).fillna(0.0).values

    results = {
        'weights': weights,
        'h2_est': output_df['h2_est'].iloc[0],
        'p_est': output_df['p_est'].iloc[0],
        'alpha_est': output_df['alpha_est'].iloc[0],
        'n_snps': len(output_df),
        'output_df': output_df
    }

    return results

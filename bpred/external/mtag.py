import pandas as pd
import subprocess
import tempfile
import os
import shutil
from ..core import config
from ..core.gwas import get_n_vec

def run_mtag(dataframes, mtag_path=None, conda_env_python=None):
    """
    Runs MTAG on multiple GWAS summary statistics dataframes.

    MTAG (https://github.com/JonJala/mtag) must be installed separately. By
    default the path to mtag.py and the interpreter used to run it are taken
    from config.json ("mtag_path" and "mtag_python"); pass them explicitly to
    override.

    Parameters:
    dataframes : list of pandas.DataFrame
        List of dataframes containing GWAS summary statistics. Each dataframe must have the following columns:
        ['gfid', 'chr', 'pos_hg19', 'ref', 'alt', 'idx', 'af', 'beta', 'se', 'p_value', 'z_score', 'N_eff'].
        "gfid" is the snpid, "alt" is the effect allele, "ref" is the other allele,
        "af" is the frequency of the effect allele, "N_eff" is the SNP sample size.

    mtag_path : str, optional
        Path to the mtag.py script. Defaults to config["mtag_path"].

    conda_env_python : str, optional
        Python interpreter used to run MTAG (e.g. the one in MTAG's conda
        environment). Defaults to config["mtag_python"].

    Returns:
    mtag_results : list of pandas.DataFrame
        List of dataframes with MTAG results merged back into the original dataframes.
    """

    cfg = config.get_config()
    if mtag_path is None:
        mtag_path = cfg["mtag_path"]
    if conda_env_python is None:
        conda_env_python = cfg["mtag_python"]

    working_dir = cfg["working_dir"]
    mtag_dir = os.path.join(working_dir, "mtag_files")
    os.makedirs(mtag_dir, exist_ok=True)
    input_file_paths = []

    # For each dataframe, create temp input file
    for i, df in enumerate(dataframes):
        input_file_path = os.path.join(mtag_dir, f"input_trait_{i+1}.txt")
        df.to_csv(input_file_path, sep='\t', index=False, na_rep='NA')
        input_file_paths.append(input_file_path)

    # Prepare the command to run mtag.py
    sumstats_files = ','.join(input_file_paths)

    # Prepare the output file prefix
    output_prefix = os.path.join(mtag_dir, "output")

    # Build the mtag.py command
    cmd = [
        conda_env_python, mtag_path,
        '--maf_min', '0',
        '--n_min', '0',
        '--sumstats', sumstats_files,
        '--out', output_prefix,
        '--stream_stdout',
        '--snp_name', 'rsid',
        '--chr_name', 'chr',
        '--bpos_name', 'pos_hg19',
        '--a1_name', 'alt',
        '--a2_name', 'ref',
        '--eaf_name', 'af',
        '--z_name', 'z_score',
        '--n_name', 'N_eff',
    ]

    # Run mtag.py via subprocess
    result = subprocess.run(cmd, capture_output=True, text=True)
    # Check if the command was successful
    if result.returncode != 0:
        print("Error running MTAG:")
        print(result.stdout)
        print(result.stderr)
        raise RuntimeError("MTAG failed")
    print(result.stdout)
    print(result.stderr)

    # Read the MTAG output files back into dataframes
    mtag_results = []

    for i in range(len(dataframes)):
        mtag_output_file = f"{output_prefix}_trait_{i+1}.txt"
        df_mtag = pd.read_csv(mtag_output_file, sep='\t')

        # Map MTAG columns to original columns
        df_mtag.rename(columns={
            'SNP': 'rsid',
            'CHR': 'chr',
            'BP': 'pos_hg19',
            'A1': 'alt',
            'A2': 'ref',
            'FRQ': 'af',
            'mtag_beta': 'beta',
            'mtag_se': 'se',
            'mtag_pval': 'p_value',
            'mtag_z': 'z_score',
            'N': 'N_eff',
        }, inplace=True)

        # Merge MTAG results back into the original dataframe
        # We'll use 'gfid' as the key
        df_orig = dataframes[i]
        df_mtag = df_mtag.drop(columns=['chr', 'pos_hg19'])
        df_merged = df_orig.merge(
            df_mtag,
            on='rsid',
            how='inner',
            suffixes=('_old', '')
        )
        df_merged = df_merged[[col for col in df_merged.columns if not col.endswith('_old')]]
        df_merged['N_eff'] = get_n_vec(df_merged['af'], df_merged['se'])

        mtag_results.append(df_merged)

    return mtag_results

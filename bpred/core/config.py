import json
import os
from pathlib import Path


def get_config():
    defaults = {
        # Working directory for harmonized GWAS caches and intermediate files.
        "working_dir": "working_dir",
        # Base directory for LD data. The built bpred LD reference lives in
        # {ld_dir}/bpred_ldref and the raw LDpred2 reference in
        # {ld_dir}/ldref_hm3_plus -- see ldref_dir() and ldpred2_dir().
        "ld_dir": "working_dir/ld",
        # Raw GWAS summary statistics, laid out as {gwas_dir}/{file}.
        "gwas_dir": "working_dir/gwases",
        # External MTAG (optional): path to mtag.py and the interpreter to run it.
        "mtag_path": "mtag/mtag.py",
        "mtag_python": "python",
    }

    config_path = Path(__file__).parent.parent.parent / "config.json"
    if config_path.exists():
        with open(config_path, encoding="utf-8") as f:
            defaults.update(json.load(f))

    return defaults


def ldref_dir():
    """Built bpred LD reference (snps.parquet + blocks/), consumed by the
    models. Lives in {ld_dir}/bpred_ldref."""
    return os.path.join(get_config()["ld_dir"], "bpred_ldref")


def ldpred2_dir():
    """Raw LDpred2 HapMap3+ reference: the download_ldpred2_ldref destination, the
    build_bpred_ldref source, and the LDpred2-auto baseline LD. Lives in
    {ld_dir}/ldref_hm3_plus (the on-disk name keeps LDpred2's own term)."""
    return os.path.join(get_config()["ld_dir"], "ldref_hm3_plus")

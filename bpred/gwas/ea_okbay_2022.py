"""EA -- Okbay et al. (2022) educational-attainment GWAS (EA4).

These sumstats require a data-access account and cannot be downloaded
programmatically. Request and download the EA4 results (additive model,
excluding 23andMe) from the Social Science Genetic Association Consortium
(SSGAC) data portal:

    https://thessgac.org/

Place the downloaded file at:

    {gwas_dir}/EA4_additive_excl_23andMe.txt.gz

Citation: Okbay A, Wu Y, Wang N, et al. (2022). Polygenic prediction of
          educational attainment within and between families from genome-wide
          association analyses in 3 million individuals. Nature Genetics 54,
          437-449.
"""
import os

from ..core import config, gwas

NAME = "ea_okbay_2022"
TRAIT = "EA"
FILENAME = "EA4_additive_excl_23andMe.txt.gz"
SEPARATOR = "\t"
BUILD = "hg19"  # EA4 positions are GRCh37
COLUMN_MAP = {
    "rsid": "rsID",
    "chr": "Chr",
    "pos": "BP",
    "effect_allele": "Effect_allele",
    "other_allele": "Other_allele",
    "beta": "Beta",
    "se": "SE_unadj",
    "p_value": "P_unadj",
}


def _raw_path():
    return os.path.join(config.get_config()["gwas_dir"], FILENAME)


def load(invalidate=False):
    """Return the harmonized Okbay 2022 (EA4) GWAS."""
    path = _raw_path()
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. The EA4 sumstats require an SSGAC data-access "
            f"account; see the module docstring in bpred/gwas/{NAME}.py for "
            "how to obtain them.")
    return gwas.harmonized_gwas(NAME, path, COLUMN_MAP, SEPARATOR, build=BUILD,
                                invalidate=invalidate)

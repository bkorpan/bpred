"""IQ -- Savage, Jansen et al. (2018) intelligence GWAS meta-analysis.

Source:   https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/GCST006001-GCST007000/GCST006250/SavageJansen_IntMeta_sumstats.zip
Citation: Savage JE, Jansen PR, Stringer S, et al. (2018). Genome-wide
          association meta-analysis in 269,867 individuals identifies new
          genetic and functional links to intelligence. Nature Genetics 50,
          912-919.

Run `python -m bpred.gwas.iq_savage_jansen_2018` to download the sumstats into
gwas_dir, then call load().
"""
import glob
import os
import shutil
import tempfile
import urllib.request
import zipfile

from ..core import config, gwas

NAME = "iq_savage_jansen_2018"
TRAIT = "IQ"
BUILD = "hg19"  # Savage-Jansen 2018 positions are GRCh37
SOURCE = ("https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/"
          "GCST006001-GCST007000/GCST006250/SavageJansen_IntMeta_sumstats.zip")
FILENAME = "SavageJansen_2018_intelligence_metaanalysis.txt"
SEPARATOR = "\t"
COLUMN_MAP = {
    "rsid": "SNP",
    "chr": "CHR",
    "pos": "POS",
    "effect_allele": "A1",
    "other_allele": "A2",
    "beta": "stdBeta",
    "se": "SE",
    "p_value": "P",
    "N_eff": "N_analyzed",
}


def _raw_path():
    return os.path.join(config.get_config()["gwas_dir"], FILENAME)


def download():
    """Download the archive and extract just the sumstats file into gwas_dir.

    The archive nests the file under a subdirectory and ships extra files
    (checksum, readme, macOS metadata); everything except FILENAME, and the
    archive itself, is discarded.
    """
    dest = config.get_config()["gwas_dir"]
    os.makedirs(dest, exist_ok=True)
    zip_path = os.path.join(dest, "SavageJansen_IntMeta_sumstats.zip")
    # Download to a .part sibling then rename, so an interrupted transfer never
    # leaves a truncated archive at the real path.
    part_path = zip_path + ".part"
    print(f"Downloading {SOURCE}")
    try:
        urllib.request.urlretrieve(SOURCE, part_path)
        if not zipfile.is_zipfile(part_path):
            raise RuntimeError(
                f"Downloaded file from {SOURCE} is not a valid zip "
                "(the source may be unavailable or have moved).")
        os.replace(part_path, zip_path)
    finally:
        if os.path.exists(part_path):
            os.remove(part_path)

    print(f"Extracting {FILENAME}")
    tmp_dir = tempfile.mkdtemp(dir=dest)
    try:
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(tmp_dir)
        hits = glob.glob(os.path.join(tmp_dir, "**", FILENAME), recursive=True)
        if not hits:
            raise FileNotFoundError(f"{FILENAME} not found in {SOURCE}")
        os.replace(hits[0], _raw_path())
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        os.remove(zip_path)
    print(f"Sumstats ready at {_raw_path()}")


def load(invalidate=False):
    """Return the harmonized Savage-Jansen 2018 GWAS, downloading if needed."""
    if not os.path.exists(_raw_path()):
        download()
    return gwas.harmonized_gwas(NAME, _raw_path(), COLUMN_MAP, SEPARATOR, build=BUILD,
                                invalidate=invalidate)


if __name__ == "__main__":
    download()

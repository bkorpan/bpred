"""Per-GWAS loaders.

Each module describes one summary-statistics dataset: where to obtain it, the
canonical column map, and a `load()` returning the harmonized DataFrame (cached
to working_dir/harmonized_gwas/). Modules expose NAME and TRAIT; downloadable
datasets also expose `download()`.
"""

"""Tests for the windowed block-diagonal LD storage."""
import numpy as np

from ..core.block_ld import (BlockLD, extract_windowed, fill_windowed,
                             measure_windowed)


def _random_banded_block(n, bw, rng):
    """A symmetric block with unit diagonal, nonzero only within bandwidth bw."""
    R = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i, min(n, i + bw)):
            R[i, j] = R[j, i] = rng.uniform(-0.9, 0.9) if j > i else 1.0
    return R


def _random_block_diag(sizes, bw=4, seed=0):
    rng = np.random.default_rng(seed)
    return [_random_banded_block(int(n), bw, rng) for n in sizes]


def test_band_reconstruct_lossless():
    """from_blocks -> reconstruct_block recovers the dense blocks exactly."""
    blocks = _random_block_diag([5, 1, 8, 12], bw=3, seed=1)
    w = BlockLD.from_blocks(blocks)
    assert w.n_snps == sum(b.shape[0] for b in blocks)
    for b, dense in enumerate(blocks):
        assert np.array_equal(w.reconstruct_block(b), dense)
    # banding drops the out-of-band zeros
    assert w.array.size < sum(b.size for b in blocks)


def test_window_confined_to_blocks():
    """Each row's band stays inside its own block (cross-block corr is zero)."""
    blocks = _random_block_diag([6, 9, 4], bw=3, seed=2)
    w = BlockLD.from_blocks(blocks)
    starts = w.block_starts
    sizes = w.sizes
    for b in range(w.n_blocks):
        lo, hi = int(starts[b]), int(starts[b] + sizes[b])
        for i in range(lo, hi):
            assert lo <= w.window_starts[i]
            assert w.window_starts[i] + w.window_widths[i] <= hi


def test_extract_matches_dense_subset():
    """Subsetting the windowed matrix equals banding the dense submatrix."""
    blocks = _random_block_diag([10, 7], bw=4, seed=3)
    w = BlockLD.from_blocks(blocks)
    n = w.n_snps
    keep = np.array(sorted(np.random.default_rng(4).choice(n, n - 5, replace=False)),
                    dtype=np.int64)
    na, ns, nw, nri = extract_windowed(w.array, w.window_starts, w.window_widths, keep)

    # reconstruct the extracted matrix densely and compare to dense[keep][:, keep]
    dense_full = np.zeros((n, n), dtype=np.float32)
    off = 0
    for dense in blocks:
        m = dense.shape[0]
        dense_full[off:off + m, off:off + m] = dense
        off += m
    expected = dense_full[np.ix_(keep, keep)]

    got = np.zeros((len(keep), len(keep)), dtype=np.float32)
    for i in range(len(keep)):
        s = int(ns[i]); ww = int(nw[i]); ri = int(nri[i])
        got[i, s:s + ww] = na[ri:ri + ww]
    assert np.array_equal(got, expected)


def test_measure_fill_matches_extract():
    """measure_windowed + fill_windowed reproduce extract_windowed exactly
    (the two-pass loader path used by get_block_ld)."""
    blocks = _random_block_diag([10, 7], bw=4, seed=6)
    w = BlockLD.from_blocks(blocks)
    n = w.n_snps
    keep = np.array(sorted(np.random.default_rng(7).choice(n, n - 4, replace=False)),
                    dtype=np.int64)
    na, ns, nw, _ = extract_windowed(w.array, w.window_starts, w.window_widths, keep)

    m_ns, m_nw, total = measure_windowed(w.window_starts, w.window_widths, keep)
    assert np.array_equal(m_ns, ns)
    assert np.array_equal(m_nw, nw)
    assert total == len(na)

    out = np.empty(total, dtype=np.float32)
    off = fill_windowed(w.array, w.window_starts, w.window_widths, keep, out, 0)
    assert off == total
    assert np.array_equal(out, na)


def test_apply_shrinkage_matches_dense():
    """Windowed shrinkage equals dense shrinkage (off-diagonal * c, diag = 1)."""
    blocks = _random_block_diag([6, 5], bw=3, seed=5)
    w = BlockLD.from_blocks(blocks)
    c = 0.9
    w.apply_shrinkage(c)
    for b, dense in enumerate(blocks):
        exp = dense * np.float32(c)
        np.fill_diagonal(exp, 1.0)
        assert np.allclose(w.reconstruct_block(b), exp, atol=1e-6)

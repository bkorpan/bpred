"""Block-diagonal LD matrix, stored as per-row windowed (banded) rows.

The hm3_plus reference LD is computed within a fixed genetic-distance window, so
within each LD block a SNP only correlates with nearby SNPs: every row is a
contiguous band around the diagonal. ``BlockLD`` stores just those bands instead
of the full dense block, which is where the storage (and the Gibbs residual-
update bandwidth) is dominated for the large low-recombination blocks (e.g. chr1
blocks are ~75% out-of-window zeros under dense storage).

Layout (all symmetric — each row holds its full left+right window):
  array          flat float32, row bands concatenated in SNP order
  window_starts  global column index where row i's band begins
  window_widths  width of row i's band (band covers columns
                 [window_starts[i], window_starts[i] + window_widths[i]))
  row_idxs       offset into ``array`` where row i's band begins
  sizes          block sizes (the block partition is kept for the parallel
                 Gibbs sweep and the exact per-block R^-1 z solves)

Bands never cross block boundaries (cross-block correlation is zero), so the
block partition still cleanly carves the SNPs into independent parallel tasks.
The Gibbs kernels consume the band arrays directly; everything else (pgs_var,
the cross-trait R^-1 z solves, simulation signal/noise, Cholesky precompute)
goes through ``iter_blocks``, which reconstructs dense blocks on demand.
"""
import os

import numpy as np
import numba
import threadpoolctl


def get_row_idxs(window_widths):
    """Starting position in the flat array for each row (exclusive cumsum)."""
    return np.cumsum(np.insert(window_widths, 0, 0)[:-1])


# ============================================================================
# Lower-triangular on-disk storage
#
# The windowed band is symmetric (row i's band mirrors column i), so on disk we
# keep only each row's lower band -- columns [start_i, i], i.e. up to and
# including the diagonal -- halving the stored float data. `starts` are the same
# as for the full band (the lower band's left edge IS the row's first nonzero);
# `widths` on disk are the lower widths (i - start_i + 1). symmetrize() rebuilds
# the full symmetric band on load: the upper part of row i is filled from the
# lower bands of the later rows (R[i, j] = R[j, i] for j > i).
# ============================================================================

@numba.njit(cache=True)
def full_widths_from_lower(starts, block_sizes):
    """Full (symmetric) band width per row from the lower-band `starts`.

    Row i's band reaches right to the last row j whose lower band still covers
    column i (starts[j] <= i). Within a block `starts` is non-decreasing, so a
    single forward pointer finds that j in O(block size).
    """
    n = len(starts)
    fw = np.empty(n, np.int64)
    b0 = 0
    for bs in block_sizes:
        b1 = b0 + bs
        j = b0
        for i in range(b0, b1):
            if j < i:
                j = i                     # starts[i] <= i, so j reaches i
            while j + 1 < b1 and starts[j + 1] <= i:
                j += 1
            fw[i] = j - starts[i] + 1
        b0 = b1
    return fw


@numba.njit(cache=True, parallel=True)
def symmetrize(lower, lower_starts, lower_widths, lower_row_idxs,
               full_widths, full_row_idxs):
    """Rebuild the full symmetric band array from the stored lower bands.

    For row i: the lower part [start_i, i] is copied straight from `lower`; the
    upper part (columns j > i) is read from row j's lower band at column i
    (lower[row_idxs[j] + (i - start_j)]), which exists exactly when start_j <= i.
    Returns the full float32 band array that the kernels consume.
    """
    n = len(lower_starts)
    total = 0
    for i in range(n):
        total += full_widths[i]
    full = np.zeros(total, np.float32)
    for i in numba.prange(n):
        s = lower_starts[i]
        fo = full_row_idxs[i]
        lo = lower_row_idxs[i]
        for k in range(lower_widths[i]):          # lower part [s..i]
            full[fo + k] = lower[lo + k]
        for j in range(i + 1, s + full_widths[i]):  # upper part from row j's band
            sj = lower_starts[j]
            if sj <= i:
                full[fo + (j - s)] = lower[lower_row_idxs[j] + (i - sj)]
    return full


def to_lower(starts, widths, array):
    """Slice a full symmetric band array down to its lower bands for storage.

    Inverse of symmetrize(): returns (lower_widths, lower_array) where row i keeps
    only columns [starts[i], i]. `starts` are unchanged. Used by the panel build.
    """
    starts = np.asarray(starts, np.int64)
    widths = np.asarray(widths, np.int64)
    n = len(starts)
    full_off = get_row_idxs(widths)
    lower_widths = (np.arange(n) - starts + 1).astype(np.int64)
    assert np.all(lower_widths >= 1) and np.all(lower_widths <= widths)
    lower_off = get_row_idxs(lower_widths)
    lower = np.empty(int(lower_widths.sum()), np.float32)
    for i in range(n):
        lower[lower_off[i]:lower_off[i] + lower_widths[i]] = \
            array[full_off[i]:full_off[i] + lower_widths[i]]
    return lower_widths, lower


def load_block_meta(npz):
    """(starts, full_widths, block_sizes) for a block npz, without the float band.

    Reads only the small int arrays (npz members load lazily), so the heavy band
    array is never touched -- used for the metadata/sizing pass of get_block_ld.
    The full band widths are derived from the lower-band starts (symmetric closure).
    """
    starts = npz['starts'].astype(np.int64)
    block_sizes = npz['block_sizes'].astype(np.int64)
    return starts, full_widths_from_lower(starts, block_sizes), block_sizes


def load_block_full(npz):
    """(starts, full_widths, full_array, block_sizes): symmetrize the stored lower
    bands back to the full band."""
    starts = npz['starts'].astype(np.int64)
    block_sizes = npz['block_sizes'].astype(np.int64)
    lower_widths = npz['widths'].astype(np.int64)
    full_widths = full_widths_from_lower(starts, block_sizes)
    full = symmetrize(npz['array'], starts, lower_widths,
                      get_row_idxs(lower_widths), full_widths,
                      get_row_idxs(full_widths))
    return starts, full_widths, full, block_sizes


@numba.njit(cache=True)
def _extract(array, starts, widths, row_idxs, keep, keep_mask, kept_before):
    """Subset a symmetric windowed matrix to the sorted row indices `keep`.

    Drops rows/columns not in `keep` and reindexes into the compact kept space.
    Returns (new_array, new_starts, new_widths, new_row_idxs).
    """
    n_keep = len(keep)
    new_widths = np.empty(n_keep, np.int64)
    new_starts = np.empty(n_keep, np.int64)
    total = 0
    for inew in range(n_keep):
        iold = keep[inew]
        s = starts[iold]
        w = widths[iold]
        cnt = 0
        for k in range(w):
            if keep_mask[s + k]:
                cnt += 1
        new_widths[inew] = cnt
        new_starts[inew] = kept_before[s]
        total += cnt

    new_array = np.empty(total, np.float32)
    new_row_idxs = np.empty(n_keep, np.int64)
    pos = 0
    for inew in range(n_keep):
        iold = keep[inew]
        s = starts[iold]
        w = widths[iold]
        ri = row_idxs[iold]
        new_row_idxs[inew] = pos
        for k in range(w):
            if keep_mask[s + k]:
                new_array[pos] = array[ri + k]
                pos += 1
    return new_array, new_starts, new_widths, new_row_idxs


def extract_windowed(array, starts, widths, keep):
    """Subset a symmetric windowed matrix to `keep` (sorted, unique row indices).

    `starts` are column indices in the *current* index space. The returned arrays
    are in the compact kept-index space (starts re-based to 0..len(keep)-1).
    """
    keep = np.ascontiguousarray(keep, dtype=np.int64)
    n_old = len(widths)
    keep_mask = np.zeros(n_old, dtype=np.bool_)
    keep_mask[keep] = True
    kept_before = np.cumsum(np.concatenate(
        [[0], keep_mask[:-1].astype(np.int64)]))
    row_idxs = get_row_idxs(widths.astype(np.int64))
    return _extract(array, starts.astype(np.int64), widths.astype(np.int64),
                    row_idxs, keep, keep_mask, kept_before)


@numba.njit(cache=True)
def _measure(starts, widths, keep, keep_mask, kept_before):
    """Measurement half of `_extract`: new starts/widths and the kept band length,
    without touching (or needing) the float band values."""
    n_keep = len(keep)
    new_widths = np.empty(n_keep, np.int64)
    new_starts = np.empty(n_keep, np.int64)
    total = 0
    for inew in range(n_keep):
        iold = keep[inew]
        s = starts[iold]
        w = widths[iold]
        cnt = 0
        for k in range(w):
            if keep_mask[s + k]:
                cnt += 1
        new_widths[inew] = cnt
        new_starts[inew] = kept_before[s]
        total += cnt
    return new_starts, new_widths, total


def measure_windowed(starts, widths, keep):
    """Subset metadata only: return (new_starts, new_widths, total_band_len).

    Mirrors `extract_windowed` but reads no float band data, so the band array
    need not be loaded yet -- used to size the destination before a streaming
    fill (see `fill_windowed`). `new_starts` are re-based to the compact kept
    index space, exactly as `extract_windowed` returns them.
    """
    keep = np.ascontiguousarray(keep, dtype=np.int64)
    n_old = len(widths)
    keep_mask = np.zeros(n_old, dtype=np.bool_)
    keep_mask[keep] = True
    kept_before = np.cumsum(np.concatenate(
        [[0], keep_mask[:-1].astype(np.int64)]))
    return _measure(starts.astype(np.int64), widths.astype(np.int64),
                    keep, keep_mask, kept_before)


@numba.njit(cache=True)
def _fill(array, starts, widths, row_idxs, keep, keep_mask, out, out_off):
    """Copy the kept band values into `out` starting at `out_off`; return the
    next free offset (out_off + total kept length)."""
    pos = out_off
    for inew in range(len(keep)):
        iold = keep[inew]
        s = starts[iold]
        w = widths[iold]
        ri = row_idxs[iold]
        for k in range(w):
            if keep_mask[s + k]:
                out[pos] = array[ri + k]
                pos += 1
    return pos


def fill_windowed(array, starts, widths, keep, out, out_off):
    """Write the kept band values of one matrix into preallocated `out`.

    The float `array` is only needed here (not in `measure_windowed`), so a caller
    can size `out` from the measure pass and then load each chromosome's bands one
    at a time to fill its slice. Returns the next free offset in `out`.
    """
    keep = np.ascontiguousarray(keep, dtype=np.int64)
    n_old = len(widths)
    keep_mask = np.zeros(n_old, dtype=np.bool_)
    keep_mask[keep] = True
    row_idxs = get_row_idxs(widths.astype(np.int64))
    return _fill(array, starts.astype(np.int64), widths.astype(np.int64),
                 row_idxs, keep, keep_mask, out, out_off)


@numba.njit(cache=True)
def _band_from_dense(data, sizes):
    """Band a flat block-diagonal dense LD array into windowed storage.

    For each row, the band runs from its first to its last nonzero column
    (inclusive). The dense source has exact zeros outside the genetic-distance
    window, so this is lossless. Returns (array, window_starts, window_widths,
    row_idxs).
    """
    n_blocks = len(sizes)
    n = 0
    for b in range(n_blocks):
        n += sizes[b]

    window_starts = np.empty(n, np.int64)
    window_widths = np.empty(n, np.int64)
    row_idxs = np.empty(n, np.int64)

    base = 0      # offset into flat dense data
    gstart = 0    # global index of the block's first SNP
    total = 0
    for b in range(n_blocks):
        m = sizes[b]
        for r in range(m):
            rowoff = base + r * m
            lo = 0
            while data[rowoff + lo] == 0.0:
                lo += 1
            hi = m - 1
            while data[rowoff + hi] == 0.0:
                hi -= 1
            i = gstart + r
            window_starts[i] = gstart + lo
            window_widths[i] = hi - lo + 1
            row_idxs[i] = total
            total += hi - lo + 1
        base += m * m
        gstart += m

    array = np.empty(total, np.float32)
    base = 0
    gstart = 0
    for b in range(n_blocks):
        m = sizes[b]
        for r in range(m):
            i = gstart + r
            rowoff = base + r * m
            lo_local = window_starts[i] - gstart
            w = window_widths[i]
            pos = row_idxs[i]
            for k in range(w):
                array[pos + k] = data[rowoff + lo_local + k]
        base += m * m
        gstart += m

    return array, window_starts, window_widths, row_idxs


class BlockLD:
    """Block-diagonal LD stored as per-row windowed bands."""

    def __init__(self, array, window_starts, window_widths, row_idxs, sizes):
        self.array = array
        self.window_starts = window_starts
        self.window_widths = window_widths
        self.row_idxs = row_idxs
        self.sizes = sizes

    @property
    def n_snps(self):
        return int(self.sizes.sum())

    @property
    def n_blocks(self):
        return len(self.sizes)

    @property
    def block_starts(self):
        """Per-block global index of the block's first SNP."""
        return np.concatenate([[0], np.cumsum(self.sizes)])[:-1]

    @classmethod
    def from_blocks(cls, blocks):
        """Build losslessly from a list of dense symmetric blocks (in SNP order),
        trimming each row to its nonzero band."""
        sizes = np.array([b.shape[0] for b in blocks], dtype=np.int64)
        data = np.empty(int((sizes * sizes).sum()), dtype=np.float32)
        pos = 0
        for R in blocks:
            mm = R.shape[0] * R.shape[0]
            data[pos:pos + mm] = np.ascontiguousarray(R, dtype=np.float32).reshape(-1)
            pos += mm
        array, window_starts, window_widths, row_idxs = _band_from_dense(data, sizes)
        return cls(array, window_starts, window_widths, row_idxs, sizes)

    def reconstruct_block(self, b):
        """Dense symmetric block b, rebuilt from its rows' bands."""
        m = int(self.sizes[b])
        bs = int(self.block_starts[b])
        dense = np.zeros((m, m), dtype=np.float32)
        for r in range(m):
            i = bs + r
            c0 = int(self.window_starts[i]) - bs
            ww = int(self.window_widths[i])
            ri = int(self.row_idxs[i])
            dense[r, c0:c0 + ww] = self.array[ri:ri + ww]
        return dense

    def iter_blocks(self):
        """Yield (global_start, dense_block) for each block (dense reconstructed)."""
        starts = self.block_starts
        for b in range(self.n_blocks):
            yield int(starts[b]), self.reconstruct_block(b)

    def apply_shrinkage(self, shrink_corr):
        """Multiply off-diagonal band entries by shrink_corr; diagonal stays 1."""
        if shrink_corr >= 1.0:
            return
        self.array *= np.float32(shrink_corr)
        # The diagonal entry of row i sits at offset (i - window_starts[i]).
        i = np.arange(self.n_snps)
        diag_pos = self.row_idxs + (i - self.window_starts)
        self.array[diag_pos] = 1.0


def solve_rinv_blocks(ld, Z, ridge=1e-4):
    """Solve U = R⁻¹Z within each LD block (block-diagonal exact solve).

    ``Z`` is (n_snps, k); returns (n_snps, k) float32. Each block is solved in
    float64 (a small ``ridge`` on the diagonal for numerical stability) and cast
    back to float32 -- float64 costs nothing measurable here (LU on this panel is
    latency/pivot bound, so single precision is no faster) and keeps the solve
    bit-for-bit with the reference.

    Blocks are reconstructed and solved one at a time, letting BLAS thread each
    solve across every core. That beats farming whole blocks out to a thread pool:
    the panel's few ~13k-SNP blocks dominate the runtime, and only intra-block BLAS
    parallelism accelerates their LU (a single worker grinding a 13k block
    single-threaded is the bottleneck otherwise). It is also memory-safe by
    construction -- only one dense block (a few GB) is materialized at a time,
    versus tens on a many-core host. Safe because no numba runs during the
    precompute, so BLAS may use every core without oversubscription.
    """
    Z = np.ascontiguousarray(Z, dtype=np.float32)
    U = np.zeros_like(Z)
    sizes, starts = ld.sizes, ld.block_starts
    with threadpoolctl.threadpool_limits(limits=os.cpu_count() or 1, user_api="blas"):
        for b in range(ld.n_blocks):
            start = int(starts[b])
            m = int(sizes[b])
            R = ld.reconstruct_block(b).astype(np.float64)
            R[np.diag_indices(m)] += ridge
            z = Z[start:start + m].astype(np.float64)
            U[start:start + m] = np.linalg.solve(R, z).astype(np.float32)
    return U

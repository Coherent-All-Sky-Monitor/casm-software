"""
Upper-triangular baseline indexing for visibility matrices.

CASM visibility data is stored as a flattened upper-triangular matrix
(including diagonal for autocorrelations). This module provides utilities
for indexing into this structure.
"""

import numpy as np


def triu_flat_index(n: int, i: int, j: int) -> int:
    """
    Index into flattened upper-triangular (including diagonal).

    The ordering matches np.triu_indices(n): row 0 cols 0..n-1,
    row 1 cols 1..n-1, etc.

    Args:
        n: Matrix dimension (number of inputs)
        i: Row index (must be <= j)
        j: Column index (must be >= i)

    Returns:
        Flat index into the triangular vector

    Raises:
        ValueError: If i > j
    """
    if i > j:
        raise ValueError(f"Expected i <= j, got i={i}, j={j}")
    # Number of elements in rows 0..i-1: sum_{r=0}^{i-1} (n-r) = i*n - i*(i-1)/2
    base = i * n - (i * (i - 1)) // 2
    return base + (j - i)


def triu_to_ij(n: int, flat_idx: int) -> tuple[int, int]:
    """
    Convert flat index back to (i, j) pair.

    Args:
        n: Matrix dimension (number of inputs)
        flat_idx: Flat index into triangular vector

    Returns:
        Tuple of (i, j) where i <= j
    """
    # Find row i by counting elements
    i = 0
    remaining = flat_idx
    while remaining >= (n - i):
        remaining -= (n - i)
        i += 1
    return i, i + remaining


def n_baselines(nsig: int) -> int:
    """
    Number of baselines including autos: nsig*(nsig+1)/2.

    Args:
        nsig: Number of signal inputs

    Returns:
        Total number of baselines (including autocorrelations)
    """
    return nsig * (nsig + 1) // 2


def build_baseline_plan(
    ref: int, targets: list[int], nsig: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build extraction plan for ref->target baselines.

    Given a reference input and list of target inputs, returns the
    indices and conjugation flags needed to extract visibilities
    in the V(ref, target) orientation.

    Args:
        ref: Reference input index
        targets: List of target input indices
        nsig: Number of signal inputs (for validation)

    Returns:
        bl_indices: Array of flat indices into triangular vector
        conjugate: Boolean array, True where conjugation needed

    Raises:
        ValueError: If ref or targets are out of range, or ref in targets
    """
    if not (0 <= ref < nsig):
        raise ValueError(f"ref {ref} out of range 0..{nsig-1}")
    tlist = [int(t) for t in targets]
    if any((t < 0 or t >= nsig) for t in tlist):
        raise ValueError(f"Some targets out of range 0..{nsig-1}")
    if ref in tlist:
        raise ValueError("targets must not include ref")
    if len(set(tlist)) != len(tlist):
        raise ValueError("Duplicate entries in targets")

    bl_indices = np.empty(len(tlist), dtype=np.int64)
    conjugate = np.empty(len(tlist), dtype=bool)

    for k, t in enumerate(tlist):
        i = min(ref, t)
        j = max(ref, t)
        bl_indices[k] = triu_flat_index(nsig, i, j)
        conjugate[k] = ref > t  # If stored as V(t,ref), conjugate to get V(ref,t)

    return bl_indices, conjugate


def extract_baselines(
    data: np.ndarray,
    bl_indices: np.ndarray,
    conjugate: np.ndarray,
) -> np.ndarray:
    """
    Extract and orient baselines as V(ref->target).

    Args:
        data: Visibility data, shape (T, F, nbaseline, 2) for real/imag
              or (T, F, nbaseline) if already complex
        bl_indices: Baseline indices from build_baseline_plan
        conjugate: Conjugation flags from build_baseline_plan

    Returns:
        Complex visibility array, shape (T, F, len(bl_indices))
        oriented as V(ref->target)
    """
    if data.ndim == 4:  # (T, F, nbaseline, 2) real/imag
        sel = data[:, :, bl_indices, :]
        v = sel[..., 0] + 1j * sel[..., 1]
    else:  # Already complex
        v = data[:, :, bl_indices].copy()

    # Apply conjugation where needed
    if np.any(conjugate):
        v[:, :, conjugate] = np.conj(v[:, :, conjugate])

    return v.astype(np.complex64)

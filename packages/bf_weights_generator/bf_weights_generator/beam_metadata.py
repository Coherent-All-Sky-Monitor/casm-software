"""Read-only registry metadata from a saved weights product."""
from __future__ import annotations

import h5py
import hashlib
import numpy as np

from .config import compute_beam_fwhm


def beam_fwhm_from_h5(path) -> tuple[float, float]:
    """Geometry-based E-W/N-S widths at the saved mean frequency, in degrees.

    This reuses the established lambda/D ellipse. It is not an exact array
    response or a per-beam sidelobe model. Use nonzero CB slots across all axes;
    metadata-only legacy files fall back to the saved active mask.
    """
    with h5py.File(path, 'r') as f:
        group = f['array_config']
        positions = np.asarray(group['positions_enu'][:], dtype=float)
        if positions.ndim != 2 or positions.shape[1] != 3:
            raise ValueError('Expected (antenna, 3) ENU positions')
        if 'weights_int8' in f:
            weights = f['weights_int8']
            if weights.ndim != 5 or weights.shape[0] != 2 or weights.shape[-1] > len(positions):
                raise ValueError('Invalid coherent weights axes or slot metadata')
            mask = np.zeros(weights.shape[-1], dtype=bool)
            for start in range(0, weights.shape[1], 64):
                mask |= np.any(weights[:, start:start+64] != 0, axis=(0, 1, 2, 3))
            positions = positions[:len(mask)][mask]
        else:
            for key in ('active_mask', 'include_in_beamforming', 'enabled_mask'):
                if key in group:
                    mask = np.asarray(group[key][:], dtype=bool)
                    if mask.shape != (len(positions),):
                        raise ValueError('Active antenna mask does not match positions')
                    positions = positions[mask]
                    break
        if not len(positions) or not np.isfinite(positions).all():
            raise ValueError('No finite active antenna positions')
        frequency = None
        if 'frequencies_hz' in f:
            frequencies = np.asarray(f['frequencies_hz'][:], dtype=float)
            if not frequencies.size or not np.isfinite(frequencies).all() or np.any(frequencies <= 0):
                raise ValueError('Invalid saved frequency axis')
            frequency = float(frequencies.mean())
    return tuple(float(v) for v in compute_beam_fwhm(positions, freq_hz=frequency))


def cb_payload_md5s(path, known=None):
    """All six canonical CB payload hashes, independent of the upload subset.

    `known` may contain hashes of already serialized selected streams. Missing
    streams are read without creating DADA files or sending any data.
    """
    hashes = {int(k): v for k, v in (known or {}).items()}
    if set(hashes) == set(range(6)):
        return hashes
    with h5py.File(path, 'r') as f:
        weights = f['weights_int8']
        if weights.ndim != 5 or weights.shape[0] != 2 or weights.shape[1] != 3072:
            raise ValueError('Expected six 512-channel coherent subbands')
        for stream in range(6):
            if stream not in hashes:
                hashes[stream] = hashlib.md5(weights[:, stream*512:(stream+1)*512].tobytes()).hexdigest()
    return hashes

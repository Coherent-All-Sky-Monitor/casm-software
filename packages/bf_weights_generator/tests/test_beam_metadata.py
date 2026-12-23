"""No hardware: serialized-payload identities and shared aperture metadata."""

import h5py
import numpy as np
import pytest

from bf_weights_generator.beam_metadata import beam_fwhm_from_h5, cb_payload_md5s
from bf_weights_generator.config import compute_beam_fwhm


def product(tmp_path):
    path = tmp_path/'weights.h5'
    with h5py.File(path, 'w') as f:
        w = np.zeros((2, 3072, 2, 2, 3), dtype='i1')
        w[0, 0, 0, 0, 0] = 1
        w[1, -1, 1, 1, 1] = -1
        f['weights_int8'] = w
        f['array_config/positions_enu'] = [[0,0,0],[3,21,0],[200,200,0]]
        f['array_config/active_mask'] = [True, True, True]  # stale metadata
        f['frequencies_hz'] = [437.5e6]
    return path


def test_width_uses_all_payload_axes_and_excludes_empty_outlier(tmp_path):
    path = product(tmp_path)
    expected = compute_beam_fwhm(np.array([[0,0,0],[3,21,0]]), freq_hz=437.5e6)
    assert beam_fwhm_from_h5(path) == pytest.approx(expected)


def test_subset_has_full_product_identity(tmp_path):
    path = product(tmp_path)
    hashes = cb_payload_md5s(path)
    assert cb_payload_md5s(path, {1: hashes[1], 4: hashes[4]}) == hashes

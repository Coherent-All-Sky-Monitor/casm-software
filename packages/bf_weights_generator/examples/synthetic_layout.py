"""Small synthetic arrays for the examples, with ENU coordinates in metres."""

import numpy as np

from bf_weights_generator.config import ArrayConfig
from bf_weights_generator.snap_weights import Array64Config


def example_array():
    i = np.arange(13)
    return ArrayConfig(positions_enu=np.column_stack((i % 4, i // 4, np.zeros(13))))


def example_layout():
    i = np.arange(16)
    return Array64Config(
        positions_enu=np.column_stack((i % 4, 3 * (i // 4), np.zeros(16))),
        active_mask=np.ones(16, dtype=bool),
        antenna_ids=i + 1,
        pos_ids=[f"ANT{j + 1}" for j in i],
        csv_path="synthetic",
    )

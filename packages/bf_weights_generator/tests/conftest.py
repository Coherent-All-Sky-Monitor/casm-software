import numpy as np
import pytest

from bf_weights_generator import ArrayConfig


@pytest.fixture
def array_config():
    i = np.arange(13)
    return ArrayConfig(positions_enu=np.column_stack((i % 4, i // 4, i * 0.01)))

import numpy as np
import pytest

from gwsl.data import segment


def test_segment_starts_at_or_before_the_requested_time():
    rate, t0 = 16.0, 100.0
    x = np.arange(64 * 16, dtype=float)
    seg, t_start = segment(x, t0, rate, start=102.03, duration=4.0)
    assert t_start == 102.0
    assert len(seg) == 64
    assert seg[0] == x[32]


def test_segment_outside_the_strain_is_an_error():
    with pytest.raises(ValueError):
        segment(np.zeros(160), 100.0, 16.0, start=105.0, duration=8.0)

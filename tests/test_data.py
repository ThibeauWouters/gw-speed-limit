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


def test_a_detector_whose_band_starts_higher_has_no_weight_below_it():
    from gwsl.data import Event, frequency_domain

    rate, duration = 256.0, 4.0
    rng = np.random.default_rng(0)
    strain = {d: (rng.normal(size=int(16 * rate)), 0.0, rate) for d in ("H1", "L1")}
    f = np.linspace(0, rate / 2, 513)
    psd = {d: (f, np.ones_like(f)) for d in ("H1", "L1")}
    settings = {"trigger_time": 10.0, "duration": duration, "post_trigger_duration": 2.0, "tukey_roll_off": 0.4,
                "f_min": {"H1": 30.0, "L1": 20.0}, "f_max": {"H1": 100.0, "L1": 100.0}}
    fd = frequency_domain(Event("test", ["H1", "L1"], strain, psd, settings, {}, {}))
    assert fd.f[0] == 20.0 and fd.f[-1] == 100.0
    below = fd.f < 30.0
    assert np.all(np.isinf(fd.psd["H1"][below])) and np.all(fd.data["H1"][below] == 0)
    assert np.all(np.isfinite(fd.psd["H1"][~below])) and np.all(np.isfinite(fd.psd["L1"]))

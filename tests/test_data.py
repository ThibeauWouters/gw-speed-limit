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


def test_the_window_power_follows_the_release_and_makes_the_windowed_noise_white():
    from gwsl.data import Event, frequency_domain, window_power

    rate, duration = 256.0, 4.0
    rng = np.random.default_rng(1)
    f = np.linspace(0, rate / 2, 513)
    psd = {"H1": (f, np.full_like(f, 2 / rate))}               # the one-sided PSD of unit-variance white noise
    settings = {"trigger_time": 10.0, "duration": duration, "post_trigger_duration": 2.0, "tukey_roll_off": 0.4,
                "f_min": {"H1": 20.0}, "f_max": {"H1": 100.0}}

    def event(release, simulated=False):
        strain = {"H1": (rng.normal(size=int(16 * rate)), 0.0, rate)}
        info = {"release": release, **({"simulated": True} if simulated else {})}
        return Event("test", ["H1"], strain, psd, settings, {}, info)

    assert [window_power(event(r))[0] for r in ("GWTC-2.1", "GWTC-3", "GWTC-1", "GWTC-4.1", "GWTC-5.0", "")] == \
        [True, True, True, False, False, False]
    assert not window_power(event("GWTC-3", simulated=True))[0]
    assert window_power(event("GWTC-5.0"), "all")[0] and not window_power(event("GWTC-3"), "none")[0]
    # the windowed noise, whitened by the PSD with the factor, has 4 df |d|^2 / S of mean 2 (one-sided, complex)
    whitened = []
    for _ in range(200):
        fd = frequency_domain(event("GWTC-2.1"))
        whitened.append(4 * fd.df * np.abs(fd.data["H1"]) ** 2 / fd.psd["H1"])
    w = np.mean(whitened)
    assert abs(w - 2) < 0.05
    plain = frequency_domain(event("GWTC-4.1")).psd["H1"]
    assert np.allclose(fd.psd["H1"] / plain, 1 - 5 / 8 * 0.2, rtol=1e-3)     # mean(w^2) of a Tukey window, alpha 0.2


def test_the_config_gives_the_waveform_start_and_the_roll_off():
    from gwsl.data import config_settings

    settings = {"f_min": {"H1": 20.0, "L1": 20.0}, "tukey_roll_off": 0.4}
    out = config_settings(settings, {"minimum-frequency": "{ H1:20,L1:20, waveform: 10.0  }", "tukey_roll_off": "1.0"})
    assert out["waveform_f_min"] == 10.0 and out["tukey_roll_off"] == 1.0 and len(out["from_config"]) == 2
    assert settings["tukey_roll_off"] == 0.4                                            # the input is not changed
    out = config_settings(settings, {"minimum_frequency": "20", "tukey_roll_off": "0.4"})
    assert "waveform_f_min" not in out and "from_config" not in out
    assert config_settings(settings, None) == settings


def test_the_waveform_starts_at_the_band_without_a_waveform_minimum_frequency():
    from types import SimpleNamespace

    from gwsl.data import waveform_f_min

    fd = SimpleNamespace(f=np.array([20.0, 20.125]))
    assert waveform_f_min(SimpleNamespace(settings={}), fd) == 20.0
    assert waveform_f_min(SimpleNamespace(settings={"waveform_f_min": 13.33}), fd) == 13.33

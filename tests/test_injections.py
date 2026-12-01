import numpy as np
import pytest
from scipy.signal.windows import tukey

from gwsl.data import Event, frequency_domain
from gwsl.injections import Simulator, design_psd, optimal_snr

SETTINGS = {"detectors": ["H1", "L1"], "trigger_time": 1126259462.391, "duration": 4.0, "post_trigger_duration": 2.0,
            "tukey_roll_off": 0.2, "sampling_frequency": 4096.0, "f_min": {"H1": 20.0, "L1": 20.0},
            "f_max": {"H1": 896.0, "L1": 896.0}, "f_ref": 20.0}
SIGNAL = {"M_c": 30.0, "q": 0.8, "chi_1": 0.2, "chi_2": -0.1, "d_L": 800.0, "iota": 0.5, "ra": 1.2, "dec": -1.1,
          "psi": 0.3, "t_c": 0.01}


def simulator():
    return Simulator(Event("test", ["H1", "L1"], {}, {}, SETTINGS, {}, {}))


def test_the_design_curve_is_the_aligo_design_sensitivity():
    f, psd = design_psd("H1")
    assert f[0] == 5.0 and f[-1] == 5000.0
    assert 3e-24 < np.sqrt(psd[np.searchsorted(f, 200.0)]) < 5e-24


def test_the_noise_has_the_design_psd_up_to_the_power_of_the_window():
    sim = simulator()
    rng = np.random.default_rng(1)
    far = dict(SIGNAL, d_L=1e9)
    power = []
    for _ in range(20):
        fd = frequency_domain(sim.event_with(far, 0.0, rng))
        power.append([np.mean(np.abs(fd.data[det]) ** 2 * 2 * fd.df / fd.psd[det]) for det in fd.data])
    w2 = np.mean(tukey(16384, 0.1) ** 2)
    assert abs(np.mean(power) / w2 - 1) < 0.01


def test_the_signal_is_added_to_the_noise_and_has_its_optimal_snr():
    sim = simulator()
    with_signal = frequency_domain(sim.event_with(SIGNAL, 1.0, np.random.default_rng(2)))
    noise = frequency_domain(sim.event_with(dict(SIGNAL, d_L=1e12), 1.0, np.random.default_rng(2)))
    rho2 = sum(4 * with_signal.df * np.sum(np.abs(with_signal.data[det] - noise.data[det]) ** 2 / with_signal.psd[det])
               for det in with_signal.data)
    assert abs(np.sqrt(rho2) / optimal_snr(sim, SIGNAL) - 1) < 0.01


def test_the_design_curves_cover_virgo_and_a_simulator_refuses_a_waveform_it_cannot_simulate():
    f, psd = design_psd("V1")
    assert f[0] == 10.0 and 3e-24 < np.sqrt(psd[np.searchsorted(f, 200.0)]) < 6e-24
    with pytest.raises(NotImplementedError):
        Simulator(Event("test", ["H1", "L1"], {}, {}, SETTINGS, {}, {}), "IMRPhenomXPHM")

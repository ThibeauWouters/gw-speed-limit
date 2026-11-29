import numpy as np

from gwsl.data import FrequencyData
from gwsl.prior import Bounds
from gwsl.search import search, template_bank
from gwsl.waveforms import phenomd


def test_the_bank_covers_the_prior_range_in_chirp_mass_and_respects_the_smallest_mass_ratio():
    M_c, q, chi = template_bank((20.0, 40.0), q_min=0.3)
    assert M_c.min() >= 20.0 and M_c.max() < 40.0 and set(q) == {1.0, 0.5} and set(chi) == {-0.2, 0.15, 0.5}


def test_the_search_finds_a_template_of_the_bank_injected_without_noise():
    df, f = 0.25, np.arange(80, 3585) * 0.25
    bank = template_bank((21.4, 42.0))
    M_c, q, chi = bank[0][40], 0.5, 0.15
    h, _ = phenomd(f, M_c, q, chi, chi, 1.0, 0.0, 20.0)
    psd = np.full(len(f), 1e-46)
    times = {"H1": 2.0371, "L1": 2.0303}
    data = {det: 3e-3 * np.asarray(h) * np.exp(-2j * np.pi * f * t + 0.7j) for det, t in times.items()}
    fd = FrequencyData(f, df, data, {"H1": psd, "L1": psd}, 0.0)
    bounds = Bounds((21.4, 42.0), 0.05, 0.99, (10.0, 1e4), (-0.1, 0.1))
    trigger = search(fd, ["H1", "L1"], 2.0, 20.0, bounds)
    assert (trigger.M_c, trigger.q, trigger.chi) == (M_c, q, chi)
    assert all(abs(trigger.t_detectors[det] - t) < 1 / (4096 * df) for det, t in times.items())
    assert trigger.n_templates == len(bank[0])

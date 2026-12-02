import numpy as np

from gwsl.data import FrequencyData
from gwsl.prior import Bounds
from gwsl.search import matched_filter, search, template_bank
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


def test_filtering_in_batches_gives_the_same_result_and_f_max_cuts_the_band():
    df, f = 0.25, np.arange(80, 3585) * 0.25
    bank = template_bank((21.4, 42.0))
    h, _ = phenomd(f, bank[0][40], 0.5, 0.15, 0.15, 1.0, 0.0, 20.0)
    psd = np.full(len(f), 1e-46)
    data = {det: 3e-3 * np.asarray(h) * np.exp(-2j * np.pi * f * 2.03) for det in ("H1", "L1")}
    fd = FrequencyData(f, df, data, {"H1": psd, "L1": psd}, 0.0)
    whole = [np.asarray(x) for x in matched_filter(fd, ["H1", "L1"], 2.0, 20.0)(*bank)]
    batched = [np.asarray(x) for x in matched_filter(fd, ["H1", "L1"], 2.0, 20.0, batch=7)(*bank)]
    low = [np.asarray(x) for x in matched_filter(fd, ["H1", "L1"], 2.0, 20.0, f_max=300.0)(*bank)]
    assert np.allclose(whole[0], batched[0], rtol=1e-12) and np.array_equal(whole[1], batched[1])
    assert 0.5 * whole[0][40].sum() < low[0][40].sum() < whole[0][40].sum()       # the signal is loudest below 300 Hz


def test_the_single_precision_filter_finds_the_same_template_and_times_with_noise():
    rng = np.random.default_rng(3)
    df, f = 0.25, np.arange(80, 3585) * 0.25
    bank = template_bank((21.4, 42.0))
    h, _ = phenomd(f, bank[0][40], 0.5, 0.15, 0.15, 1.0, 0.0, 20.0)
    psd = 1e-46 * (1 + (50 / f) ** 4 + (f / 300) ** 2)
    data = {det: 2e-3 * np.asarray(h) * np.exp(-2j * np.pi * f * t) + np.sqrt(psd / (4 * df))
            * (rng.normal(size=len(f)) + 1j * rng.normal(size=len(f))) for det, t in (("H1", 2.03), ("L1", 2.04))}
    fd = FrequencyData(f, df, data, {"H1": psd, "L1": psd}, 0.0)
    double = [np.asarray(x) for x in matched_filter(fd, ["H1", "L1"], 2.0, 20.0)(*bank)]
    single = [np.asarray(x) for x in matched_filter(fd, ["H1", "L1"], 2.0, 20.0, single=True)(*bank)]
    j = np.argmax(double[0].sum(axis=1))
    assert np.argmax(single[0].sum(axis=1)) == j and np.array_equal(single[1][j], double[1][j])
    assert np.allclose(single[0], double[0], rtol=1e-3)


def test_the_chirp_mass_prior_from_the_search_spans_the_candidates():
    from gwsl.rungs import search_mc_range

    M_c = np.array([5.0, 10.0, 20.0, 40.0])
    rho2 = np.array([7.0, 9.5, 10.0, 6.0]) ** 2          # the candidates are within 2 of the loudest: 10 and 20
    (lo, hi), (a, b) = search_mc_range(M_c, rho2)
    assert (lo, hi) == (10.0, 20.0)
    assert np.isclose(a, 10 * np.exp(-0.25)) and np.isclose(b, 20 * np.exp(0.8))

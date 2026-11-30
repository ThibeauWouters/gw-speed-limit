import jax.numpy as jnp
import numpy as np

from gwsl.waveforms import INTRINSIC, WAVEFORMS, phenomd, phenomd_nrtidalv2, symmetric_mass_ratio

# h_+ and h_x of IMRPhenomD from LALSimulation (SimInspiralChooseFDWaveform, df = 0.25 Hz, f_min = 20 Hz,
# f_ref = 20 Hz) for M_c = 30, q = 0.8, chi_1 = 0.3, chi_2 = -0.2, d_L = 1 Mpc and iota = 0.7.
LAL = {
    20.0: (2.92564165511437e-20 - 0j, -0 - 2.823567641980073e-20j),
    60.0: (-6.978839907052988e-21 - 6.17762169021888e-22j, -5.962087899043943e-22 + 6.73535205710069e-21j),
    120.0: (-2.3886781721155708e-21 - 2.281145327655048e-21j, -2.2015574335842687e-21 + 2.3053385167999913e-21j),
    220.0: (4.606212967056652e-22 + 2.20835008053674e-21j, 2.131301972224575e-21 - 4.445504753842369e-22j),
    320.0: (-2.6364258397028283e-23 + 2.1400320984451344e-22j, 2.0653675666004216e-22 + 2.5444424058058613e-23j),
}


def test_phenomd_agrees_with_lal():
    f = jnp.array(list(LAL))
    h_plus, h_cross = phenomd(f, 30.0, 0.8, 0.3, -0.2, 1.0, 0.7, 20.0)
    for i, (lal_plus, lal_cross) in enumerate(LAL.values()):
        assert abs(h_plus[i] - lal_plus) < 1e-8 * abs(lal_plus)
        assert abs(h_cross[i] - lal_cross) < 1e-8 * abs(lal_cross)


def test_amplitude_scales_inversely_with_distance():
    f = jnp.linspace(20.0, 300.0, 50)
    near = phenomd(f, 30.0, 0.8, 0.3, -0.2, 100.0, 0.7, 20.0)[0]
    far = phenomd(f, 30.0, 0.8, 0.3, -0.2, 400.0, 0.7, 20.0)[0]
    assert np.allclose(near, 4 * far, rtol=1e-12)


def test_symmetric_mass_ratio_is_a_quarter_for_equal_masses():
    assert symmetric_mass_ratio(1.0) == 0.25


# h_+ and h_x of IMRPhenomD_NRTidalv2 from LALSimulation (SimInspiralChooseFDWaveform, df = 0.25 Hz, f_min = 23 Hz,
# f_ref = 23 Hz) for M_c = 1.1975, q = 0.8, chi_1 = 0.02, chi_2 = -0.01, Lambda_1 = 400, Lambda_2 = 700, d_L = 40 Mpc
# and iota = 0.7.
LAL_NRTIDAL = {
    23.0: (4.595860674178385e-23 + 4.743777314186074e-25j, 4.5782695572713e-25 - 4.435513646715398e-23j),
    100.0: (8.145263447496789e-24 + 4.6723497097320284e-26j, 4.509334022282579e-26 - 7.861079727775451e-24j),
    400.0: (-8.955722563975411e-25 - 1.2395950411649993e-24j, -1.1963462583580226e-24 + 8.643262375618335e-25j),
    1000.0: (-3.2932211411109863e-25 + 2.8958849786636084e-25j, 2.7948491594508258e-25 + 3.178322483777381e-25j),
    1500.0: (1.4848125342323628e-25 - 1.5426421869897358e-25j, -1.4888202575059778e-25 - 1.4330082492283342e-25j),
}


def test_phenomd_nrtidalv2_agrees_with_lal():
    f = jnp.array(list(LAL_NRTIDAL))
    h_plus, h_cross = phenomd_nrtidalv2(f, 1.1975, 0.8, 0.02, -0.01, 400.0, 700.0, 40.0, 0.7, 23.0)
    for i, (lal_plus, lal_cross) in enumerate(LAL_NRTIDAL.values()):
        assert abs(h_plus[i] - lal_plus) < 2e-5 * abs(lal_plus)
        assert abs(h_cross[i] - lal_cross) < 2e-5 * abs(lal_cross)


def test_the_models_by_name_are_the_functions():
    f = jnp.linspace(23.0, 1000.0, 20)
    p = {"M_c": 1.1975, "q": 0.8, "chi_1": 0.02, "chi_2": -0.01, "lambda_1": 400.0, "lambda_2": 700.0, "d_L": 40.0,
         "iota": 0.7}
    by_name = WAVEFORMS["IMRPhenomD_NRTidalv2"](f, p, 23.0)
    direct = phenomd_nrtidalv2(f, 1.1975, 0.8, 0.02, -0.01, 400.0, 700.0, 40.0, 0.7, 23.0)
    assert all(np.array_equal(a, b) for a, b in zip(by_name, direct, strict=True))
    assert set(INTRINSIC["IMRPhenomD_NRTidalv2"]) == set(INTRINSIC["IMRPhenomD"]) | {"lambda_1", "lambda_2"}

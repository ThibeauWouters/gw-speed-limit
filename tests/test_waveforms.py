import jax.numpy as jnp
import numpy as np

from gwsl.waveforms import phenomd, symmetric_mass_ratio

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

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import i0

from gwsl.likelihood import log_i0, phase_marginalised_likelihood

POINTS = Path(__file__).parent / "data" / "gw150914_phenomd_lnl.json"


def test_log_i0_matches_scipy_and_does_not_overflow():
    x = np.array([0.0, 0.5, 3.0, 50.0, 500.0])
    assert np.allclose(log_i0(jnp.asarray(x)), np.log(i0(x)), rtol=1e-12)
    assert np.isfinite(log_i0(jnp.asarray(1e5)))


def test_phase_marginalisation_matches_numerical_integration():
    # exp(ln I_0(|z|)) is the average of exp(Re(z e^{i phi})) over a uniform phase
    z = 3.0 - 4.0j
    phi = np.linspace(0, 2 * np.pi, 20001)[:-1]
    numerical = np.log(np.mean(np.exp(np.real(z * np.exp(1j * phi)))))
    assert abs(float(log_i0(jnp.abs(z))) - numerical) < 1e-10


@pytest.mark.network
def test_gw150914_reference_points():
    from gwsl.data import frequency_domain, load_event

    ref = json.loads(POINTS.read_text())
    event = load_event(ref["event"])
    s = event.settings
    # the reference points were computed without the power of the window in the PSD
    log_likelihood = jax.jit(phase_marginalised_likelihood(frequency_domain(event, rule="none"), event.detectors,
                                                           s["trigger_time"], s["f_ref"]))
    for point in ref["points"]:
        p = {k: jnp.asarray(v) for k, v in point.items() if k != "ln_l"}
        assert abs(float(log_likelihood(p)) - point["ln_l"]) < 1e-8

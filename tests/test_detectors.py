import numpy as np

from gwsl.detectors import detector, response, sidereal_time

GPS = 1126259462.391
RA, DEC, PSI = 1.375, -1.2108, 2.659

# F_+, F_x and the delay from the centre of the Earth from LAL (ComputeDetAMResponse, TimeDelayFromEarthCenter), at
# the GPS time and sky position above. LAL stores the response tensors in single precision, hence the tolerance.
LAL = {
    "H1": (-0.6219635148494436, 0.06828695463845709, 0.0115777852178058),
    "L1": (0.496233332841599, 0.09984440398338323, 0.004405872793047299),
    "V1": (0.6589598680632163, -0.028856835733592004, 0.012032757897293333),
}
LAL_GMST = np.mod(36137.05523398713, 2 * np.pi)


def test_sidereal_time_agrees_with_lal():
    assert abs(sidereal_time(GPS) - LAL_GMST) < 1e-8


def test_response_agrees_with_lal():
    for name, (f_plus, f_cross, delay) in LAL.items():
        a, b, c = response(detector(name), RA, DEC, PSI, LAL_GMST)
        assert abs(a - f_plus) < 1e-7 and abs(b - f_cross) < 1e-7
        assert abs(c - delay) < 1e-12


def test_total_response_does_not_depend_on_polarisation_angle():
    h1 = detector("H1")
    totals = [sum(float(x) ** 2 for x in response(h1, RA, DEC, psi, LAL_GMST)[:2]) for psi in np.linspace(0, np.pi, 7)]
    assert np.ptp(totals) < 1e-12


def test_delay_between_sites_is_below_the_light_travel_time():
    h1, l1 = detector("H1"), detector("L1")
    light_time = np.linalg.norm(h1.vertex - l1.vertex) / 299792458.0
    for ra in np.linspace(0, 2 * np.pi, 9):
        dt = response(h1, ra, DEC, PSI, LAL_GMST)[2] - response(l1, ra, DEC, PSI, LAL_GMST)[2]
        assert abs(dt) <= light_time + 1e-15

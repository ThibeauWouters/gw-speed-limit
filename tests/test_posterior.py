import numpy as np

from gwsl import posterior
from gwsl.cards import load_samples
from gwsl.compare import exact_draws


def write_samples(run, rng, n=2000, exact=True):
    run.mkdir(parents=True)
    keys = ("M_c", "q", "a_1", "a_2", "tilt_1", "tilt_2", "phi_12", "phi_jl", "theta_jn", "d_L", "ra", "dec", "psi",
            "t_c")
    samples = {k: rng.uniform(0.1, 1.0, n) for k in keys}
    np.savez(run / "samples.npz", weights=rng.uniform(size=n), log_likelihood=rng.normal(size=n),
             lnq=np.log(samples["q"]), **samples)
    if exact:
        index = np.sort(rng.choice(n, 300, replace=False))
        w = rng.uniform(size=300)
        np.savez(run / "exact.npz", index=index, count=np.ones(300, int), weights=w / w.sum(),
                 log_likelihood_binned=np.zeros(300), log_likelihood_exact=np.zeros(300))
    (run / "result.json").write_text("{}")


def test_the_card_data_of_a_reweighted_run_reads_back_as_its_samples_do(tmp_path):
    rng = np.random.default_rng(0)
    full, slim = tmp_path / "full", tmp_path / "slim"
    write_samples(full, rng)
    path = posterior.write(full)
    slim.mkdir()
    path.rename(slim / posterior.CARD_DATA)
    for name in ("exact.npz", "result.json"):
        (slim / name).write_bytes((full / name).read_bytes())
    keys = ["M_c", "q", "a_1", "a_2", "tilt_1", "tilt_2", "d_L", "t_c"]
    a, b = posterior.read(full, keys), posterior.read(slim, keys)
    assert a[2] and b[2] and np.array_equal(a[1], b[1])
    assert all(np.array_equal(a[0][k], b[0][k]) for k in keys) and len(b[1]) == 300
    run = lambda d: {"dir": d}
    (x, w), (y, v) = load_samples(run(full), ["M_c", "q", "chi_eff", "chi_p", "d_L"]), load_samples(
        run(slim), ["M_c", "q", "chi_eff", "chi_p", "d_L"])
    assert np.array_equal(w, v) and all(np.array_equal(x[k], y[k]) for k in x)
    for k, v in exact_draws(full).items():
        assert np.array_equal(v, exact_draws(slim)[k])


def test_a_run_that_has_not_been_reweighted_gets_no_card_data_and_is_read_from_its_samples(tmp_path):
    rng = np.random.default_rng(1)
    write_samples(tmp_path / "run", rng, exact=False)
    assert posterior.write(tmp_path / "run") is None
    x, w, exact = posterior.read(tmp_path / "run", ["M_c"])
    assert not exact and len(w) == 2000 and len(x["M_c"]) == 2000

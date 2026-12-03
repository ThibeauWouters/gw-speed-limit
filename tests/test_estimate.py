from types import MappingProxyType

import jax.numpy as jnp
import numpy as np
import pytest
from test_de import UnitSquare

from gwsl.de import de_nested_sampling
from gwsl.detectors import detector, response, sidereal_time
from gwsl.estimate import _sky, rescale, stage_plan, stage_time, time_stage
from gwsl.prior import Bounds, Prior
from gwsl.sampler import IterationLimit, Result, nested_sampling


def _gaussian(p):
    return -0.5 * ((p["x"] - 0.4) ** 2 + (p["y"] - 0.6) ** 2) / 0.05 ** 2


def test_a_run_cut_short_raises_with_the_iterations_it_ran_and_their_time():
    with pytest.raises(IterationLimit) as e:
        de_nested_sampling(_gaussian, UnitSquare(), {"x": (0.0, 1.0), "y": (0.0, 1.0)}, n_live=256, n_delete=64,
                           n_steps=10, max_iter=3, log=None)
    assert e.value.n_iterations == 3 and e.value.time_sampling > 0 and e.value.times is None


def test_the_slice_sampler_cut_short_gives_the_time_of_each_iteration():
    class Square(UnitSquare):
        periodic = MappingProxyType({})

        def sample(self, rng, n):
            return {"x": rng.random(n), "y": rng.random(n)}

    with pytest.raises(IterationLimit) as e:
        nested_sampling(_gaussian, Square(), n_live=100, n_delete=10, n_inner_per_dim=2, log=None, max_iter=4)
    assert e.value.n_iterations == 4 and len(e.value.times) == 4 and np.all(np.diff(e.value.times) > 0)
    assert e.value.time_sampling == e.value.times[-1]


def _fake_run(overhead, per_iteration, n_total, times=False, first_call=0.0):
    """A stage of n_total iterations whose time is overhead + per_iteration * n (the first iteration twice as long),
    with first_call more for the first call of the stage."""
    clock = lambda n: overhead + per_iteration * (n + (n > 0))
    calls = []

    def run(max_iter):
        extra = 0.0 if calls else first_call
        calls.append(max_iter)
        if max_iter < n_total:
            raise IterationLimit(max_iter, clock(max_iter) + extra, 1.0,
                                 [clock(i + 1) + extra for i in range(max_iter)] if times else None)
        return Result({}, np.ones(1), 0.0, 0.0, n_total, clock(n_total) + extra, 1.0)

    return run, clock


@pytest.mark.parametrize("one_loop", [True, False])
def test_the_time_of_a_stage_is_scaled_from_its_first_iterations(one_loop):
    run, clock = _fake_run(0.5, 2.0, 300, times=not one_loop, first_call=7.0)
    record = time_stage(run, n_iterations=20, warm_up=5, one_loop=one_loop)
    assert record["n_timed"] == 20 and not record["complete"]
    assert record["time_per_iteration"] == pytest.approx(2.0)
    assert stage_time(record, 300) == pytest.approx(clock(300) + 7.0)
    short, _ = _fake_run(0.5, 2.0, 12, times=not one_loop)            # a stage shorter than the iterations timed
    record = time_stage(short, n_iterations=20, warm_up=5, one_loop=one_loop)
    assert record["complete"] and stage_time(record, 12) == pytest.approx(clock(12))


def _reference(n_iterations, aligned=None):
    stages = [{"n_iterations": n, "time_sampling": float(n), "log_evidence": 0.0, "fiducial": {"M_c": 30.0 + i},
               "t_detectors": {"H1": 0.0}} for i, n in enumerate(n_iterations)]
    ref = {"rung": "rung8", "stages": stages}
    if aligned is not None:
        ref["aligned"] = {"stages": [dict(s, fiducial={"M_c": 20.0}) for s in stages[:aligned]], "best": {"M_c": 21.0}}
        ref["stages"] = [{k: v for k, v in s.items() if k != "t_detectors"} for s in stages]
    return ref


def test_the_stages_are_planned_in_the_order_the_rung_runs_them_with_the_point_each_refit_gives():
    plan = stage_plan(_reference([45, 45, 107]))
    assert [p["n_iterations"] for p in plan] == [45, 45, 107]
    assert plan[0]["next"]["fiducial"] == {"M_c": 31.0} and plan[-1]["next"] is None
    plan = stage_plan(_reference([44, 44], aligned=2))
    assert [(p["group"], p["stage"]) for p in plan] == [("aligned", 0), ("aligned", 1), ("stages", 0), ("stages", 1)]
    assert plan[1]["next"] == {"point": {"M_c": 21.0}} and plan[2]["next"]["t_detectors"] is None


def test_an_estimate_is_rescaled_to_the_iterations_of_another_run():
    plan = stage_plan(_reference([45, 45, 107]))
    stages = [{**p, "n_timed": 20, "time_timed": 2.0, "time_per_iteration": 0.1} for p in plan]
    for s in stages:
        s["estimate"] = stage_time(s, s["n_iterations"])
    estimated = {"time_total": 1.0 + sum(s["estimate"] for s in stages), "stages": stages}
    assert rescale(estimated, _reference([45, 45, 117])) == pytest.approx(estimated["time_total"] + 1.0)
    with pytest.raises(ValueError):
        rescale(estimated, _reference([45, 117]))


def test_the_sky_position_found_gives_the_arrival_times():
    gmst = sidereal_time(1126259462.391)
    target = {name: 0.02 + float(response(detector(name), 1.2, -0.9, 0.0, gmst)[2]) for name in ("H1", "L1")}
    prior = Prior(Bounds(M_c=(20.0, 40.0), q_min=0.1, a_max=0.99, d_L=(10.0, 1000.0), t_c=(-0.1, 0.1)), ["H1", "L1"],
                  gmst)
    ra, dec, t_c = _sky(target, ["H1", "L1"], gmst, prior)
    for name in ("H1", "L1"):
        assert t_c + float(response(detector(name), ra, dec, 0.0, gmst)[2]) == pytest.approx(target[name], abs=2e-4)
    assert jnp.isfinite(t_c)

"""The rules of the workflow of a catalogue: escalation, the chosen run, the flags, and the JSD."""
import numpy as np

from gwsl import workflow
from gwsl.compare import js_divergence


def test_escalation_rule():
    assert workflow.disagree(0.031, 0.0)
    assert workflow.disagree(0.0, 0.51)
    assert not workflow.disagree(0.03, 0.5)
    assert not workflow.disagree(0.01, None)
    rows = [{"event": "a", "ok1": True, "ok2": True, "pair": 0.04, "dlnz_seeds": 0.1},
            {"event": "b", "ok1": True, "ok2": True, "pair": 0.01, "dlnz_seeds": 0.1},
            {"event": "c", "ok1": True, "ok2": False, "pair": None, "dlnz_seeds": None}]
    assert workflow.to_escalate(rows) == ["a"]


def test_chosen_run():
    assert workflow.chosen(0.99) == "seed1"
    assert workflow.chosen(0.99, 0.95) == "seed1-escalated"
    assert workflow.chosen(0.5, 0.6) == "seed1-escalated"           # both below 0.9: the escalated run
    assert workflow.chosen(0.95, 0.85) == "seed1"                   # the escalated run alone below 0.9


def test_run_flags():
    assert workflow.run_flags({"jsd_after_max": 0.05, "ess_fraction": 0.9, "flags": ""}) == []
    assert workflow.run_flags({"jsd_after_max": 0.051, "ess_fraction": 0.89, "flags": "jsd mc_rail"}) == [
        "jsd>50mbit", "ess<0.9", "mc_rail"]


def test_js_divergence():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=5000), rng.normal(size=5000)
    assert js_divergence(x, y, "M_c") < 0.005
    assert js_divergence(x, y + 10, "M_c") > 0.99                   # disjoint: 1 bit
    ra = np.mod(rng.normal(0.0, 0.1, 5000), 2 * np.pi)               # across 0 and 2 pi
    assert js_divergence(ra, np.mod(ra + 2 * np.pi, 2 * np.pi), "ra") < 1e-12

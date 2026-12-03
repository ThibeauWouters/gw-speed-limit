import json

import numpy as np
import pytest

from gwsl import __main__ as cli
from gwsl import catalogue, data, ladder, run
from gwsl.sampler import Result


class Stop(Exception):
    pass


@pytest.fixture
def rule(monkeypatch):
    """Records the window-power rule in force when a command starts its first analysis, then stops it."""
    seen = []

    def analyse(*args, **kwargs):
        seen.append(data.WINDOW_POWER)
        raise Stop

    monkeypatch.setattr(cli, "analyse", analyse)
    monkeypatch.setattr(catalogue, "run_catalogue", analyse)
    monkeypatch.setattr(run, "analyse", analyse)
    monkeypatch.delenv("GWSL_WINDOW_POWER", raising=False)
    monkeypatch.setattr(data, "WINDOW_POWER", "lvk")
    return seen


@pytest.mark.parametrize("argv, expected", [
    (["run", "GW150914"], "none"),
    (["ladder", "--waveform", "IMRPhenomD", "--rungs", "12", "--out", "{tmp}"], "none"),
    (["catalogue", "--out", "{tmp}"], "lvk"),
    (["catalogue", "run", "--out", "{tmp}", "--window-power", "none"], "none"),
    (["run", "GW150914", "--window-power", "all"], "all"),
    (["ladder", "--rungs", "12", "--out", "{tmp}", "--window-power", "lvk"], "lvk"),
])
def test_each_command_has_its_own_window_power_and_the_option_overrides_it(rule, tmp_path, argv, expected):
    with pytest.raises(Stop):
        cli.main([a.format(tmp=tmp_path) for a in argv])
    assert rule == [expected]


def test_the_environment_overrides_the_default_of_a_command_but_not_the_option(rule, monkeypatch, tmp_path):
    monkeypatch.setenv("GWSL_WINDOW_POWER", "lvk")
    with pytest.raises(Stop):
        cli.main(["run", "GW150914"])
    with pytest.raises(Stop):
        cli.main(["catalogue", "--out", str(tmp_path), "--window-power", "none"])
    assert rule == ["lvk", "none"]
    with pytest.raises(ValueError):
        data.set_window_power("half")


def test_a_run_records_the_rule_and_the_cards_read_the_psd_of_the_run_again():
    assert data.recorded_window_power({"analysis": {"window_power": {"applied": True, "reason": "GWTC-1"}}}) == "all"
    assert data.recorded_window_power({"analysis": {"window_power": {"applied": False, "rule": "lvk"}}}) == "none"
    assert data.recorded_window_power({"analysis": {}}) is None
    assert data.recorded_window_power({"analysis": {}}, "none") == "none"


def test_the_standard_set():
    runs = ladder.plan()
    rungs = {w: sorted({r for _, v, r, _ in runs if v == w}) for w in ladder.STANDARD}
    assert rungs == {"IMRPhenomD": list(range(1, 13)), "IMRPhenomD_NRTidalv2": list(range(2, 13)),
                     "IMRPhenomXPHM": list(range(1, 13)), "IMRPhenomXPHM-SpinTaylor": [12]}
    assert {(e, w) for e, w, _, _ in runs} == {("GW150914", "IMRPhenomD"), ("GW170817", "IMRPhenomD_NRTidalv2"),
                                                ("GW150914", "IMRPhenomXPHM"), ("GW150914", "IMRPhenomXPHM-SpinTaylor")}
    assert len(runs) == 3 * (12 + 11 + 12 + 1)
    assert ladder.plan(["IMRPhenomD_NRTidalv2"], [1, 2], [5]) == [("GW170817", "IMRPhenomD_NRTidalv2", 2, 5)]


def test_the_ladder_skips_saved_runs_and_rungs_that_are_not_built(monkeypatch, tmp_path):
    calls = []

    def analyse(event, seed, rung, revision, log=None, waveform=None, **settings):
        calls.append((event, waveform, rung, seed, data.WINDOW_POWER, settings))
        if rung == "rung11":
            raise NotImplementedError("not built")
        result = Result({"M_c": np.array([30.0])}, np.array([1.0]), 260.0 + seed, 0.1, 5, 1.0, 0.5, {"seed": seed})
        info = {"event": "GW150914_095045", "waveform": waveform, "rung": rung, "hardware": run.hardware(),
                "time_total": 2.0 * seed}
        return result, info

    monkeypatch.setattr(run, "analyse", analyse)
    monkeypatch.setattr(data, "WINDOW_POWER", "lvk")                  # restored after the test
    kwargs = {"waveforms": ["IMRPhenomXPHM"], "rungs": [10, 11], "seeds": [1, 2], "log": None, "n_live": 10}
    rows = ladder.run_ladder(tmp_path, **kwargs)
    assert [r["status"] for r in rows] == ["run", "run", "skipped", "skipped"]
    assert [c[2:4] for c in calls] == [("rung10", 1), ("rung10", 2), ("rung11", 1)]
    assert {c[4] for c in calls} == {"none"} and calls[0][5] == {"n_live": 10}
    saved = json.loads((tmp_path / rows[1]["path"] / "result.json").read_text())
    assert saved["log_evidence"] == 262.0 and "gwsl ladder" in saved["command"]
    rows = ladder.run_ladder(tmp_path, **kwargs)                       # again: the saved runs are not rerun
    assert [r["status"] for r in rows] == ["saved", "saved", "skipped", "skipped"] and len(calls) == 4
    assert rows[1]["log_evidence"] == 262.0
    assert "2 saved, 2 skipped" in ladder.summary(rows)
    dry = ladder.run_ladder(tmp_path / "new", ["IMRPhenomD"], [12], [1], dry_run=True, log=None)
    assert dry[0]["status"] == "planned" and dry[0]["time_total"] == ladder.RTX_4500_ADA["IMRPhenomD"][12]
    assert len(calls) == 4

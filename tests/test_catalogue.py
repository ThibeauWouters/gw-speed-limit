"""The command line of a catalogue run: the presets and the options that override them."""
import pytest

from gwsl import __main__ as cli
from gwsl import catalogue


def _settings(monkeypatch, *argv):
    seen = {}

    def fake(out, kind, waveform, rung, seed, events, revision, log=None, mc_prior=None, **settings):
        seen.update(rung=rung, mc_prior=mc_prior, settings=settings)
        return {"processes": [{"events": [], "time_startup": 0.0, "time_process": 0.0}]}

    monkeypatch.setattr(catalogue, "run_catalogue", fake)
    cli.main(["catalogue", "--out", "unused", *argv])
    return seen


def test_default_preset_is_the_catalogue_settings(monkeypatch):
    seen = _settings(monkeypatch, "--preset", "default")
    assert seen["mc_prior"] == "auto"
    assert seen["settings"] == {"n_live": 4096, "n_delete": 1024, "epsilon": 0.05, "head": "", "block": "IGGGGGGGGGGG",
                                "n_blocks": 2, "adapt": None, "n_candidates": 8, "n_modes": 4,
                                "mode_keys": ["phi_jl", "cos_theta_jn"], "pilot": False}


def test_without_a_rung_the_catalogue_runs_at_the_top_of_the_ladder(monkeypatch):
    assert _settings(monkeypatch, "--preset", "default")["rung"] == "rung12"


def test_a_preset_below_rung_12_is_refused(monkeypatch):
    with pytest.raises(SystemExit, match="rung 12"):
        _settings(monkeypatch, "--preset", "default", "--rung", "7")


def test_escalated_preset(monkeypatch):
    seen = _settings(monkeypatch, "--preset", "escalated")
    s = seen["settings"]
    assert (s["n_live"], s["n_delete"], s["n_candidates"], len(s["block"])) == (8192, 2048, 12, 24)
    assert s["mode_keys"] == ["phi_jl", "cos_theta_jn", "zenith", "azimuth"]


def test_options_override_the_preset(monkeypatch):
    seen = _settings(monkeypatch, "--preset", "default", "--n-live", "1000", "--mc-prior", "search",
                     "--sampler", '{"n_candidates": 3}')
    assert seen["mc_prior"] == "search"
    assert (seen["settings"]["n_live"], seen["settings"]["n_candidates"], seen["settings"]["n_delete"]) == (1000, 3, 1024)


def test_no_preset_keeps_the_old_defaults(monkeypatch):
    seen = _settings(monkeypatch)
    assert seen == {"rung": "rung12", "mc_prior": "search", "settings": {}}

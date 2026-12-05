import csv
from pathlib import Path

import numpy as np

from gwsl.cards import PARAMETERS, _differences, build, find_reference, jsd
from gwsl.run import save
from gwsl.sampler import Result


def write_run(root, seed, chip, label, rng, rung="rung1"):
    samples = {k: rng.normal(size=500) for k in PARAMETERS}
    samples["M_c"] += 30
    settings = {"n_live": 100, "n_delete": 10, "n_inner_per_dim": 1, "seed": seed, "stop": -3.0}
    result = Result(samples, np.full(500, 1 / 500), 261.7 + 0.1 * seed, 0.1, 50, 100.0 * seed, 2.0, settings)
    analysis = {"detectors": ["H1", "L1"], "trigger_time": 1126259462.391, "duration": 4.0,
                "post_trigger_duration": 2.0, "f_min": {"H1": 20.0, "L1": 20.0}, "f_max": {"H1": 896.0, "L1": 896.0},
                "tukey_roll_off": 0.4, "f_ref": 20.0,
                "prior": {"M_c": [21.4, 42.0], "q_min": 0.05, "a_max": 0.99, "d_L": [10.0, 10000.0], "t_c": [-0.1, 0.1]}}
    info = {"event": "GW150914_095045", "waveform": "IMRPhenomD", "rung": rung, "data": {"source": "in memory"},
            "analysis": analysis, "code": {"commit": "0123456789abcdef"},
            "hardware": {"name": chip, "label": label}, "finished": "2026-11-29T01:45:37+00:00"}
    save(result, info, root)


def test_the_cards_put_every_run_of_a_setup_together(tmp_path):
    rng = np.random.default_rng(0)
    for seed in (1, 2):
        write_run(tmp_path, seed, "NVIDIA RTX 4500 Ada Generation", "rtx-4500-ada", rng)
    write_run(tmp_path, 1, "NVIDIA A100-SXM4-80GB", "a100-sxm4-80gb", rng)
    build(tmp_path, "speed-limits/test", log=lambda m: None)
    card = (tmp_path / "GW150914_095045" / "IMRPhenomD" / "rung1" / "README.md").read_text()
    assert "3 runs on 2 kinds of hardware" in card and "[card.pdf](card.pdf)" in card
    assert (tmp_path / "GW150914_095045" / "IMRPhenomD" / "rung1" / "card.pdf").exists()
    assert (tmp_path / "GW150914_095045" / "IMRPhenomD" / "rung1" / "card.png").exists()
    assert "[rung 1](IMRPhenomD/rung1)" in (tmp_path / "GW150914_095045" / "README.md").read_text()
    with open(tmp_path / "runs.csv") as f:
        rows = list(csv.DictReader(f))
    assert [(r["hardware"], r["seed"]) for r in rows] == [("a100-sxm4-80gb", "1"), ("rtx-4500-ada", "1"),
                                                          ("rtx-4500-ada", "2")]
    assert "configs:" in (tmp_path / "README.md").read_text()


def test_the_jensen_shannon_divergence_is_small_for_the_same_distribution_and_one_bit_for_disjoint_ones():
    rng = np.random.default_rng(1)
    assert jsd(rng.normal(size=5000), rng.normal(size=5000)) < 0.005
    assert jsd(rng.normal(size=5000), 100 + rng.normal(size=5000)) > 0.99


def test_the_density_estimates_of_the_jensen_shannon_divergence_are_those_of_scipy():
    from scipy.stats import gaussian_kde

    def scipy_jsd(a, b, n_grid=300):
        grid = np.linspace(min(a.min(), b.min()), max(a.max(), b.max()), n_grid)
        p, q = gaussian_kde(a)(grid), gaussian_kde(b)(grid)
        p, q = p / p.sum(), q / q.sum()
        m = (p + q) / 2
        kl = lambda u, v: np.sum(u[u > 0] * np.log2(u[u > 0] / v[u > 0]))
        return 0.5 * kl(p, m) + 0.5 * kl(q, m)

    rng = np.random.default_rng(4)
    narrow = lambda: np.concatenate([rng.normal(-3, 0.01, 2500), rng.normal(3, 0.01, 2500)])   # two narrow modes
    for a, b in [(rng.normal(size=5000), rng.normal(0.1, 1.1, size=5000)), (rng.exponential(size=5000),
                 rng.exponential(1.2, size=5000)), (narrow(), narrow()), (rng.uniform(size=5000), rng.normal(size=5000))]:
        assert abs(jsd(a, b) - scipy_jsd(a, b)) < 1e-5        # bits: a hundredth of a millibit


def test_publishing_adds_new_runs_to_those_on_the_hub_and_remakes_their_cards(tmp_path, monkeypatch):
    import shutil

    import huggingface_hub

    from gwsl.cards import publish

    rng = np.random.default_rng(2)
    remote, local = tmp_path / "remote", tmp_path / "local"
    for seed in (1, 2):
        write_run(remote, seed, "NVIDIA RTX 4500 Ada Generation", "rtx-4500-ada", rng)
    write_run(local, 1, "NVIDIA A100-SXM4-80GB", "a100-sxm4-80gb", rng)
    commits = []

    class Api:
        def create_repo(self, *args, **kwargs):
            pass

        def repo_info(self, *args, **kwargs):
            return type("Info", (), {"sha": "abc"})

        def create_commit(self, repo_id, operations, commit_message, repo_type, parent_commit):
            runs = next(op for op in operations if op.path_in_repo == "runs.csv").path_or_fileobj
            commits.append((parent_commit, sorted(op.path_in_repo for op in operations),
                            len(Path(runs).read_text().splitlines()) - 1))
            return "committed"

    def snapshot_download(repo_id, repo_type, revision, local_dir, allow_patterns):
        shutil.copytree(remote, local_dir, dirs_exist_ok=True)

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    assert publish(local, "speed-limits/test", log=None) == "committed"
    parent, paths, n_runs = commits[0]
    setup = "GW150914_095045/IMRPhenomD/rung1"
    assert parent == "abc" and f"{setup}/card.pdf" in paths and n_runs == 3
    assert f"{setup}/a100-sxm4-80gb/seed1/samples.npz" in paths
    assert not any("rtx-4500-ada" in p for p in paths)


def test_publishing_injections_alone_adds_them_as_they_are_without_cards(tmp_path, monkeypatch):
    import huggingface_hub

    from gwsl.cards import injection_files, publish

    hw = tmp_path / "GW150914_095045" / "IMRPhenomD" / "rung12" / "rtx-4500-ada"
    for i in range(2):
        (hw / f"inj{i:03d}").mkdir(parents=True)
        (hw / f"inj{i:03d}" / "result.json").write_text("{}")
        np.savez(hw / f"inj{i:03d}" / "samples.npz", weights=np.ones(3))
    (hw / "pp.json").write_text("{}")
    (hw.parents[1] / "injections.json").write_text("{}")
    commits = []

    class Api:
        def create_repo(self, *args, **kwargs):
            pass

        def repo_info(self, *args, **kwargs):
            return type("Info", (), {"sha": "abc"})

        def create_commit(self, repo_id, operations, commit_message, repo_type, parent_commit):
            commits.append((commit_message, sorted(op.path_in_repo for op in operations)))
            return "committed"

    def snapshot_download(*args, **kwargs):
        pass

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    assert len(injection_files(tmp_path)) == 6
    assert publish(tmp_path, "speed-limits/test", log=None) == "committed"
    message, paths = commits[0]
    assert message == "Add 2 injections of P-P tests"
    assert "GW150914_095045/IMRPhenomD/injections.json" in paths
    assert "GW150914_095045/IMRPhenomD/rung12/rtx-4500-ada/inj001/samples.npz" in paths
    assert not any(p.endswith(("card.pdf", "runs.csv")) for p in paths)


def test_the_reference_of_a_rung_is_the_previous_rung_of_the_same_waveform_and_event(tmp_path):
    rng = np.random.default_rng(3)
    for seed in (1, 2):
        write_run(tmp_path, seed, "NVIDIA RTX 4500 Ada Generation", "rtx-4500-ada", rng)
        write_run(tmp_path, seed, "NVIDIA RTX 4500 Ada Generation", "rtx-4500-ada", rng, rung="rung2")
    assert find_reference(tmp_path, "GW150914_095045", "IMRPhenomD", "rung1") is None
    reference = find_reference(tmp_path, "GW150914_095045", "IMRPhenomD", "rung2")
    assert reference["name"] == "rung 1" and len(reference["runs"]) == 2
    build(tmp_path, log=None)
    assert (tmp_path / "GW150914_095045" / "IMRPhenomD" / "rung2" / "card.pdf").exists()
    with open(tmp_path / "runs.csv") as f:
        assert [r["rung"] for r in csv.DictReader(f)] == ["rung1", "rung1", "rung2", "rung2"]


def test_a_rerun_in_a_suffixed_seed_folder_goes_on_the_card_of_its_setup_as_a_variant(tmp_path):
    rng = np.random.default_rng(3)
    for seed in (1, 2):
        write_run(tmp_path, seed, "NVIDIA RTX 4500 Ada Generation", "rtx-4500-ada", rng)
    hardware = tmp_path / "GW150914_095045" / "IMRPhenomD" / "rung1" / "rtx-4500-ada"
    (hardware / "seed2").rename(hardware / "seed1-escalated")
    write_run(tmp_path, 2, "NVIDIA RTX 4500 Ada Generation", "rtx-4500-ada", rng)
    setup = "GW150914_095045/IMRPhenomD/rung1"
    annotations = {"runs": {f"{setup}/rtx-4500-ada/seed1-escalated": {"flags": ["chosen", "jsd>50mbit"]}},
                   "setups": {setup: ["Flagged: a warning."]}}
    build(tmp_path, "speed-limits/test", log=lambda m: None, annotations=annotations)
    with open(tmp_path / "runs.csv") as f:
        rows = list(csv.DictReader(f))
    assert [(r["seed"], r["variant"], r["flags"]) for r in rows] == [("1", "", ""), ("2", "", ""),
                                                                      ("2", "escalated", "chosen jsd>50mbit")]
    assert "seed<N>-<variant>/`: escalated" in (hardware.parent / "README.md").read_text()
    assert "seed<N>-<variant>/" in (tmp_path / "README.md").read_text()


def test_a_record_without_the_window_power_or_the_lvk_prior_is_the_same_analysis_as_one_without_the_factor():
    analysis = {"duration": 4.0, "tukey_roll_off": 0.4}
    old = {"data": {}, "settings": {}, "analysis": dict(analysis)}
    new = {"data": {}, "settings": {}, "analysis": {**analysis, "lvk_prior": {"source": "LVK"},
                                                    "window_power": {"applied": False, "reason": "GWSL_WINDOW_POWER=none"}}}
    lvk = {"data": {}, "settings": {}, "analysis": {**analysis, "window_power": {"applied": True, "reason": "GWTC-2.1"}}}
    assert _differences([{"dir": Path("a"), "info": old}, {"dir": Path("b"), "info": new}]) == []
    assert _differences([{"dir": Path("a"), "info": old}, {"dir": Path("c"), "info": lvk}]) == ["analysis settings"]


def test_a_spintaylor_run_without_its_end_of_the_inspiral_recorded_took_the_default():
    from gwsl.cards import _differences

    info = {"waveform": "IMRPhenomXPHM-SpinTaylor", "data": {}, "analysis": {},
            "settings": {"seed": 1, "n_live": 4096, "spintaylor_end": "root"}}
    without = {**info, "settings": {"seed": 1, "n_live": 4096}}
    lal = {**info, "settings": {"seed": 1, "n_live": 4096, "spintaylor_end": "lal"}}
    runs = lambda *infos: [{"dir": Path(f"seed{k}"), "info": i} for k, i in enumerate(infos)]
    assert _differences(runs(info, without)) == []
    assert _differences(runs(without, lal)) == ["sampler settings"]

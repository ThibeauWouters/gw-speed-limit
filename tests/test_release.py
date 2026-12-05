"""Publishing a catalogue: the runs in the layout of the dataset, the flags in runs.csv, and runs on other hardware."""
import csv
import io
import json
from pathlib import Path

import numpy as np

from gwsl import cards, release
from gwsl.cards import PARAMETERS
from gwsl.compare import SAMPLE_KEYS
from gwsl.run import save
from gwsl.sampler import Result

EVENT = "GW150914_095045"
SETUP = f"{EVENT}/IMRPhenomD/rung1"
RTX, A100 = ("NVIDIA RTX 4500 Ada Generation", "rtx-4500-ada"), ("NVIDIA A100-SXM4-80GB", "a100-sxm4-80gb")


def write_run(root, seed, hardware, rng):
    """A run of the catalogue, reweighted to the exact likelihood (with weights that leave it as it is)."""
    samples = {k: rng.uniform(0.2, 0.8, 500) for k in sorted(set(PARAMETERS) | set(SAMPLE_KEYS))}
    samples["M_c"] += 30
    settings = {"n_live": 100, "n_delete": 10, "seed": seed}
    result = Result(samples, np.full(500, 1 / 500), 261.7 + 0.1 * seed, 0.1, 50, 100.0, 2.0, settings)
    analysis = {"detectors": ["H1", "L1"], "trigger_time": 1126259462.391, "duration": 4.0,
                "post_trigger_duration": 2.0, "f_min": {"H1": 20.0, "L1": 20.0}, "f_max": {"H1": 896.0, "L1": 896.0},
                "tukey_roll_off": 0.4, "f_ref": 20.0,
                "prior": {"M_c": [21.4, 42.0], "q_min": 0.05, "a_max": 0.99, "d_L": [10.0, 10000.0], "t_c": [-0.1, 0.1]}}
    info = {"event": EVENT, "waveform": "IMRPhenomD", "rung": "rung1", "data": {"source": "in memory"},
            "analysis": analysis, "code": {"commit": "0123456789abcdef"},
            "hardware": {"name": hardware[0], "label": hardware[1]}, "finished": "2026-12-01T01:45:37+00:00",
            "time_total": 20.0 if hardware == RTX else 10.0}
    path = save(result, info, root / f"{hardware[1]}-{seed}-{rng.integers(1 << 30)}")
    np.savez(path / "exact.npz", index=np.arange(500), count=np.ones(500, int), log_likelihood_binned=np.zeros(500),
             log_likelihood_exact=np.zeros(500), weights=np.full(500, 1 / 500))
    return path


def write_folder(folder, run, jsd):
    """A folder of the catalogue with one run, compared with the LVK."""
    folder.mkdir(parents=True)
    (folder / "catalogue.json").write_text(json.dumps({"events": {EVENT: {"status": "done", "path": str(run)}}}))
    (folder / "comparison.json").write_text(json.dumps({EVENT: {"jsd_after_max": jsd, "jsd_after_worst": "M_c",
                                                                "ess_fraction": 1.0, "flags": ""}}))


def fake_card(runs, folder, reference=None, rng=None, warnings=(), chosen=None):
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("card.pdf", "card.png"):
        (folder / name).write_text(f"{len(runs)} runs, chosen {chosen}")


def rows(table):
    """The rows of a CSV file, or of its contents."""
    return list(csv.DictReader(io.StringIO(table.decode() if isinstance(table, bytes) else Path(table).read_text())))


def test_a_catalogue_goes_in_the_dataset_with_its_flags_and_the_runs_on_other_hardware_leave_the_cards(
        tmp_path, monkeypatch):
    import huggingface_hub

    monkeypatch.setattr(cards, "card", fake_card)
    rng = np.random.default_rng(0)
    cat = tmp_path / "cat"
    write_folder(cat / "seed1", write_run(tmp_path, 1, RTX, rng), 0.01)
    write_folder(cat / "seed2", write_run(tmp_path, 2, RTX, rng), 0.06)
    write_folder(cat / "escalated" / "seed1", write_run(tmp_path, 1, RTX, rng), 0.02)
    dataset = tmp_path / "dataset"
    files = release.publish(cat, "speed-limits/test", out=dataset, download=False, reference="rung", log=None)
    assert {f"{SETUP}/card.pdf", f"{SETUP}/rtx-4500-ada/seed1-escalated/exact.npz", "runs.csv"} <= {
        f.as_posix() for f in files}
    assert [(r["seed"], r["variant"], r["flags"]) for r in rows(dataset / "runs.csv")] == [
        ("1", "", ""), ("2", "", "jsd>50mbit"), ("1", "escalated", "chosen")]
    assert not (dataset / "hardware.csv").exists()
    card = (dataset / SETUP / "card.png").read_text()

    # the same run on an A100, published on top of the dataset above
    other = tmp_path / "other"
    write_folder(other / "seed1", write_run(tmp_path, 1, A100, rng), 0.01)
    commits = []

    class Api:
        def create_repo(self, *args, **kwargs):
            pass

        def repo_info(self, *args, **kwargs):
            return type("Info", (), {"sha": "abc"})

        def create_commit(self, repo_id, operations, commit_message, repo_type, parent_commit):
            commits.append((parent_commit, {op.path_in_repo: Path(op.path_or_fileobj).read_bytes()        # before the
                                            for op in operations}))                                # folder goes
            return "committed"

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(release, "_download", lambda repo_id, revision, patterns: dataset)
    assert release.publish(other, "speed-limits/test", reference="rung", log=None) == "committed"
    parent, ops = commits[0]
    assert parent == "abc"
    assert not any(p.endswith(("card.pdf", "card.png")) for p in ops)                 # the cards are left as they are
    assert (dataset / SETUP / "card.png").read_text() == card
    assert f"{SETUP}/a100-sxm4-80gb/seed1/samples.npz" in ops and f"{EVENT}/README.md" not in ops
    assert "a100-sxm4-80gb` (seed1)" in ops[f"{SETUP}/README.md"].decode()
    table = rows(ops["runs.csv"])
    assert [(r["hardware"], r["variant"], r["flags"]) for r in table] == [
        ("a100-sxm4-80gb", "", ""), ("rtx-4500-ada", "", ""), ("rtx-4500-ada", "", "jsd>50mbit"),
        ("rtx-4500-ada", "escalated", "chosen")]
    (row,) = rows(ops["hardware.csv"])
    assert (row["hardware"], row["reference_run"], row["speed_up"]) == ("a100-sxm4-80gb", "seed1", "2.000")
    assert float(row["delta_log_evidence"]) == 0.0 and float(row["jsd_max_mbit"]) < 50
    assert "## Other hardware" in ops["README.md"].decode()

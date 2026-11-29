import json

import numpy as np

from gwsl.run import _slug, folder, get_event, hardware, save
from gwsl.sampler import Result


def test_save_writes_the_summary_and_samples_in_the_folder_of_the_run(tmp_path):
    samples = {"M_c": np.array([30.0, 31.0]), "q": np.array([0.8, 0.9])}
    settings = {"n_live": 2, "n_delete": 1, "n_inner_per_dim": 1, "seed": 3, "stop": -3.0}
    result = Result(samples, np.array([0.25, 0.75]), 261.7, 0.1, 5, 12.0, 1.5, settings, log_likelihood=np.array([1.0, 2.0]))
    info = {"event": "GW150914_095045", "waveform": "IMRPhenomD", "rung": "rung1", "hardware": {"label": "rtx-4500-ada"}}
    path = save(result, info, tmp_path)
    expected = tmp_path / "GW150914_095045" / "IMRPhenomD" / "rung1" / "rtx-4500-ada" / "seed3"
    assert path == folder(tmp_path, "GW150914_095045", 3, rung="rung1", label="rtx-4500-ada") == expected
    summary = json.loads((path / "result.json").read_text())
    assert summary["log_evidence"] == 261.7 and summary["settings"]["seed"] == 3 and summary["ess"] == 1 / 0.625
    with np.load(path / "samples.npz") as z:
        assert np.array_equal(z["weights"], result.weights) and np.array_equal(z["M_c"], samples["M_c"])
        assert np.array_equal(z["log_likelihood"], [1.0, 2.0]) and "log_prior" not in z


def write_event(folder):
    """A minimal event folder with the layout of the dataset, with one detector."""
    (folder / "strain").mkdir(parents=True)
    (folder / "psd").mkdir()
    np.savez(folder / "strain" / "H1.npz", strain=np.zeros(64), gps_start=100.0, sample_rate=16.0)
    np.savetxt(folder / "psd" / "H1.txt", np.column_stack([np.arange(9.0), np.ones(9)]))
    info = {"event": "GW000000_000000", "strain": {"H1": {"path": "strain/H1.npz"}}, "psd": {"H1": {"path": "psd/H1.txt"}}}
    (folder / "event.json").write_text(json.dumps(info))
    (folder / "lvk_metadata.json").write_text(json.dumps({"settings": {"detectors": ["H1"]}, "priors": {}}))


def test_events_are_read_from_local_folders_and_passed_through_as_they_are(tmp_path):
    write_event(tmp_path / "event")
    event, source = get_event(tmp_path / "event")
    assert event.name == "GW000000_000000" and event.detectors == ["H1"]
    assert event.strain["H1"][1:] == (100.0, 16.0) and source["source"] == str((tmp_path / "event").resolve())
    assert sorted(source["sha256"]) == ["psd/H1.txt", "strain/H1.npz"]
    assert get_event(event) == (event, {"source": "in memory"})


def test_hardware_labels_are_short_and_readable():
    assert _slug("NVIDIA RTX 4500 Ada Generation") == "rtx-4500-ada"
    assert _slug("NVIDIA A100-SXM4-80GB") == "a100-sxm4-80gb"
    assert _slug("Intel(R) Xeon(R) Gold 6248 CPU @ 2.50GHz") == "intel-xeon-gold-6248"
    assert hardware()["platform"] in ("cpu", "gpu")

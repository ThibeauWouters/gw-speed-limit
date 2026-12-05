# How well the binned likelihood of each event's XPHM-ST run matches the exact one at its posterior: for 1000 draws of
# the posterior, Delta = ln L_exact - ln L_binned, with ln L_exact from the exact likelihood of the refits (C++, CPU,
# double precision) and ln L_binned the saved log likelihood of the run; the ESS fraction of the weights
# exp(Delta) (normalised), and the events with an ESS fraction below 0.9 or max |Delta| above 1.
#
#   JAX_PLATFORMS=cpu OMP_NUM_THREADS=8 taskset -c 4-11 python scripts/reweight_catalogue.py <catalogue folder> [events...]
#
# Resumable: the results go to <folder>/reweight.json, event by event, and events already there are skipped.
import json
import sys
import time
from pathlib import Path

import numpy as np

from gwsl import kernels
from gwsl.calibration import event_calibration
from gwsl.data import frequency_domain
from gwsl.rungs import PRECESSING_PARAMETERS
from gwsl.run import setup

N_DRAWS = 1000
root = Path(sys.argv[1])
record = json.loads((root / "catalogue.json").read_text())
out_path = root / "reweight.json"
out = json.loads(out_path.read_text()) if out_path.exists() else {}
names = sys.argv[2:] or [k for k, v in record["events"].items() if v["status"] == "done"]
for name in names:
    if name in out:
        continue
    entry = record["events"][name]
    t0 = time.perf_counter()
    try:
        z = np.load(Path(entry["path"]) / "samples.npz")
        draws = np.random.default_rng(0).choice(len(z["weights"]), N_DRAWS, p=z["weights"] / z["weights"].sum())
        event, waveform, _, _ = setup(name, waveform=entry["waveform"])
        s = event.settings
        exact = kernels.exact_precessing_likelihood(frequency_domain(event), event.detectors, s["trigger_time"],
                                                    s["f_ref"], event_calibration(event), waveform)
        if exact is None:
            raise RuntimeError("no exact likelihood for this event (kernel not built or calibration nodes differ)")
        delta = exact({k: z[k][draws] for k in PRECESSING_PARAMETERS}) - z["log_likelihood"][draws]
        ok = np.isfinite(delta)
        w = np.exp(delta[ok] - delta[ok].max())
        ess = float(w.sum() ** 2 / (w ** 2).sum() / N_DRAWS)
        result = {"mean_delta": float(delta[ok].mean()), "max_abs_delta": float(np.abs(delta[ok]).max()),
                  "ess_fraction": ess, "n_finite": int(ok.sum()), "time": time.perf_counter() - t0}
        result["flag"] = bool(ess < 0.9 or result["max_abs_delta"] > 1)
    except Exception as error:                                     # noqa: BLE001 - one event must not stop the rest
        result = {"error": repr(error)}
    out[name] = result
    out_path.write_text(json.dumps(out, indent=1) + "\n")
    print(name, result, flush=True)

flagged = sorted(k for k, v in out.items() if v.get("flag"))
print(f"{len(out)} events, {len(flagged)} flagged (ESS fraction < 0.9 or max |Delta| > 1): {flagged}")

# The numbers of a catalogue run: catalogue.py's record, summarised
import json, sys, collections, numpy as np
r = json.load(open(sys.argv[1] + "/catalogue.json")); ev = r["events"]
done = [v for v in ev.values() if v["status"] == "done"]; failed = {k: v for k, v in ev.items() if v["status"] != "done"}
p = r["processes"]
print(f"events {len(ev)}: done {len(done)}, failed {len(failed)}; processes {len(p)}")
for q in p: print(f"  process: start-up {q.get('time_startup', 0):.1f} s, wall {q.get('time_process', 0):.1f} s, events {len(q['events'])}")
w = np.array([v["time_wall"] for v in done]); t = np.array([v["time_total"] for v in done])
c = np.array([v["time_jax_compile"] for v in done]); n = np.array([v["n_jax_compiles"] for v in done])
q = lambda a: f"median {np.median(a):.2f}, p90 {np.percentile(a, 90):.2f}, max {a.max():.2f}, sum {a.sum():.1f}"
print("time_wall:", q(w)); print("time_total:", q(t)); print("compile time:", q(c), f"; compiles {n.sum()}")
nc = n == 0
if nc.any(): print("events without compiles:", nc.sum(), "time_wall", q(w[nc]))
print("buckets:", len({v["bucket"] for v in ev.values()}))
for k, v in list(failed.items())[:20]: print("  failed", k, v.get("error", "")[:150])
z = np.array([v["log_evidence"] for v in done]); it = np.array([v["n_iterations"] for v in done]); snr = np.array([v["snr"] for v in done])
print("lnZ:", q(z), "iterations:", q(it))
dev = z - snr ** 2 / 2
names = [k for k, v in ev.items() if v["status"] == "done"]
print("largest |lnZ - snr^2/2|:", sorted(zip(np.round(dev, 1), names), key=lambda x: -abs(x[0]))[:8])

"""Time per point of the compiled GW likelihood (reference and fast call) and of the density, for each waveform.

    python scripts/bench_waveforms.py [--batch 1024 65536] [--repeats 20]

Run from the repository; GWSL_KERNEL_DIR picks the kernels. Every waveform gets simulated data and bins of its own
source type; the waveforms take turns, so that a drift of the machine hits all of them.
"""
import argparse
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "tests")
from test_compiled import setup  # pyright: ignore[reportMissingImports]
from test_kernels import points  # pyright: ignore[reportMissingImports]

from gwsl import kernels
from gwsl.kernels.aligned import FAST, PARAMETERS, TARGET

parser = argparse.ArgumentParser()
parser.add_argument("--batch", type=int, nargs="+", default=[1024, 65536])
parser.add_argument("--repeats", type=int, default=20)
args = parser.parse_args()
print(jax.devices()[0].device_kind)

models = {}
for w in kernels.WAVEFORMS:
    if w != "IMRPhenomD":
        start = time.perf_counter()
        models[w] = setup(True, w)
        print(f"set up {w} in {time.perf_counter() - start:.1f} s", flush=True)
for n in args.batch:
    calls = {}
    for w, (like, coordinates, box, about) in models.items():
        p = {**{k: jnp.zeros(n) for k in ("lambda_1", "lambda_2")}, **points(n, about)}
        x = jnp.stack([p[k].astype(jnp.float32) for k in PARAMETERS], axis=1)
        out = jax.ShapeDtypeStruct((n,), jnp.float32)
        forms = {"reference": (TARGET, like.arrays, like.attributes)}
        if getattr(like, "fast", None) is not None:
            forms["fast"] = (FAST, *like.fast)
        for form, (target, arrays, attributes) in forms.items():
            f = jax.jit(lambda x, *y, target=target, attributes=attributes, out=out: jax.ffi.ffi_call(target, (out, out))(
                x, *y, **attributes, shift_max=np.float32(0.05))[0])
            on_device = [jnp.asarray(y) for y in arrays]
            calls[f"likelihood, {form}", w, like.n_bins] = lambda f=f, x=x, on_device=on_device: f(x, *on_device)
        density = kernels.density(like, coordinates, box)
        u = np.random.default_rng(0).random((max(n, 65536), len(coordinates.sampled))).astype(np.float32)
        inside = u[np.isfinite(np.asarray(density(jnp.asarray(u))))]
        u = jnp.asarray(np.resize(inside, (n, u.shape[1])))
        calls["density in prior", w, like.n_bins] = lambda density=density, u=u: density(u)
    times = {k: [] for k in calls}
    for i in range(args.repeats + 1):
        for k, call in calls.items():
            t = time.perf_counter()
            jax.block_until_ready(call())
            if i:                                   # the first call compiles
                times[k].append(time.perf_counter() - t)
    for (what, w, bins), t in sorted(times.items()):
        print(f"batch {n:6d}  {what:22s} {w:24s} {bins:4d} bins  best {min(t) / n * 1e9:8.1f}  median {np.median(t) / n * 1e9:8.1f} ns/point"
              f"  ({np.median(t) * 1e3:.3f} ms)", flush=True)

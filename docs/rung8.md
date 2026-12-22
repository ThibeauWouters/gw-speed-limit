# Rung 8: the likelihood as a compiled kernel

From the fifth rung on, the sampler spends almost all of its time in the binned likelihood, which JAX compiles from
the same description for every device. The eighth rung replaces it with a kernel written for the device: the same
likelihood, in single precision, computed by hand-written C++ that runs on the CPU and, compiled with CUDA, on the
GPU. Everything else (the search, the refits of the fiducial with the exact likelihood, the coordinates, the prior and
the sampler of the seventh rung) is unchanged, and the kernel is called from the loop of the sampler as an XLA custom
call, so that the run is still a single compiled program.

## The kernel

The kernel (`gwsl.kernels`) computes, for a batch of points, what the likelihood of the seventh rung computes: the
waveform (IMRPhenomD, IMRPhenomD_NRTidalv2, IMRPhenomXAS_NRTidalv3 or IMRPhenomNSBH) at the edges of the bins, its amplitude ratio and phase difference to the
fiducial, the contributions of each bin to $\langle d | h \rangle$ and $\langle h | h \rangle$ in each detector, and the
marginalisation over the phase and the calibration. The waveforms follow ripple term by term (`phenomd.h`, `nrtidal.h`),
with the derivatives that ripple takes by automatic differentiation at the transition frequencies written out, and agree
with ripple run in single precision to the rounding of single precision. Since the kernel has the phase of the waveform
at the edges of the bins, it also returns the linear-free time shift of the fourth rung, which the coordinates otherwise
compute with a second evaluation of the waveform.

The computation of a point is split into four steps, each a loop over independent items (`likelihood/aligned.h`): the
edges of the bins, the bins of each detector, the sums over the bins that the marginalisation over the calibration
needs, and the marginalisation itself. On the CPU (`cpu.cc`), the points are spread over threads, each of which runs
the steps in turn. On the GPU (`gpu/aligned.cu`), each point has a warp of 32 threads, which share the items of each
step. Both run the steps of `likelihood/aligned.h`, such that the CPU and the GPU compute the same thing. (The
density of the samplers of the twelfth rung has a form of its own on each device, see rung 12.)

The kernel of IMRPhenomNSBH (`nsbh.h`) folds everything that does not depend on the frequency into the set-up of a point,
so that it costs no more than IMRPhenomD. With the same bins and points, its time is 0.83 to 0.92 of that of IMRPhenomD on
8 cores of an AMD EPYC 7502P, and on a Quadro GV100 0.88 (296 bins) to 0.95 (61 bins) for the likelihood and 0.98 for the
density of the samplers.

## Check

On simulated data with a signal like GW150914, and with ones like GW170817 and GW200115 from 40 Hz, at 1000 points around the
signal, the kernel differs from the likelihood in double precision by no more than the single-precision likelihood of
the third rung does. Within 20 of the largest $\ln \mathcal{L}$:

| | single precision (JAX) | kernel |
|---|---|---|
| IMRPhenomD | 0.015 (largest 0.057) | 0.014 (largest 0.048) |
| IMRPhenomD_NRTidalv2 | 0.024 (largest 0.079) | 0.012 (largest 0.063) |
| IMRPhenomNSBH | 0.006 (largest 0.020) | 0.004 (largest 0.014) |

(the standard deviation of the difference, and its largest absolute value). Marginalised over the calibration, the
kernel agrees with the single-precision likelihood to the same level, and its linear-free shift is that of the
coordinates to 10 μs (2 μs on the CPU, 5.5 μs on the GPU, where the float32 phases round differently). The tests run on
the CPU and on the GPU.

```bash
gwsl run GW150914 --rung 8 --seeds 1 2 3 --out results
gwsl run GW170817 --rung 8 --seeds 1 2 3 --out results
```

## Results

Three seeds of each on an NVIDIA RTX 4500 Ada, and on 8 threads of an Intel Core i9-14900K (the seventh rung on 16):

| | $\ln Z$, rung 7 | $\ln Z$, rung 8 | Total, rung 7 | Total, rung 8 |
|---|---|---|---|---|
| GW150914, IMRPhenomD, GPU | 261.37, 261.55, 261.31 | 261.34, 261.47, 261.36 | 6 s | 6–7 s |
| GW170817, IMRPhenomD_NRTidalv2, GPU | 503.63, 503.32, 503.32 | 503.13, 503.35, 503.39 | 12 s | 14 s |
| GW150914, IMRPhenomD, CPU | 261.36 | 261.46, 261.49 | 873 s (16 threads) | 54–57 s |
| GW170817, IMRPhenomD_NRTidalv2, CPU | 503.45 | 503.35 | 6020 s (16 threads) | 380 s |

On the CPU, the kernel makes the analysis about 15 times faster on half the threads. On the GPU it gains nothing: the
sampler calls the likelihood about 12,000 times a stage for 512 points at a time, too few to fill the GPU, and the time
of a call is that of launching it rather than of its arithmetic. The GPU gains when the loop of the sampler itself runs
on the device (rung 12).

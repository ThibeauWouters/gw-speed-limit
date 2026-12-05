"""The binned likelihood, the density of the samplers and their stages as compiled kernels for the CPU and the GPU.

The likelihood of the seventh rung (``gwsl.relbin.float32_binned_likelihood`` with the calibration marginal of
``gwsl.calibration``, and the linear-free time shift of ``gwsl.coordinates``) is written in C++
(``waveforms/phenomd.h``, ``likelihood/aligned.h``) and called from JAX as an XLA custom call, with one handler for the
CPU (``cpu.cc``, the points spread over threads with OpenMP) and one for the GPU (``gpu/aligned.cu``, a warp of 32
threads for each point). It follows the JAX likelihood term by term, in single precision.

A call takes the parameters of a set of points and returns the log likelihood of each, together with its linear-free
time shift, which needs the phase of the waveform at the edges of the bins and so is computed with the likelihood
rather than separately (see ``CompiledLikelihood.with_shift``).

The likelihood of IMRPhenomXPHM with the angles of the multiple-scale analysis is called from JAX in the same way
(``CompiledPrecessingLikelihood``, on the CPU in ``cpu.cc`` and on the GPU in the steps of ``gpu/precessing.cu``), with
the physical parameters in double precision.

The density of the samplers and their stages are compiled too (``density/``, ``samplers/``), for the aligned-spin
waveforms and for IMRPhenomXPHM with the angles of the multiple-scale analysis or of the SpinTaylor equations
(``likelihood/precessing.h`` and ``waveforms/xphm/``, with ``precessing_binned_likelihood``). Each device has its own
form of each step (``likelihood/*_cpu.h`` and ``*_gpu.cuh``); see docs/rung12.md.

The kernels are built into shared libraries next to this file by ``pip install .`` (CMakeLists.txt), or into a
folder of their own by ``scripts/build_kernels.sh``; ``available`` tells whether the library of a platform is there.
The modules here find and register them (``library``), and build the aligned-spin (``aligned``) and precessing
(``precessing``) likelihoods, the exact likelihood of the refits (``exact``) and the compiled samplers (``sampling``);
their public names are all here.
"""
from .aligned import PARAMETERS, TARGET, WAVEFORMS, CompiledLikelihood, binned_likelihood
from .exact import EXACT_KEYS, EXACT_NODES, EXACT_PRUNE, exact_likelihood, exact_precessing_likelihood
from .library import HANDLERS, LIBRARIES, available, library, register
from .precessing import (
    ANGLES,
    PRECESSING_PARAMETERS,
    PRECESSING_TARGET,
    PRUNE,
    SPINTAYLOR_END,
    SPINTAYLOR_TOLERANCE,
    CompiledPrecessingLikelihood,
    precessing_binned_likelihood,
    spintaylor_pieces,
    spintaylor_pieces_many,
)
from .sampling import CHART_SIZE, MAX_DIMENSIONS, chart_array, de_nested_sampling, density, latent_nested_sampling

__all__ = ["ANGLES", "CHART_SIZE", "EXACT_KEYS", "EXACT_NODES", "EXACT_PRUNE", "HANDLERS", "LIBRARIES",
           "MAX_DIMENSIONS", "PARAMETERS", "PRECESSING_PARAMETERS", "PRECESSING_TARGET", "PRUNE", "SPINTAYLOR_END", "SPINTAYLOR_TOLERANCE", "TARGET", "WAVEFORMS",
           "CompiledLikelihood", "CompiledPrecessingLikelihood", "available", "binned_likelihood", "chart_array", "de_nested_sampling",
           "density", "exact_likelihood", "exact_precessing_likelihood", "latent_nested_sampling", "library",
           "precessing_binned_likelihood", "register", "spintaylor_pieces", "spintaylor_pieces_many"]

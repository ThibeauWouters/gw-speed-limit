"""Finding, loading and registering the compiled kernels: the shared library of each platform, built by
``scripts/build_kernels.sh``, and its handlers as XLA custom calls."""
import ctypes
import os
from pathlib import Path

import jax

LIBRARIES = {"cpu": "libgwsl_cpu.so", "CUDA": "libgwsl_cuda.so"}
HANDLERS = {"cpu": {"gwsl_likelihood": "gwsl_likelihood_cpu", "gwsl_density": "gwsl_density_cpu",
                    "gwsl_de_stage": "gwsl_de_stage_cpu", "gwsl_latent_stage": "gwsl_latent_stage_cpu",
                    "gwsl_precessing_density": "gwsl_precessing_density_cpu",
                    "gwsl_precessing_de_stage": "gwsl_precessing_de_stage_cpu",
                    "gwsl_precessing_latent_stage": "gwsl_precessing_latent_stage_cpu"},
            "CUDA": {"gwsl_likelihood": "gwsl_likelihood_cuda", "gwsl_de_stage": "gwsl_de_stage_cuda",
                     "gwsl_density": "gwsl_density_cuda", "gwsl_latent_stage": "gwsl_latent_stage_cuda",
                     "gwsl_precessing_density": "gwsl_precessing_density_cuda",
                     "gwsl_precessing_latent_stage": "gwsl_precessing_latent_stage_cuda"}}
_registered = set()


def library(platform):
    """The path of the shared library of a platform ("cpu" or "CUDA"): next to this file, or in the folder of the
    environment variable GWSL_KERNEL_DIR (for development builds)."""
    return Path(os.environ.get("GWSL_KERNEL_DIR", Path(__file__).parent)) / LIBRARIES[platform]


def available(platform):
    """Whether the kernel of a platform ("cpu" or "CUDA") has been built."""
    return library(platform).exists()


def register():
    """Register the kernels that have been built with XLA (once)."""
    for platform, handlers in HANDLERS.items():
        if platform in _registered or not available(platform):
            continue
        lib = ctypes.cdll.LoadLibrary(str(library(platform)))
        for target, handler in handlers.items():
            if hasattr(lib, handler):
                jax.ffi.register_ffi_target(target, jax.ffi.pycapsule(getattr(lib, handler)), platform=platform)
        _registered.add(platform)

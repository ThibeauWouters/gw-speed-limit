#!/bin/bash
# Builds the compiled kernels of gwsl.kernels: the library of the CPU and, if nvcc is found, that of the GPU, with the
# flags of CMakeLists.txt (which pip install . uses), for development without reinstalling the package.
#
#   scripts/build_kernels.sh [out_dir]
#
# The libraries go next to src/gwsl/kernels/__init__.py, where gwsl.kernels looks for them, or into out_dir (then set
# GWSL_KERNEL_DIR to it). PYTHON is the Python of the environment whose jaxlib the kernels are built against; CXX and
# NVCC are the compilers, and CUDA_ARCH the architecture of the GPU. nvcc should be that of the CUDA runtime that JAX
# uses (12.9 here).
set -euo pipefail
kernels=$(cd "$(dirname "$0")/../src/gwsl/kernels" && pwd)
out=${1:-$kernels}
mkdir -p "$out"
python=${PYTHON:-python}
jaxlib=$("$python" -c "import jaxlib, os; print(os.path.join(os.path.dirname(jaxlib.__file__), 'include'))")
cxx=${CXX:-g++}
nvcc=${NVCC:-nvcc}
arch=${CUDA_ARCH:-sm_89}

# The compilers run side by side, and the script fails if one of them does
jobs=()
"$cxx" -O3 -march=native -fopenmp -fno-math-errno -fno-trapping-math -w -shared -fPIC -I"$jaxlib" -I"$kernels" \
    "$kernels/cpu.cc" -o "$out/libgwsl_cpu.so" &
cpu=$!
if command -v "$nvcc" > /dev/null; then
    objects=$(mktemp -d "$out/objects.XXXXXX")
    for unit in aligned precessing samplers; do
        "$nvcc" -c -O3 -arch="$arch" -use_fast_math -std=c++17 -diag-suppress 940,2473 -Xcompiler -fPIC,-w,-fopenmp \
            -I"$jaxlib" -I"$kernels" "$kernels/gpu/$unit.cu" -o "$objects/$unit.o" &
        jobs+=($!)
    done
    for job in "${jobs[@]}"; do wait "$job"; done
    "$nvcc" -arch="$arch" -shared -Xcompiler -fPIC,-fopenmp -lgomp "$objects"/{aligned,precessing,samplers}.o \
        -o "$out/libgwsl_cuda.so"
    rm -r "$objects"
else
    echo "nvcc not found: the GPU library is not built" >&2
fi
wait "$cpu"

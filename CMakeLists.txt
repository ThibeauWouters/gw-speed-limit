# The compiled kernels of gwsl.kernels: the library of the CPU always, and that of the GPU when nvcc is found (or when
# GWSL_CUDA is ON). pip install . and uv sync build them through scikit-build-core and install them next to
# src/gwsl/kernels/__init__.py; scripts/build_kernels.sh builds them into a folder of its own.
#
#   GWSL_NATIVE    ON (default): the CPU library for the CPU of this machine (-march=native); OFF for a library that
#                  runs on any CPU of its architecture, possibly slower
#   GWSL_CUDA      AUTO (default): the GPU library if nvcc is found; ON: required; OFF: not built
#
# The architectures of the GPU library are those of CMAKE_CUDA_ARCHITECTURES or of the environment variable CUDAARCHS,
# else those of the GPUs of this machine (nvidia-smi), else 89;80;90. nvcc should be that of the CUDA runtime that JAX
# uses (set CUDACXX to choose it).
cmake_minimum_required(VERSION 3.24)
project(gwsl_kernels LANGUAGES CXX)

option(GWSL_NATIVE "Build the CPU library for the CPU of this machine (-march=native)" ON)
set(GWSL_CUDA AUTO CACHE STRING "Build the GPU library: AUTO (if nvcc is found), ON or OFF")
set_property(CACHE GWSL_CUDA PROPERTY STRINGS AUTO ON OFF)

# The flags are exactly these, whatever the build type (no -DNDEBUG, no -g)
set(CMAKE_CXX_FLAGS_RELEASE "")
set(CMAKE_CUDA_FLAGS_RELEASE "")
set(KERNELS ${CMAKE_CURRENT_SOURCE_DIR}/src/gwsl/kernels)
if(SKBUILD)
    set(GWSL_INSTALL_DIR gwsl/kernels)       # the wheel's gwsl/kernels, next to the Python modules
else()
    set(GWSL_INSTALL_DIR .)
endif()

# The headers of XLA's foreign function interface, from the jax of the Python that builds (that of the environment)
find_package(Python 3.11 COMPONENTS Interpreter REQUIRED)
execute_process(COMMAND ${Python_EXECUTABLE} -c "import jax.ffi; print(jax.ffi.include_dir())"
                OUTPUT_VARIABLE XLA_FFI_INCLUDE OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE found)
if(NOT found EQUAL 0)
    message(FATAL_ERROR "jax.ffi.include_dir() failed with ${Python_EXECUTABLE}: the kernels need jax to build")
endif()
message(STATUS "XLA FFI headers: ${XLA_FFI_INCLUDE}")

# ---------------------------------------------------------------------------------------------------------- the CPU
find_package(OpenMP REQUIRED COMPONENTS CXX)
add_library(gwsl_cpu SHARED ${KERNELS}/cpu.cc)
target_include_directories(gwsl_cpu PRIVATE ${XLA_FFI_INCLUDE} ${KERNELS})
target_compile_options(gwsl_cpu PRIVATE -O3 $<$<BOOL:${GWSL_NATIVE}>:-march=native> -fno-math-errno
                       -fno-trapping-math -w)
target_link_libraries(gwsl_cpu PRIVATE OpenMP::OpenMP_CXX)
set_target_properties(gwsl_cpu PROPERTIES SUFFIX .so)       # also on macOS, whose default is .dylib: gwsl.kernels looks for .so
install(TARGETS gwsl_cpu LIBRARY DESTINATION ${GWSL_INSTALL_DIR})
if(GWSL_NATIVE)
    message(STATUS "CPU library: libgwsl_cpu.so for the CPU of this machine (-march=native; GWSL_NATIVE=OFF to share it)")
else()
    message(STATUS "CPU library: libgwsl_cpu.so for any CPU of its architecture")
endif()

# ---------------------------------------------------------------------------------------------------------- the GPU
if(NOT GWSL_CUDA STREQUAL OFF)
    include(CheckLanguage)
    check_language(CUDA)
    if(NOT CMAKE_CUDA_COMPILER)
        if(GWSL_CUDA STREQUAL ON)
            message(FATAL_ERROR "GWSL_CUDA is ON but no CUDA compiler was found (set CUDACXX to nvcc)")
        endif()
        message(WARNING "nvcc not found: the GPU library (libgwsl_cuda.so) is not built. Set CUDACXX to the nvcc of "
                        "the CUDA runtime that JAX uses to build it.")
    else()
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
            execute_process(COMMAND nvidia-smi --query-gpu=compute_cap --format=csv,noheader
                            OUTPUT_VARIABLE caps OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE found ERROR_QUIET)
            if(found EQUAL 0 AND caps)
                string(REPLACE "." "" caps "${caps}")
                string(REPLACE "\n" ";" caps "${caps}")
                list(REMOVE_DUPLICATES caps)
                set(CMAKE_CUDA_ARCHITECTURES ${caps})
            else()
                set(CMAKE_CUDA_ARCHITECTURES 89 80 90)
            endif()
        endif()
        enable_language(CUDA)
        message(STATUS "GPU library: libgwsl_cuda.so for the architectures ${CMAKE_CUDA_ARCHITECTURES}")
        add_library(gwsl_cuda SHARED ${KERNELS}/gpu/aligned.cu ${KERNELS}/gpu/precessing.cu ${KERNELS}/gpu/samplers.cu)
        target_include_directories(gwsl_cuda PRIVATE ${XLA_FFI_INCLUDE} ${KERNELS})
        set_target_properties(gwsl_cuda PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_EXTENSIONS OFF)
        target_compile_options(gwsl_cuda PRIVATE -O3 -use_fast_math -diag-suppress=940,2473 -Xcompiler=-w,-fopenmp)
        target_link_libraries(gwsl_cuda PRIVATE gomp)
        install(TARGETS gwsl_cuda LIBRARY DESTINATION ${GWSL_INSTALL_DIR})
    endif()
endif()

// What the kernels share on every device: the qualifiers that let a function compile for the CPU and, with nvcc, for
// the GPU, and the mathematical functions in single and double precision.
#pragma once

#include <math.h>

#ifdef __CUDACC__
#define GWSL_HD __host__ __device__ __forceinline__
#define GWSL_HD_OPTION GWSL_HD
#define GWSL_TABLE __constant__ const      // a table that the GPU reads from its constant memory
#define GWSL_UNROLL _Pragma("unroll")      // a loop of a fixed length that the GPU unrolls, so that its arrays are registers
#else
#define GWSL_HD inline __attribute__((always_inline))
// A function of an option that is off by default, which the CPU keeps out of line, so that the code of its callers,
// and so their rounding, is that without the option
#define GWSL_HD_OPTION inline __attribute__((noinline))
#define GWSL_TABLE inline const
#define GWSL_UNROLL
#endif

namespace gwsl {

// The single- and double-precision forms of the mathematical functions, so that a model computes in the precision
// of its template parameter: the single-precision form calls the single-precision functions
namespace math {
#define GWSL_MATH(name, single) \
    GWSL_HD float name(float x) { return single(x); } \
    GWSL_HD double name(double x) { return ::name(x); }
GWSL_MATH(cbrt, cbrtf)
GWSL_MATH(log, logf)
GWSL_MATH(sqrt, sqrtf)
GWSL_MATH(atan, atanf)
GWSL_MATH(exp, expf)
GWSL_MATH(fabs, fabsf)
GWSL_MATH(floor, floorf)
GWSL_MATH(sin, sinf)
GWSL_MATH(cos, cosf)
#undef GWSL_MATH
GWSL_HD float pow(float x, float y) { return powf(x, y); }
GWSL_HD double pow(double x, double y) { return ::pow(x, y); }
GWSL_HD float fmax(float x, float y) { return fmaxf(x, y); }
GWSL_HD double fmax(double x, double y) { return ::fmax(x, y); }
GWSL_HD float fmin(float x, float y) { return fminf(x, y); }
GWSL_HD double fmin(double x, double y) { return ::fmin(x, y); }
}  // namespace math

}  // namespace gwsl

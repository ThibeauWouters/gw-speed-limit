"""Convenience type aliases for jaxtyping scalar annotations."""

from jaxtyping import Array, Complex, Float, Int

FloatScalar = Float[Array, ""]
IntScalar = Int[Array, ""]
ComplexScalar = Complex[Array, ""]
FloatLike = float | Float[Array, ""]
ComplexLike = complex | ComplexScalar

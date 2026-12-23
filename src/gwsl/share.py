"""Compiled programs that take the data as arguments.

A function that is compiled for a likelihood has the data in it as constants, so that every new data set needs a new compilation. Here
the objects that make up a function (the likelihood, the prior, ...) are taken apart into their numbers, which become arguments of the
program, and all the rest (classes, names, sizes, ...), which fixes the code. Programs are kept by the rest and the shapes of the
numbers: with other numbers of the same shapes nothing is traced or compiled again, and a later process finds the program in JAX's
persistent cache.

Only classes that are registered with ``shareable`` are taken apart. Any other object stays a constant, and only shares a program with
itself: forgetting to register a class costs a compilation, but cannot give the numbers of another data set.
"""
import dataclasses
import types
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

CLASSES: dict[type, tuple[frozenset[str], frozenset[str]]] = {}
NAMED: dict[type, str] = {}
PROGRAMS: dict[Any, Any] = {}


def shareable(cls: type, static: tuple[str, ...] = (), unused: tuple[str, ...] = ()) -> None:
    """Register a class. The numbers in its attributes (floats and arrays, also within tuples, lists and dictionaries) become arguments,
    but for the attributes ``static``, whose values fix the code. The attributes ``unused`` are not there in the program: using one is
    an error, not a stale value."""
    CLASSES[cls] = frozenset(static), frozenset(unused)


def named(cls: type, attribute: str) -> None:
    """Register a class of constants of which those with the same ``attribute`` are the same."""
    NAMED[cls] = attribute


class Constant:
    """An object that is part of the code, equal to itself only, or to those with the same ``key``."""

    def __init__(self, value: Any, key: Any = None) -> None:
        self.value, self.key = value, key

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Constant) and (self.value is other.value if self.key is None else self.key == other.key)

    def __hash__(self) -> int:
        return hash(id(self.value) if self.key is None else self.key)


class Parts:
    """Objects taken apart: ``numbers``, and ``code``, which is hashable and holds the rest."""

    def __init__(self, *objects: Any) -> None:
        self.numbers: list[Any] = []
        self._seen: dict[int, int] = {}
        self._keep: list[Any] = []                                   # what is seen must live, as another object could get its id
        self.code = tuple(self._take(x, False) for x in objects)

    def _take(self, x: Any, static: bool) -> Any:
        if x is None or isinstance(x, (bool, int, str)):
            return "value", type(x), x
        if isinstance(x, (float, np.generic)) and static:
            return "value", type(x), x
        if isinstance(x, (np.ndarray, jax.Array)) and static:
            y = np.asarray(x)
            return "constant", Constant(x, (y.shape, str(y.dtype), y.tobytes()))
        if isinstance(x, (float, np.generic, jax.Array)) or (isinstance(x, np.ndarray) and x.dtype.kind in "fiub"):
            self.numbers.append(x)
            return "number", len(self.numbers) - 1
        if type(x) in (tuple, list):
            return type(x).__name__, tuple(self._take(v, static) for v in x)
        if type(x) is dict:
            return "dict", tuple((k, self._take(v, static)) for k, v in x.items())
        if type(x) in NAMED:
            return "constant", Constant(x, (type(x), getattr(x, NAMED[type(x)])))
        if isinstance(x, types.MethodType) and type(x.__self__) in CLASSES:
            return "method", self._take(x.__self__, static), x.__name__
        if type(x) not in CLASSES:
            return "constant", Constant(x)
        if id(x) in self._seen:
            return "again", self._seen[id(x)]
        n = self._seen[id(x)] = len(self._seen)
        self._keep.append(x)
        fixed, unused = CLASSES[type(x)]
        values = {f.name: getattr(x, f.name) for f in dataclasses.fields(x)} if dataclasses.is_dataclass(x) else vars(x)
        return "object", Constant(type(x)), n, tuple((k, self._take(v, static or k in fixed)) for k, v in values.items() if k not in unused)

    def rebuild(self, numbers: Any) -> tuple[Any, ...]:
        """The objects with other numbers; the originals are not touched."""
        made: dict[int, Any] = {}

        def put(node: Any) -> Any:
            kind = node[0]
            if kind == "value":
                return node[2]
            if kind == "constant":
                return node[1].value
            if kind == "number":
                return numbers[node[1]]
            if kind in ("tuple", "list"):
                return (tuple if kind == "tuple" else list)(put(v) for v in node[1])
            if kind == "dict":
                return {k: put(v) for k, v in node[1]}
            if kind == "method":
                return getattr(put(node[1]), node[2])
            if kind == "again":
                return made[node[1]]
            x = made[node[2]] = object.__new__(node[1].value)
            for k, v in node[3]:
                object.__setattr__(x, k, put(v))
            return x

        return tuple(put(node) for node in self.code)


def _argument(x: Any) -> Any:
    # a Python float keeps the precision of what it meets, as it does as a constant
    return x if type(x) is float else jnp.asarray(np.asarray(x))


def _shape(x: Any) -> Any:
    return "float" if type(x) is float else (np.shape(x), str(x.dtype), bool(getattr(x, "weak_type", False)))


def compiled(name: Any, build: Any, objects: tuple[Any, ...], args: tuple[Any, ...]) -> Any:
    """The function ``build(*objects)`` compiled for arguments like ``args``. ``name`` (hashable) must hold everything else that ``build``
    depends on."""
    parts = Parts(*objects)
    numbers = [_argument(x) for x in parts.numbers]
    leaves, tree = jax.tree_util.tree_flatten(args)
    key = (name, parts.code, tuple(map(_shape, numbers)), tree, tuple(map(_shape, leaves)), str(jnp.zeros(()).dtype))
    if key not in PROGRAMS:
        PROGRAMS[key] = jax.jit(lambda numbers, *a: build(*parts.rebuild(numbers))(*a)).lower(numbers, *args).compile()
    program = PROGRAMS[key]
    return lambda *a: program(numbers, *a)


def in_chunks(f: Any, points: dict[str, Any], size: int) -> Any:
    """``f`` of the points (a dictionary of arrays), ``size`` at a time, so that it is compiled for one shape only: the last chunk is
    filled up with copies of its last point, which are cut off again."""
    n, out = len(next(iter(points.values()))), []
    for start in range(0, n, size):
        chunk = {k: np.asarray(v[start:start + size]) for k, v in points.items()}
        m = min(size, n - start)
        result = f({k: jnp.asarray(np.pad(v, (0, size - m), mode="edge")) for k, v in chunk.items()})
        out.append(jax.tree_util.tree_map(lambda v, m=m: np.asarray(v)[:m], result))
    return jax.tree_util.tree_map(lambda *v: np.concatenate(v), *out)

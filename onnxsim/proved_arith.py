"""Machine-checked arithmetic for integer accumulators and their rescaling.

An integer matrix product or convolution sums ``b + sum_k w_k * d_k`` in a
32-bit word that wraps around. The functions here give the least and greatest
value of that sum over every activation in a box, and whether the word can
wrap. They are proved in nfcxx's ``lean/Arith/Accum.lean`` (Lean 4), for sums of
any length: the range holds every sum and both its ends are reached
(``range_sound``, ``range_attained``), and "does not wrap" is true exactly when
the wrapping machine is right for every activation (``noWrap_iff``). The proved
definitions are what runs, from the library :mod:`onnxsim.proved_grad` uses.

:func:`requant_comparison` finds every accumulator that a runtime's 32-bit
float multiply rescales to another output than exact arithmetic
(``lean/Arith/Requant.lean``, ``differ_iff`` and ``within_one_iff``).

:func:`same_computation` checks a numbering of the values of two graphs
(``lean/Arith/Graph.lean``, ``same_value``).

:func:`layers_within` bounds the difference of two layers whose weights were
computed differently (``lean/Arith/Affine.lean``, ``near_correct``).

Not covered by the proof: this file, which adds up the positive and the
negative weights of each channel and hands the two sums over.
``docs/proved-arith.md`` has the whole picture.
"""

from fractions import Fraction
from typing import List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from onnxsim.proved_grad import ProvedAutogradUnavailable, _call_library

__all__ = [
    "PaddedRange",
    "DynamicRange",
    "ProvedAutogradUnavailable",
    "Range",
    "RequantComparison",
    "accumulator_ranges",
    "dynamic_accumulator_ranges",
    "layers_within",
    "max_safe_depth",
    "padded_accumulator_ranges",
    "product_relative_error",
    "requant_comparison",
    "same_computation",
]


class Range(NamedTuple):
    lo: int
    hi: int
    fits_int32: bool  # no activation in the box makes the 32-bit word wrap


class PaddedRange(NamedTuple):
    lo: int
    hi: int
    fits_int32: bool
    lo_attained: bool  # by a window that lies inside the input
    hi_attained: bool


class DynamicRange(NamedTuple):
    lo: int
    zero_point_at_lo: int
    hi: int
    zero_point_at_hi: int
    fits_int32: bool


class RequantComparison(NamedTuple):
    within_one: bool  # no accumulator gives an output that is off by more than one
    differ: List[Tuple[int, int]]  # disjoint, ascending, both ends included

    def total(self) -> int:
        """How many accumulators give another output than the ideal one."""
        return sum(hi - lo + 1 for lo, hi in self.differ)


def _ask(head: str, lines: Sequence[str] = ()) -> List[List[int]]:
    request = "\n".join([f"arith {head}", *lines])
    answer = _call_library(None)(request.encode()).decode().split("\n")
    if answer[0] != "ok":
        raise ValueError(f"proved arithmetic: {answer[0]}")
    return [[int(word) for word in line.split()] for line in answer[1:]]


def _channels(weights: np.ndarray, bias: np.ndarray) -> List[str]:
    """One line for each row of ``weights``: the sum of its positive entries,
    minus the sum of its negative ones, and its bias."""
    w = np.asarray(weights, dtype=np.int64)
    if w.ndim != 2:
        raise ValueError(f"expected [channels, taps], got {w.shape}")
    b = np.broadcast_to(np.asarray(bias, dtype=np.int64).reshape(-1), (w.shape[0],))
    positive = np.maximum(w, 0).sum(axis=1)
    negative = np.maximum(-w, 0).sum(axis=1)
    return [f"{p} {n} {c}" for p, n, c in zip(positive, negative, b)]


def accumulator_ranges(
    weights: np.ndarray, d_lo: int, d_hi: int, bias: np.ndarray = np.zeros(1, np.int64)
) -> List[Range]:
    """The range of ``bias + sum_k w_k * d_k`` for each row ``w`` of ``weights``
    (its zero point taken off), over every ``d_k`` in ``[d_lo, d_hi]``."""
    rows = _ask(f"range {d_lo} {d_hi}", _channels(weights, bias))
    return [Range(lo, hi, bool(fits)) for lo, hi, fits in rows]


def padded_accumulator_ranges(
    weights: np.ndarray, d_lo: int, d_hi: int, bias: np.ndarray = np.zeros(1, np.int64)
) -> List[PaddedRange]:
    """The same where any ``d_k`` may also be 0: the window of a convolution
    over its padding."""
    rows = _ask(f"padded {d_lo} {d_hi}", _channels(weights, bias))
    return [PaddedRange(lo, hi, *map(bool, flags)) for lo, hi, *flags in rows]


def dynamic_accumulator_ranges(
    weights: np.ndarray, zp_lo: int, zp_hi: int, top: int = 255
) -> List[DynamicRange]:
    """The range of ``sum_k w_k * (x_k - z)`` over every ``x_k`` in ``[0, top]``
    and every zero point ``z`` in ``[zp_lo, zp_hi]``, one for the whole sum."""
    rows = _ask(f"dynamic {top} {zp_lo} {zp_hi}", _channels(weights, np.zeros(1)))
    return [
        DynamicRange(lo, z_lo, hi, z_hi, bool(fits))
        for lo, z_lo, hi, z_hi, fits in rows
    ]


def max_safe_depth(max_weight: int, max_activation: int) -> int:
    """How many products with ``|w| <= max_weight`` and ``|d| <= max_activation``
    a 32-bit accumulator can sum without ever wrapping. Exact: one more can wrap."""
    return _ask(f"depth {max_weight} {max_activation}")[0][0]


def requant_comparison(
    channels: Sequence[Tuple[Fraction, Fraction, int, int]],
    zero_point: int,
    qmin: int,
    qmax: int,
) -> List[RequantComparison]:
    """Where ``clamp(rint(fl(fl(acc) * m32)) + zero_point)``, with ``fl`` the
    rounding to a 32-bit float, is not ``clamp(rint(acc * m) + zero_point)``.
    ``rint`` rounds half to even.

    A channel is ``(m, m32, lo, hi)``: the exact multiplier, the float one, and
    the range of its accumulators, which are 32-bit integers. ``m32`` must be
    between 2**-64 and 2**64; no product then leaves the range of normal floats.
    Raises ``ValueError`` otherwise.
    """
    lines = [
        f"{m32.numerator} {m32.denominator} {m.numerator} {m.denominator} {lo} {hi}"
        for m, m32, lo, hi in channels
    ]
    answers = []
    for within_one, *ends in _ask(f"requant {qmin} {qmax} {zero_point}", lines):
        gaps: List[Tuple[int, int]] = []
        for lo, hi in sorted(zip(ends[::2], ends[1::2])):
            if gaps and lo <= gaps[-1][1]:
                gaps[-1] = (gaps[-1][0], max(hi, gaps[-1][1]))
            else:
                gaps.append((lo, hi))
        answers.append(RequantComparison(bool(within_one), gaps))
    return answers


def product_relative_error(max_accumulator: int) -> Fraction:
    """A bound for the relative error of ``fl(fl(acc) * fl(s))`` against
    ``acc * s``, for every ``s`` and every ``|acc| <= max_accumulator``."""
    numerator, denominator = _ask(f"product {max_accumulator}")[0]
    return Fraction(numerator, denominator)


def same_computation(
    classes: Sequence[str], first: Sequence[str], second: Sequence[str]
) -> bool:
    """Whether every value of two graphs is what its class says. If so, values
    of one class are equal, whatever the operators compute.

    An operator is a number, and equal numbers mean the same function. A class
    is ``OP CLASS...``, the operator and the classes of its arguments. A value is
    ``CLASS OP VALUE...``, or ``CLASS = VALUE`` for a copy. Classes, and the
    values of each graph, are numbered from 0 in the order given.
    """
    request = "\n".join(
        [f"arith graph {len(classes)} {len(first)}", *classes, *first, *second]
    )
    answer = _call_library(None)(request.encode()).decode().split("\n")
    if answer[0] != "ok":
        raise ValueError(answer[0])
    return answer[1] == "true"


def _dyads(values: np.ndarray) -> List[str]:
    """Each float as ``M E`` for ``M / 2**E``, exactly."""
    fraction, exponent = np.frexp(np.asarray(values, dtype=np.float64).reshape(-1))
    m = np.ldexp(fraction, 53).astype(np.int64)
    lowest = np.where(m == 0, 1, m & -m)  # the greatest power of two in m
    m //= lowest
    e = np.where(m == 0, 0, 53 - exponent - (np.frexp(lowest.astype(float))[1] - 1))
    return [
        f"{a} {b}" if b >= 0 else f"{a << -b} 0" for a, b in zip(m.tolist(), e.tolist())
    ]


#: The weights of one side of :func:`layers_within`: ``(weights, bias, after)``
#: with one row of weights and one bias for each output channel. ``after`` is a
#: list of ``(s, t)``, each one number per channel: the layer is followed by
#: ``y * s + t`` for each of them, the first first.
Layer = Tuple[np.ndarray, np.ndarray, Sequence[Tuple[np.ndarray, np.ndarray]]]


def layers_within(
    tolerance: float,
    box: Optional[Tuple[float, float]],
    first: Layer,
    second: Layer,
) -> bool:
    """Whether the outputs of two layers ``sum_k w_k * x_k + b`` over the same
    inputs differ by at most ``tolerance``, for all inputs in the box, or for
    all inputs. In exact arithmetic over the numbers given, which must be finite.
    ``False`` with a box means that some inputs in it give a greater difference,
    if every ``x_k`` can be chosen freely.
    """
    weights = [_dyads(np.stack([w, v], -1)) for w, v in zip(first[0], second[0])]
    biases = _dyads(np.stack([first[1], second[1]], -1))
    after = [
        _dyads(np.stack([x for pair in side[2] for x in pair], -1)) if side[2] else []
        for side in (first, second)
    ]
    channels = len(weights)
    lines = []
    for c in range(channels):
        lines.append(" ".join(biases[2 * c : 2 * c + 2]))
        for numbers in after:
            each = len(numbers) // channels
            lines.append(" ".join(numbers[each * c : each * (c + 1)]))
        lines.append(" ".join(weights[c]))
    head = _dyads(np.array([tolerance, *(box or ())]))
    return all(near == [1] for near in _ask("affine " + " ".join(head), lines))

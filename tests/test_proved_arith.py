"""onnxsim.proved_arith: the machine-checked range of an integer accumulator.

The formulas are proved (nfcxx's lean/Arith); what is tested is the way to them:
that the right numbers go in and come back in the right places.
"""

import itertools
import subprocess
import sys

import numpy as np
import onnx
import pytest
from onnx import parser

from onnxsim import llm_int8, model_info, precision_estimator, proved_arith

INT32 = np.iinfo(np.int32)


def _sums(w, values, bias=0):
    return [bias + int(np.dot(w, d)) for d in itertools.product(values, repeat=len(w))]


def test_ranges_against_every_activation():
    rng = np.random.default_rng(0)
    for _ in range(30):
        w = rng.integers(-5, 6, size=(3, 4))
        lo = int(rng.integers(-4, 3))
        hi = lo + int(rng.integers(0, 4))
        bias = rng.integers(-9, 9, size=3)
        box = range(lo, hi + 1)
        plain = proved_arith.accumulator_ranges(w, lo, hi, bias)
        padded = proved_arith.padded_accumulator_ranges(w, lo, hi, bias)
        for c in range(3):
            inside = _sums(w[c], box, int(bias[c]))
            window = _sums(w[c], {0, *box}, int(bias[c]))
            assert plain[c] == (min(inside), max(inside), True)
            assert padded[c][:3] == (min(window), max(window), True)
            # "attained" is a promise about a window inside, never the reverse
            assert not padded[c].lo_attained or min(inside) == min(window)
            assert not padded[c].hi_attained or max(inside) == max(window)


def test_dynamic_range_against_every_zero_point():
    rng = np.random.default_rng(1)
    for _ in range(20):
        w = rng.integers(-5, 6, size=(2, 3))
        zl, zh = sorted(int(z) for z in rng.integers(0, 6, size=2))
        for c, r in enumerate(proved_arith.dynamic_accumulator_ranges(w, zl, zh, 5)):
            by_zp = {z: _sums(w[c], range(-z, 5 - z + 1)) for z in range(zl, zh + 1)}
            assert (
                r.lo == min(map(min, by_zp.values())) == min(by_zp[r.zero_point_at_lo])
            )
            assert (
                r.hi == max(map(max, by_zp.values())) == max(by_zp[r.zero_point_at_hi])
            )


def test_fits_changes_at_the_edge_of_int32():
    one = np.ones((1, 1), np.int64)
    for bias, fits in ((INT32.max - 1, True), (INT32.max, False)):
        assert proved_arith.accumulator_ranges(one, 0, 1, bias)[0].fits_int32 is fits
    for bias, fits in ((INT32.min + 1, True), (INT32.min, False)):
        assert proved_arith.accumulator_ranges(one, -1, 0, bias)[0].fits_int32 is fits


def test_depth_is_the_limit_the_quantizers_use():
    depth = proved_arith.max_safe_depth(127, 255)
    assert depth == 66311
    assert depth == llm_int8._MAX_SAFE_INT32_REDUCTION_DEPTH
    assert depth == precision_estimator.MAX_SAFE_INT32_REDUCTION_DEPTH
    at = proved_arith.accumulator_ranges(np.full((1, depth), 127), -255, 255)[0]
    past = proved_arith.accumulator_ranges(np.full((1, depth + 1), 127), -255, 255)[0]
    assert at.fits_int32 and not past.fits_int32


def test_what_is_refused():
    w = np.ones((1, 2), np.int64)
    with pytest.raises(ValueError, match="bad bounds"):
        proved_arith.accumulator_ranges(w, 3, 2)
    with pytest.raises(ValueError, match="channels"):
        proved_arith.accumulator_ranges(w[0], 0, 1)
    # beyond 64 bits the library ends the call; it does not wrap
    with pytest.raises(RuntimeError, match="64 bits"):
        proved_arith.accumulator_ranges(w * 2**61, 0, 2**20)
    assert proved_arith.accumulator_ranges(w, 0, 1)[0] == (0, 2, True)


def _huge(n="4611686018427387904"):
    return parser.parse_model(
        f"""<ir_version: 8, opset_import: ["" : 17]>
        g (float[N,{n},8] x) => (float[N,{n},8] y) {{ y = Relu(x) }}"""
    )


def test_a_size_past_64_bits_is_an_error_not_a_wrong_number():
    with pytest.raises(OverflowError, match="does not fit 64 bits"):
        model_info.ModelInfo(_huge())
    assert model_info.ModelInfo(_huge("1024")).mem_access.subs({"N": 2}) >= 0


def test_the_command_line_still_succeeds_when_the_report_overflows(tmp_path):
    src, dst = tmp_path / "in.onnx", tmp_path / "out.onnx"
    onnx.save(_huge(), src)
    done = subprocess.run(
        [sys.executable, "-m", "onnxsim", str(src), str(dst), "0"],
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    assert "does not fit 64 bits" in done.stdout
    assert onnx.load(dst).graph.node[0].op_type == "Relu"

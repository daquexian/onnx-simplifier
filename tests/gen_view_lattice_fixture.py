"""Regenerate ``tests/data/view_lattice_cases.txt``, the cross-check fixture for
``onnxsim/view_lattice_core_test.cpp``.

Random layout-op chains are run through the pure-Python prototype
(``onnxsim.view_lattice``) and written out with the expected outcome and, when the
chain composes as a strided view, the expected canonical strides and offset. Each
case is also checked against numpy (the independent oracle), so a disagreement in the
prototype fails generation instead of being baked into the fixture.

Usage: python tests/gen_view_lattice_fixture.py [out_path]
"""

import importlib.util
import itertools
import sys
from pathlib import Path

import numpy as np

# Load the prototype by path: it needs only numpy/onnx, not the compiled extension.
_spec = importlib.util.spec_from_file_location(
    "view_lattice_py", Path(__file__).parent.parent / "onnxsim" / "view_lattice.py"
)
vl = importlib.util.module_from_spec(_spec)
sys.modules["view_lattice_py"] = vl  # dataclasses needs the module registered
_spec.loader.exec_module(vl)

OUT = Path(__file__).parent / "data" / "view_lattice_cases.txt"
NUM_CASES = 1500


def _factorisations(rng, n):
    """A random ordered factorisation of n into 1..4 factors, possibly with 1s."""
    dims = []
    rem = n
    for _ in range(int(rng.integers(1, 5))):
        divs = [d for d in range(1, rem + 1) if rem % d == 0]
        d = int(rng.choice(divs))
        dims.append(d)
        rem //= d
    dims.append(rem)
    dims = [d for d in dims if d != 1 or rng.random() < 0.15]
    return dims or [1]


def _random_op(rng, x):
    """(vl._Op, numpy result) for a random op applicable to x, or None."""
    k = rng.choice(
        ["transpose", "reshape", "slice", "expand", "identity"],
        p=[0.3, 0.4, 0.15, 0.1, 0.05],
    )
    if k == "identity":
        return vl._Op("identity"), x
    if k == "transpose" and x.ndim >= 2:
        perm = tuple(int(p) for p in rng.permutation(x.ndim))
        return vl._Op("transpose", perm=perm), np.transpose(x, perm)
    if k == "reshape":
        shape = tuple(_factorisations(rng, x.size))
        return vl._Op("reshape", shape=shape), x.reshape(shape)
    if k == "slice":
        a = int(rng.integers(0, x.ndim))
        d = x.shape[a]
        step = int(rng.choice([1, 1, 2, -1, -1, -2, 3]))
        start = int(rng.integers(-d - 2, d + 3))
        end = int(rng.integers(-d - 2, d + 3))
        if rng.random() < 0.3:
            start, end = (0, 1 << 62) if step > 0 else (-1, -(1 << 62))
        sl = [slice(None)] * x.ndim
        sl[a] = slice(start, end, step)  # python slicing == ONNX clamping here
        y = x[tuple(sl)]
        if y.size == 0:
            return None
        return vl._Op("slice", axes={a: (start, end, step)}), y
    if k == "expand" and x.ndim <= 4:
        shape = list(x.shape)
        for i in range(len(shape)):
            if shape[i] == 1 and rng.random() < 0.7:
                shape[i] = int(rng.integers(1, 4))
        if rng.random() < 0.3:
            shape = [int(rng.integers(1, 3))] + shape
        shape = tuple(shape)
        return vl._Op("expand", shape=shape), np.broadcast_to(x, shape)
    return None


def _inverse_ops(rng, ops_and_shapes):
    """Ops that undo ``ops_and_shapes`` (only transpose/reshape are invertible)."""
    out = []
    for op, in_shape in reversed(ops_and_shapes):
        if op.kind == "transpose":
            out.append(
                vl._Op("transpose", perm=tuple(int(i) for i in np.argsort(op.perm)))
            )
        elif op.kind == "reshape":
            out.append(vl._Op("reshape", shape=tuple(in_shape)))
        else:
            return None
    return out


def _run(ops, x):
    for op in ops:
        x = op.on_array(x)
        if x is None:
            return None
    return x


def _final_layout(ops, in_shape):
    """Replicates vl._fold_chain's view/array carry; returns the StridedView or None."""
    layout = vl.StridedView.contiguous(in_shape)
    for op in ops:
        nxt = op.on_view(layout)
        if nxt is None:
            return None
        layout = nxt
    return layout


def _truth(x_in, y):
    """numpy oracle: the single op y equals w.r.t. x_in, as (kind, perm)."""
    if x_in.shape == y.shape and np.array_equal(x_in, y):
        return "identity", ()
    if np.array_equal(x_in.ravel(), y.ravel()):
        return "reshape", ()
    if x_in.ndim == y.ndim and x_in.ndim <= 6:
        for perm in itertools.permutations(range(x_in.ndim)):
            t = np.transpose(x_in, perm)
            if t.shape == y.shape and np.array_equal(t, y):
                return "transpose", perm
    return "irreducible", ()


def _fmt_op(op):
    if op.kind == "identity":
        return "op identity"
    if op.kind == "transpose":
        return "op transpose " + " ".join(map(str, op.perm))
    if op.kind == "reshape":
        return "op reshape " + " ".join(map(str, op.shape))
    if op.kind == "expand":
        return "op expand " + " ".join(map(str, op.shape))
    return "op slice " + " ".join(
        f"{a}:{s}:{e}:{t}" for a, (s, e, t) in op.axes.items()
    )


def main(path):
    rng = np.random.default_rng(20260101)
    lines = ["# generated by tests/gen_view_lattice_fixture.py -- do not edit", ""]
    n_cases, tally = 0, {}
    while n_cases < NUM_CASES:
        in_shape = tuple(
            _factorisations(rng, int(rng.choice([6, 12, 24, 30, 36, 48, 60, 120])))
        )
        x = np.arange(int(np.prod(in_shape)), dtype=np.int64).reshape(in_shape)
        ops, cur = [], x
        shapes = []
        round_trip = rng.random() < 0.45
        for _ in range(int(rng.integers(1, 5))):
            r = _random_op(rng, cur)
            if r is None:
                continue
            if round_trip and r[0].kind not in ("transpose", "reshape"):
                continue
            shapes.append((r[0], cur.shape))
            ops.append(r[0])
            cur = r[1]
        if not ops:
            continue
        if round_trip:
            inv = _inverse_ops(rng, shapes)
            if inv:
                ops += inv
        y = _run(ops, x)
        if y is None:
            continue
        kind, perm = vl._fold_chain(ops, x.shape, y.shape, 1 << 22)
        if kind != "skipped":
            tk, tp = _truth(x, y)
            assert (kind, tuple(perm)) == (tk, tuple(tp)), (
                in_shape,
                [_fmt_op(o) for o in ops],
                kind,
                perm,
                tk,
                tp,
            )
        lay = _final_layout(ops, x.shape)
        lines.append(f"case c{n_cases}")
        lines.append("in " + " ".join(map(str, in_shape)))
        lines += [_fmt_op(o) for o in ops]
        lines.append("out " + " ".join(map(str, y.shape)))
        lines.append(
            "expect " + kind + (" " + " ".join(map(str, perm)) if perm else "")
        )
        if lay is None:
            lines.append("view copy")
        else:
            _, st, off = lay.canonical()
            lines.append("view " + " ".join(map(str, st)) + f" offset {off}")
        lines.append("end")
        lines.append("")
        tally[kind] = tally.get(kind, 0) + 1
        n_cases += 1
    Path(path).write_text("\n".join(lines))
    print("wrote", path, tally)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else OUT)

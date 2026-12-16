"""``onnxsim.view_lattice``: exact folding of chains of layout ops (Transpose, Reshape, Slice, ...).

These tests run the pure-Python reference ``fold_view_chains_py``; the C++ port (and its
dynamic-shape support) is covered by ``tests/test_ported_view_lattice.py``.

Every rewrite is checked numerically against onnxruntime, and the strided-view algebra is
checked against numpy as the oracle.
"""

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import helper, parser

from onnxsim import view_lattice as vl


def _model(body, opset=17, ir_version=8):
    return parser.parse_model(
        f'<ir_version: {ir_version}, opset_import: ["" : {opset}]> {body}'
    )


def _run(model, feeds):
    sess = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    return sess.run(None, feeds)


def _fold_and_check(model, x, expect_kinds, expect_ops=None):
    folded, reports = vl.fold_view_chains_py(model)
    onnx.checker.check_model(folded)
    assert [r.kind for r in reports] == expect_kinds
    if expect_ops is not None:
        assert [n.op_type for n in folded.graph.node] == expect_ops
    feeds = {model.graph.input[0].name: x}
    for a, b in zip(_run(model, feeds), _run(folded, feeds)):
        np.testing.assert_array_equal(a, b)
    return folded, reports


X = np.arange(2 * 3 * 4 * 5, dtype=np.float32).reshape(2, 3, 4, 5)


def test_nchw_nhwc_round_trip_is_identity():
    m = _model(
        """g (float[2,3,4,5] x) => (float[2,3,4,5] y) {
          t = Transpose<perm=[0,2,3,1]>(x)
          r = Reshape(t, s1)
          r2 = Reshape(r, s2)
          y = Transpose<perm=[0,3,1,2]>(r2)
        }"""
    )
    m.graph.initializer.extend(
        [
            helper.make_tensor("s1", onnx.TensorProto.INT64, [3], [2, 20, 3]),
            helper.make_tensor("s2", onnx.TensorProto.INT64, [4], [2, 4, 5, 3]),
        ]
    )
    folded, reports = _fold_and_check(m, X, ["identity"], ["Identity"])
    assert reports[0].replaced
    assert [
        i.name for i in folded.graph.initializer
    ] == []  # the shape constants went with it


def test_two_transposes_become_one():
    m = _model(
        """g (float[2,3,4,5] x) => (float[5,2,4,3] y) {
          a = Transpose<perm=[1,0,3,2]>(x)
          y = Transpose<perm=[2,1,3,0]>(a)
        }"""
    )
    _fold_and_check(m, X, ["transpose"], ["Transpose"])


def test_unsqueeze_transpose_squeeze_is_one_transpose():
    m = _model(
        """g (float[3,4] x) => (float[4,3] y) {
          u = Unsqueeze(x, ax)
          t = Transpose<perm=[0,2,1]>(u)
          y = Squeeze(t, ax)
        }""",
        opset=17,
    )
    m.graph.initializer.append(
        helper.make_tensor("ax", onnx.TensorProto.INT64, [1], [0])
    )
    _fold_and_check(
        m, np.arange(12, dtype=np.float32).reshape(3, 4), ["transpose"], ["Transpose"]
    )


def test_transpose_then_flatten_across_the_permutation_is_irreducible():
    m = _model(
        """g (float[2,3,4] x) => (float[24] y) {
          t = Transpose<perm=[2,0,1]>(x)
          y = Reshape(t, s)
        }"""
    )
    m.graph.initializer.append(
        helper.make_tensor("s", onnx.TensorProto.INT64, [1], [24])
    )
    _fold_and_check(
        m, np.arange(24, dtype=np.float32).reshape(2, 3, 4), ["irreducible"]
    )


def test_reshape_chain_through_a_noop_transpose_is_one_reshape():
    m = _model(
        """g (float[2,3,4] x) => (float[4,6] y) {
          a = Reshape(x, s1)
          t = Transpose<perm=[0,1]>(a)
          y = Reshape(t, s2)
        }"""
    )
    m.graph.initializer.extend(
        [
            helper.make_tensor("s1", onnx.TensorProto.INT64, [2], [6, 4]),
            helper.make_tensor("s2", onnx.TensorProto.INT64, [2], [4, 6]),
        ]
    )
    _fold_and_check(
        m, np.arange(24, dtype=np.float32).reshape(2, 3, 4), ["reshape"], ["Reshape"]
    )


def test_full_slice_is_identity():
    m = _model(
        """g (float[2,3,4] x) => (float[2,3,4] y) {
          y = Slice(x, st, en, ax)
        }"""
    )
    m.graph.initializer.extend(
        [
            helper.make_tensor("st", onnx.TensorProto.INT64, [1], [0]),
            helper.make_tensor("en", onnx.TensorProto.INT64, [1], [2**62]),
            helper.make_tensor("ax", onnx.TensorProto.INT64, [1], [1]),
        ]
    )
    _fold_and_check(
        m, np.arange(24, dtype=np.float32).reshape(2, 3, 4), ["identity"], ["Identity"]
    )


def test_intermediate_with_two_consumers_breaks_the_chain():
    m = _model(
        """g (float[3,4] x) => (float[3,4] y, float[4,3] z) {
          a = Transpose<perm=[1,0]>(x)
          y = Transpose<perm=[1,0]>(a)
          z = Relu(a)
        }"""
    )
    folded, reports = vl.fold_view_chains_py(m)
    # ``a`` feeds Relu too, so it must stay: the two Transposes are separate chains.
    assert [n.op_type for n in folded.graph.node] == ["Transpose", "Transpose", "Relu"]
    assert all(not r.replaced for r in reports)


def test_intermediate_graph_output_breaks_the_chain():
    m = _model(
        """g (float[3,4] x) => (float[4,3] a, float[3,4] y) {
          a = Transpose<perm=[1,0]>(x)
          y = Transpose<perm=[1,0]>(a)
        }"""
    )
    folded, _ = vl.fold_view_chains_py(m)
    assert [n.op_type for n in folded.graph.node] == ["Transpose", "Transpose"]


def test_dynamic_dim_is_skipped():
    m = _model(
        """g (float[N,4] x) => (float[N,4] y) {
          a = Transpose<perm=[1,0]>(x)
          y = Transpose<perm=[1,0]>(a)
        }"""
    )
    folded, reports = vl.fold_view_chains_py(m)
    assert reports == []
    assert [n.op_type for n in folded.graph.node] == ["Transpose", "Transpose"]


def test_large_copying_reshape_is_skipped_not_evaluated():
    m = _model(
        """g (float[64,64] x) => (float[64,64] y) {
          t = Transpose<perm=[1,0]>(x)
          r = Reshape(t, s1)
          r2 = Reshape(r, s2)
          y = Transpose<perm=[1,0]>(r2)
        }"""
    )
    m.graph.initializer.extend(
        [
            helper.make_tensor("s1", onnx.TensorProto.INT64, [1], [4096]),
            helper.make_tensor("s2", onnx.TensorProto.INT64, [2], [64, 64]),
        ]
    )
    # t (transpose) -> r (flatten) needs a copy; with a tiny cap the chain is skipped.
    _, reports = vl.fold_view_chains_py(m, max_elements=100)
    assert [r.kind for r in reports] == ["skipped"]
    # With the default cap it is evaluated and found to be the identity.
    _, reports = vl.fold_view_chains_py(m)
    assert [r.kind for r in reports] == ["identity"]


# --- the strided-view algebra against numpy ---------------------------------------------------


def _random_view_program(rng):
    rank = int(rng.integers(1, 5))
    shape = tuple(int(d) for d in rng.integers(1, 5, size=rank))
    return shape


def test_strided_view_reshape_values_match_numpy():
    rng = np.random.default_rng(0)
    seen_view = seen_copy = 0
    for _ in range(600):
        shape = _random_view_program(rng)
        a = np.arange(int(np.prod(shape))).reshape(shape)
        v = vl.StridedView.contiguous(shape)
        if len(shape) > 1 and rng.random() < 0.7:
            perm = tuple(int(p) for p in rng.permutation(len(shape)))
            a, v = np.transpose(a, perm), v.transpose(perm)
        np.testing.assert_array_equal(v.indices(), a)
        n = a.size
        new, rem = [], n
        while rem > 1 and len(new) < 3:
            d = int(rng.choice([d for d in range(1, rem + 1) if rem % d == 0]))
            new.append(d)
            rem //= d
        new = tuple(new + [rem])
        view = v.reshape(new)
        if view is None:
            seen_copy += 1
        else:
            np.testing.assert_array_equal(view.indices(), a.reshape(new))
            seen_view += 1
    assert seen_view > 50 and seen_copy > 50


def test_strided_view_reshape_none_iff_numpy_must_copy():
    rng = np.random.default_rng(1)
    for _ in range(400):
        shape = _random_view_program(rng)
        base = np.arange(int(np.prod(shape))).reshape(shape)
        perm = tuple(int(p) for p in rng.permutation(len(shape)))
        a = np.transpose(base, perm)
        v = vl.StridedView.contiguous(shape).transpose(perm)
        n = a.size
        new = (n,) if rng.random() < 0.5 else (a.shape[0], n // a.shape[0])
        try:
            a_copy = a.copy()  # contiguous copy, only used to compare values
            b = np.reshape(
                a, new, copy=False
            )  # raises if a view is impossible (numpy >= 2.1)
            expect_view = True
            assert np.shares_memory(a, b)
        except ValueError:
            expect_view = False
            b = a_copy.reshape(new)
        got = v.reshape(new)
        assert (got is not None) == expect_view
        if got is not None:
            np.testing.assert_array_equal(got.indices(), b)


# --- random differential test against onnxruntime ---------------------------------------------


def _random_chain_model(rng):
    """A random chain of layout ops. Built with onnx.helper because the number, order and
    parameters of the ops are generated, which the static text format cannot express."""
    rank = int(rng.integers(2, 5))
    shape = [int(d) for d in rng.integers(1, 5, size=rank)]
    cur = list(shape)
    nodes, inits = [], []
    prev = "x"
    for k in range(int(rng.integers(2, 6))):
        out = f"v{k}"
        choice = rng.choice(["transpose", "reshape", "slice", "unsqueeze", "squeeze"])
        if choice == "transpose" and len(cur) > 1:
            perm = [int(p) for p in rng.permutation(len(cur))]
            nodes.append(helper.make_node("Transpose", [prev], [out], perm=perm))
            cur = [cur[p] for p in perm]
        elif choice == "reshape":
            n = int(np.prod(cur))
            new = [n] if rng.random() < 0.4 else [int(cur[0]), n // int(cur[0])]
            inits.append(
                helper.make_tensor(f"s{k}", onnx.TensorProto.INT64, [len(new)], new)
            )
            nodes.append(helper.make_node("Reshape", [prev, f"s{k}"], [out]))
            cur = new
        elif choice == "slice":
            ax = int(rng.integers(0, len(cur)))
            for nm, val in (("st", [0]), ("en", [2**62]), ("ax", [ax])):
                inits.append(
                    helper.make_tensor(f"{nm}{k}", onnx.TensorProto.INT64, [1], val)
                )
            nodes.append(
                helper.make_node("Slice", [prev, f"st{k}", f"en{k}", f"ax{k}"], [out])
            )
        elif choice == "unsqueeze":
            ax = int(rng.integers(0, len(cur) + 1))
            inits.append(helper.make_tensor(f"a{k}", onnx.TensorProto.INT64, [1], [ax]))
            nodes.append(helper.make_node("Unsqueeze", [prev, f"a{k}"], [out]))
            cur.insert(ax, 1)
        else:
            ones = [i for i, d in enumerate(cur) if d == 1] if len(cur) > 1 else []
            if not ones:
                continue
            ax = int(rng.choice(ones))
            inits.append(helper.make_tensor(f"a{k}", onnx.TensorProto.INT64, [1], [ax]))
            nodes.append(helper.make_node("Squeeze", [prev, f"a{k}"], [out]))
            cur.pop(ax)
        prev = out
    if not nodes:
        return None, None
    nodes[-1].output[0] = "y"
    g = helper.make_graph(
        nodes,
        "g",
        [helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, cur)],
        initializer=inits,
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8
    return m, shape


@pytest.mark.parametrize("seed", range(5))
def test_random_chains_match_onnxruntime(seed):
    rng = np.random.default_rng(seed)
    replaced = 0
    for _ in range(60):
        m, shape = _random_chain_model(rng)
        if m is None:
            continue
        onnx.checker.check_model(m)
        folded, reports = vl.fold_view_chains_py(m)
        onnx.checker.check_model(folded)
        x = rng.standard_normal(shape).astype(np.float32)
        np.testing.assert_array_equal(_run(m, {"x": x})[0], _run(folded, {"x": x})[0])
        replaced += sum(r.replaced for r in reports)
        assert len(folded.graph.node) <= len(m.graph.node)
    assert replaced > 0


@pytest.mark.parametrize(
    "start,end,step",
    [
        (0, 3, 1),
        (-100, 100, 1),
        (2, -100, -1),
        (-100, -200, -1),
        (5, 0, -2),
        (1, 2**62, 2),
    ],
)
def test_slice_ranges_follow_onnx_clamping(start, end, step):
    dim = 5
    m = _model(
        f"""g (float[{dim},2] x) => (float[M,2] y) {{
          y = Slice(x, st, en, ax, sp)
        }}"""
    )
    m.graph.initializer.extend(
        [
            helper.make_tensor("st", onnx.TensorProto.INT64, [1], [start]),
            helper.make_tensor("en", onnx.TensorProto.INT64, [1], [end]),
            helper.make_tensor("ax", onnx.TensorProto.INT64, [1], [0]),
            helper.make_tensor("sp", onnx.TensorProto.INT64, [1], [step]),
        ]
    )
    x = np.arange(dim * 2, dtype=np.float32).reshape(dim, 2)
    expected = _run(m, {"x": x})[0]
    r = vl._onnx_slice_range(dim, start, end, step)
    np.testing.assert_array_equal(x[list(r)] if len(r) else x[:0], expected)

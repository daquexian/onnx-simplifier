"""``include_subgraph=True`` simplifies the bodies of If, Loop and Scan nodes."""

import collections

import numpy as np
import onnx
import onnx.reference
import pytest
from onnx import numpy_helper, parser

import onnxsim


def _model(body, initializer=(), opset=20, ir_version=9):
    model = parser.parse_model(
        f'<ir_version: {ir_version}, opset_import: ["": {opset}]> {body}'
    )
    model.graph.initializer.extend(initializer)
    onnx.checker.check_model(model)
    return model


def _weight(name, *shape, seed=0):
    values = np.random.default_rng(seed).standard_normal(shape).astype(np.float32)
    return numpy_helper.from_array(values, name)


def _bodies(graph):
    for node in graph.node:
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                yield attr.g
                yield from _bodies(attr.g)


def _ops(graph):
    return collections.Counter(n.op_type for n in graph.node)


def _simplify(model, *feeds, **kwargs):
    """Simplify with bodies, and compare the outputs for each of ``feeds``."""
    simplified, _ = onnxsim.simplify(model, include_subgraph=True, **kwargs)
    onnx.checker.check_model(simplified, full_check=True)
    before = onnx.reference.ReferenceEvaluator(model)
    after = onnx.reference.ReferenceEvaluator(simplified)
    for feed in feeds:
        for a, b in zip(before.run(None, feed), after.run(None, feed)):
            np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)
    again, _ = onnxsim.simplify(simplified, include_subgraph=True, **kwargs)
    assert [_ops(b) for b in _bodies(again.graph)] == [
        _ops(b) for b in _bodies(simplified.graph)
    ]
    return simplified


_X = np.linspace(-1, 1, 12, dtype=np.float32).reshape(3, 4)


def _passes(*counts):
    return [{"x": _X, "r": np.array(r, np.int64)} for r in counts]


_LOOP = """
g (float[3,4] x, int64 r) => (float[3,4] y) {
  t = Constant<value = bool {1}>()
  y = Loop(r, t, x) <body = b (int64 i, bool c, float[3,4] z) => (bool d, float[3,4] w) {
    d = Identity(c)
    WT = Transpose<perm = [1, 0]>(W)
    h = MatMul(z, WT)
    w = Tanh(h)
  }>
}
"""


def test_loop_body_is_only_simplified_on_request():
    model = _model(_LOOP, [_weight("W", 4, 4)])
    simplified, _ = onnxsim.simplify(model)
    (body,) = _bodies(simplified.graph)
    assert _ops(body)["Transpose"] == 1


def test_loop_body_uses_constants_of_the_main_graph():
    simplified = _simplify(_model(_LOOP, [_weight("W", 4, 4)]), *_passes(0, 1, 3))
    (body,) = _bodies(simplified.graph)
    assert _ops(body) == {"Identity": 1, "MatMul": 1, "Tanh": 1}
    # The original weight has no reader left.
    assert "W" not in [t.name for t in simplified.graph.initializer]


def test_shared_weight_stays_in_the_main_graph():
    simplified = _simplify(
        _model(
            """
            g (float[3,4] x, int64 r) => (float[3,4] y) {
              t = Constant<value = bool {1}>()
              u = Loop(r, t, x) <body = b (int64 i, bool c, float[3,4] z) => (bool d, float[3,4] w) {
                d = Identity(c)
                n = Identity(z)
                w = MatMul(n, W)
              }>
              y = Loop(r, t, u) <body = b (int64 i2, bool c2, float[3,4] z2) => (bool d2, float[3,4] w2) {
                d2 = Identity(c2)
                n2 = Identity(z2)
                w2 = MatMul(n2, W)
              }>
            }
            """,
            [_weight("W", 4, 4)],
        ),
        *_passes(0, 2),
    )
    assert [t.name for t in simplified.graph.initializer] == ["W"]
    for body in _bodies(simplified.graph):
        assert not body.initializer
        assert _ops(body) == {"Identity": 1, "MatMul": 1}


def test_input_with_a_default_is_not_a_constant():
    # Before IR 4 every initializer is an input; here the caller may pass W.
    body = _LOOP.replace("int64 r)", "int64 r, float[4,4] W)")
    simplified, _ = onnxsim.simplify(
        _model(body, [_weight("W", 4, 4)]),
        include_subgraph=True,
        mutable_initializer=True,
    )
    (loop_body,) = _bodies(simplified.graph)
    assert _ops(loop_body)["Transpose"] == 1


def test_shape_that_stays_the_same_reaches_the_body():
    # Like an exporter, declare no shape for the carried value. The Reshape is a
    # no-op only if z is known to be [3, 4] in every pass, in both loops.
    def loop(k, source, target):
        return f"""
          {target} = Loop(r, t, {source}) <body = b{k} (int64 i{k}, bool c{k}, float[a,b] z{k}) => (bool d{k}, float[a,b] w{k}) {{
            d{k} = Identity(c{k})
            s{k} = Constant<value = int64[2] {{3, 4}}>()
            v{k} = Reshape(z{k}, s{k})
            w{k} = Tanh(v{k})
          }}>
        """

    model = _model(
        f"""
        g (float[3,4] x, int64 r) => (float[3,4] y) {{
          t = Constant<value = bool {{1}}>()
          {loop(0, "x", "u")}
          {loop(1, "u", "y")}
        }}
        """
    )
    # The text format has no value without a shape.
    for body in _bodies(model.graph):
        body.input[2].type.tensor_type.ClearField("shape")
        body.output[1].type.tensor_type.ClearField("shape")
    simplified = _simplify(model, *_passes(0, 2))
    for body in _bodies(simplified.graph):
        assert _ops(body) == {"Identity": 1, "Tanh": 1}


def test_shape_that_changes_is_not_assumed():
    # z gains a row in each pass, so its first shape must not be baked in.
    model = _model(
        """
        g (float[3,4] x, int64 r) => (float[n,m] y) {
          t = Constant<value = bool {1}>()
          y = Loop(r, t, x) <body = b (int64 i, bool c, float[a,b] z) => (bool d, float[a,b] w) {
            d = Identity(c)
            s = Shape(z)
            f = Cast<to = 1>(s)
            m = ReduceSum<keepdims = 0>(f)
            q = Add(z, m)
            w = Concat<axis = 0>(q, x0)
          }>
        }
        """,
        [_weight("x0", 1, 4)],
    )
    (body,) = _bodies(model.graph)
    body.input[2].type.tensor_type.ClearField("shape")
    body.output[1].type.tensor_type.ClearField("shape")
    simplified = _simplify(model, *_passes(0, 1, 3))
    (body,) = _bodies(simplified.graph)
    assert _ops(body)["Shape"] == 1


def test_if_branches_and_a_nested_body():
    simplified = _simplify(
        _model(
            """
            g (float[3,4] x, bool p, int64 r) => (float[3,4] y) {
              u = Relu(x)
              y = If(p) <
                then_branch = a () => (float[3,4] ya) {
                  t = Constant<value = bool {1}>()
                  ya = Loop(r, t, u) <body = b (int64 i, bool c, float[3,4] z) => (bool d, float[3,4] w) {
                    d = Identity(c)
                    WT = Transpose<perm = [1, 0]>(W)
                    h = MatMul(z, WT)
                    w = Add(h, u)
                  }>
                },
                else_branch = e () => (float[3,4] ye) {
                  WT2 = Transpose<perm = [1, 0]>(W)
                  ye = MatMul(u, WT2)
                }
              >
            }
            """,
            [_weight("W", 4, 4)],
        ),
        *[
            {"x": _X, "p": np.array(p), "r": np.array(2, np.int64)}
            for p in (True, False)
        ],
    )
    bodies = list(_bodies(simplified.graph))
    assert len(bodies) == 3
    assert not any("Transpose" in _ops(b) for b in bodies)


def test_body_may_return_what_it_did_not_compute():
    # Its own input, a captured value and a captured constant.
    simplified = _simplify(
        _model(
            """
            g (float[3,4] x, bool p, int64 r) => (float[3,4] y, float[3,4] v) {
              t = Constant<value = bool {1}>()
              u = Relu(x)
              y = If(p) <
                then_branch = a () => (float[3,4] ya) { ya = Identity(u) },
                else_branch = e () => (float[3,4] ye) { ye = Identity(K) }
              >
              v = Loop(r, t, x) <body = b (int64 i, bool c, float[3,4] z) => (bool c, float[3,4] z) {
                unused = Relu(z)
              }>
            }
            """,
            [_weight("K", 3, 4)],
        ),
        *[
            {"x": _X, "p": np.array(p), "r": np.array(2, np.int64)}
            for p in (True, False)
        ],
    )
    for body in _bodies(simplified.graph):
        own = {o for n in body.node for o in n.output}
        own |= {t.name for t in body.initializer}
        assert {o.name for o in body.output} <= own


def test_scan_body():
    simplified = _simplify(
        _model(
            """
            g (float[3,4] x) => (float[4] s, float[3,4] y) {
              s, y = Scan<num_scan_inputs = 1, body = b (float[4] a, float[4] e) => (float[4] o, float[4] f) {
                k = Add(two, three)
                n = Mul(e, k)
                o = Add(a, n)
                f = Identity(o)
              }>(init, x)
            }
            """,
            [
                _weight("init", 4),
                numpy_helper.from_array(np.float32([2.0]), "two"),
                numpy_helper.from_array(np.float32([3.0]), "three"),
            ],
        ),
        {"x": _X},
    )
    (body,) = _bodies(simplified.graph)
    assert _ops(body)["Add"] == 1


def test_new_names_do_not_clash():
    # Folding the Transpose makes a new weight in each branch and in the main
    # graph. Names must stay unique, also where one graph can see another.
    simplified = _simplify(
        _model(
            """
            g (float[3,4] x, bool p) => (float[3,4] y) {
              M = Transpose<perm = [1, 0]>(W)
              u = MatMul(x, M)
              y = If(p) <
                then_branch = a () => (float[3,4] ya) {
                  A = Transpose<perm = [1, 0]>(V)
                  ya = MatMul(u, A)
                },
                else_branch = e () => (float[3,4] ye) {
                  B = Transpose<perm = [1, 0]>(U)
                  ye = MatMul(u, B)
                }
              >
            }
            """,
            [_weight(n, 4, 4, seed=k) for k, n in enumerate("WVU")],
        ),
        {"x": _X, "p": np.array(True)},
        {"x": _X, "p": np.array(False)},
    )
    names = [
        name
        for graph in [simplified.graph, *_bodies(simplified.graph)]
        for name in [t.name for t in graph.initializer]
        + [o for n in graph.node for o in n.output]
    ]
    assert len(names) == len(set(names))


def test_command_line(tmp_path, monkeypatch, capsys):
    source, target = tmp_path / "in.onnx", tmp_path / "out.onnx"
    onnx.save(_model(_LOOP, [_weight("W", 4, 4)]), source)
    monkeypatch.setattr(
        "sys.argv", ["onnxsim", str(source), str(target), "--include-subgraph"]
    )
    onnxsim.main()
    (body,) = _bodies(onnx.load(target).graph)
    assert _ops(body)["Transpose"] == 0
    assert "not supported" not in capsys.readouterr().out


@pytest.mark.parametrize("weight", ["W", "W2"])
def test_certify_looks_at_what_a_body_reads(weight):
    # The body is the same text in both models, but it reads another M.
    pytest.importorskip("z3")
    from onnxsim import certify

    def model(name):
        return _model(
            _LOOP.replace("t = Con", f"M = Relu({name}) t = Con").replace(
                "Transpose<perm = [1, 0]>(W)", "Transpose<perm = [1, 0]>(M)"
            ),
            [_weight("W", 4, 4), _weight("W2", 4, 4, seed=1)],
        )

    report = certify.certify(model("W"), model(weight))
    assert report.ok == (weight == "W")

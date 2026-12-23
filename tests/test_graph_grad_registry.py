"""Tests for onnxsim.graph_grad's custom-gradient registry --
:func:`onnxsim.graph_grad.register_gradient`/:func:`unregister_gradient`/
:func:`custom_gradient`/:func:`supported_ops` -- the seam that lets a caller
teach :func:`onnxsim.graph_grad.build_backward` a rule for an op none of the
builtin ``_RULES`` cover, the same relationship
:func:`torch.autograd.Function.backward` (or ``torch.library.register_autograd``)
has to a custom torch op. See ``graph_grad.py``'s own "Extending the
boundary" section for the full design writeup.

Reuses ``test_graph_grad.py``'s ``_model``/``_check``/``_away_from_zero``
rather than duplicating them -- the same cross-test-module import
``test_autoround_step_graph.py`` already establishes for this repo -- because
``_check`` already does exactly what the end-to-end test below needs: build
the backward with :func:`onnxsim.graph_grad.build_backward`'s *default*
``rules=None`` (so it genuinely exercises the registry, not a hand-built
override table) and compare against an independent finite difference.

Every test that registers something uses :func:`onnxsim.graph_grad.custom_gradient`
(the scoped form) rather than a bare ``register_gradient`` left un-cleaned-up
-- the registry is process-global, so a leaked registration would silently
change what every *other* test file sees, including
``tests/test_qat_parity.py``'s pin of ``sorted(graph_grad.SUPPORTED_OPS)``
against ``qat_parity_fixtures.txt``.
"""

from __future__ import annotations

import onnx
import pytest
from test_graph_grad import _away_from_zero, _check, _model

from onnxsim import graph_grad, qat_graph


def _grad_softsign(ctx, node, g):
    """``Y = X / (1 + |X|)`` => ``dX = g * (1 - |Y|)^2``, from the forward's
    own output and operators a gradient graph may use (``|Y|`` as
    ``sqrt(Y * Y)``): the rule the end-to-end check registers, between a
    builtin op before it and one after."""
    y = node.output[0]
    size = ctx.b.op("Sqrt", [ctx.b.mul(y, y)])
    rest = ctx.b.op("Sub", [ctx.b.const(1.0), size])
    return [ctx.b.mul(g, ctx.b.mul(rest, rest))]


def _grad_sin(ctx, node, g):
    """``Y = Sin(X)`` => ``dX = g * cos(X)``, via a raw ``Cos`` node --
    :class:`onnxsim.qat_graph.GraphBuilder`'s convenience wrappers don't
    include ``Cos``, so this is also the test coverage for registering a
    rule that reaches past them into ``ctx.b.op`` directly."""
    (x,) = node.input
    cos_x = ctx.b.op("Cos", [x])
    return [ctx.b.mul(g, cos_x)]


def test_register_gradient_makes_an_op_differentiable_end_to_end():
    """Once registered, the same block trains -- checked the same way every
    builtin rule is, against an independent finite difference -- through
    :func:`onnxsim.graph_grad.build_backward`'s ordinary, default
    ``rules=None`` path, not a hand-built override table."""
    model = _model(
        """
        g (float[3,4] A, float[4] B) => (float[3,4] Y) {
          U = Add(A, B)
          S = Softsign(U)
          Y = Tanh(S)
        }
        """
    )
    with graph_grad.custom_gradient("Softsign", _grad_softsign):
        assert "Softsign" in graph_grad.supported_ops()
        # Away from zero, where Softsign has a kink in its second derivative.
        _check(model, overrides={"A": _away_from_zero})
    assert "Softsign" not in graph_grad.supported_ops()


def test_register_gradient_works_as_a_decorator():
    """The decorator form (``rule=None`` triggers it) registers the function
    it wraps and returns it unchanged, so it remains callable directly --
    checked here against the same numeric contract every rule has: one
    gradient per ``node.input``."""

    @graph_grad.register_gradient("Sin")
    def _rule(ctx, node, g):
        return _grad_sin(ctx, node, g)

    try:
        assert "Sin" in graph_grad.supported_ops()
        b = qat_graph.GraphBuilder()
        model = _model(
            """
            g (float[2] A) => (float[2] Y) {
              Y = Sin(A)
            }
            """
        )
        grads = graph_grad.build_backward(
            b, list(model.graph.node), {"A": [2], "Y": [2]}, {"Y": "dY"}, ["A"]
        )
        assert "A" in grads
    finally:
        graph_grad.unregister_gradient("Sin")


def test_register_gradient_refuses_to_silently_replace_a_builtin_rule():
    """Registering over an op :data:`onnxsim.graph_grad.SUPPORTED_OPS`
    already covers is refused unless ``override=True`` is explicit -- the
    same "a collision is refused, not resolved by whichever registration ran
    last" stance :class:`onnxsim.graph_grad.UnsupportedOpError` itself takes."""
    assert "Relu" in graph_grad.SUPPORTED_OPS
    with pytest.raises(ValueError, match="override=True"):
        graph_grad.register_gradient("Relu", _grad_sin)
    # The refused call must not have registered anything.
    assert "Relu" not in graph_grad._CUSTOM_RULES


def test_register_gradient_override_replaces_a_builtin_rule_for_python_callers():
    """``override=True`` is honored -- the escape hatch exists, it just is
    not the default. Scoped with :func:`onnxsim.graph_grad.custom_gradient`
    so the override does not survive past this test."""
    calls = []

    def _spy_relu(ctx, node, g):
        calls.append(node.output[0])
        positive = ctx.b.op(
            "Cast",
            [ctx.b.op("Greater", [node.input[0], ctx.b.const(0.0)])],
            to=onnx.TensorProto.FLOAT,
        )
        return [ctx.b.mul(g, positive)]

    model = _model(
        """
        g (float[3] A) => (float[3] Y) {
          Y = Relu(A)
        }
        """
    )
    with graph_grad.custom_gradient("Relu", _spy_relu, override=True):
        b = qat_graph.GraphBuilder()
        graph_grad.build_backward(
            b, list(model.graph.node), {"A": [3], "Y": [3]}, {"Y": "dY"}, ["A"]
        )
    assert calls == ["Y"]
    # Only the process-global custom registry was touched, and
    # custom_gradient already cleaned that up.
    assert "Relu" not in graph_grad._CUSTOM_RULES


def test_register_gradient_refuses_to_silently_replace_a_custom_rule():
    """The same refusal applies to a second registration of an op a caller
    already registered themselves -- not just to a builtin one."""
    with graph_grad.custom_gradient("Sin", _grad_sin):
        with pytest.raises(ValueError, match="override=True"):
            graph_grad.register_gradient("Sin", _grad_sin)
        # override=True on a *custom* collision also works.
        graph_grad.register_gradient("Sin", _grad_sin, override=True)
    assert "Sin" not in graph_grad.supported_ops()


def test_unregister_gradient_raises_for_an_op_never_registered():
    """Builtin rules were never in the custom registry to begin with, so
    there is nothing for :func:`onnxsim.graph_grad.unregister_gradient` to
    remove for one -- same for any op nobody registered at all."""
    with pytest.raises(KeyError):
        graph_grad.unregister_gradient("Relu")
    with pytest.raises(KeyError):
        graph_grad.unregister_gradient("NotARealOpEitherWay")


def test_supported_ops_stays_builtin_only_while_the_effective_set_grows():
    """:data:`onnxsim.graph_grad.SUPPORTED_OPS` is what
    ``tests/test_qat_parity.py`` pins against ``qat_parity_fixtures.txt`` --
    it must never move just because some other test registered something, or
    that pin would become test-order-dependent. :func:`onnxsim.graph_grad.supported_ops`
    is the one that reflects registrations -- and, permanently, whatever is
    in :data:`onnxsim.graph_grad._MULTI_OUTPUT_RULES` (``Split`` today),
    which is why the "effective set" baseline below is `supported_ops()`
    itself rather than the builtin-only constant."""
    constant = graph_grad.SUPPORTED_OPS
    before = graph_grad.supported_ops()
    with graph_grad.custom_gradient("Sin", _grad_sin):
        assert graph_grad.SUPPORTED_OPS is constant
        assert "Sin" not in graph_grad.SUPPORTED_OPS
        assert "Sin" in graph_grad.supported_ops()
        assert graph_grad.supported_ops() == before | {"Sin"}
    assert graph_grad.SUPPORTED_OPS is constant
    assert graph_grad.supported_ops() == before


def test_custom_gradient_cleans_up_even_when_the_body_raises():
    """The scoped form's whole point: a failure inside the ``with`` block
    must not leave the registration behind for later tests."""
    with pytest.raises(RuntimeError, match="boom"):
        with graph_grad.custom_gradient("Sin", _grad_sin):
            assert "Sin" in graph_grad.supported_ops()
            raise RuntimeError("boom")
    assert "Sin" not in graph_grad.supported_ops()


def test_a_rules_argument_adds_rules_for_one_call_only():
    """``build_backward(..., rules=...)`` gives ops a rule for that call
    without touching the registry: the slice is cut at them, like at a
    registered one."""
    model = _model(
        """
        g (float[2] A) => (float[2] Y) {
          S = Sin(A)
          Y = Tanh(S)
        }
        """
    )
    shapes = {"A": [2], "S": [2], "Y": [2]}
    b = qat_graph.GraphBuilder()
    with pytest.raises(graph_grad.UnsupportedOpError, match="Sin"):
        graph_grad.build_backward(b, list(model.graph.node), shapes, {"Y": "dY"}, ["A"])
    grads = graph_grad.build_backward(
        qat_graph.GraphBuilder(),
        list(model.graph.node),
        shapes,
        {"Y": "dY"},
        ["A"],
        rules={"Sin": _grad_sin},
    )
    assert "A" in grads
    assert "Sin" not in graph_grad.supported_ops()

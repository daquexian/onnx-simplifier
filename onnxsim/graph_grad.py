"""Reverse-mode differentiation of a slice of an ONNX graph, as ONNX nodes.

:func:`build_backward` appends to a :class:`onnxsim.qat_graph.GraphBuilder`
the nodes that compute the gradient of a forward slice, so that a training
step is one graph: forward, gradient and update. Nothing here runs a model.

The gradient is not written in this module. It is emitted by the
machine-checked ``backward`` of nfcxx's ``lean/Autograd``, compiled into the
library this package ships; :mod:`onnxsim.proved_grad` is the bridge to it,
and ``docs/proved-grad.md`` says what is proved and what is not. This module
is the interface: :func:`build_backward`, the op types it covers
(:data:`SUPPORTED_OPS`), the operators a gradient graph may use
(:data:`BACKWARD_OPS`), and the registry for a rule of the caller's own
(:func:`register_gradient`), which the slice is cut at.

There used to be a hand-written rule per op here, some 3000 lines, with a
C++ port held to them byte for byte. Both are gone; ``graph_grad.cpp`` is a
client of the same library.
"""

from __future__ import annotations

import contextlib
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import onnx

from onnxsim import qat_graph

# The complete set of operators a gradient graph may contain; onnxsim.proved_grad
# writes everything the library answers with these. This machinery exists so
# training can run on WebGPU and NPU execution providers, and a backward graph
# that reached for a convenient op no such provider implements would be
# numerically perfect and practically useless. Everything here is plain
# arithmetic, a comparison, a reduction or a reshape. Deliberately absent:
# ``Where`` and boolean logic (a mask is a float 0/1 from
# ``Cast(Greater(...))``, multiplied in), ``Expand`` (a broadcast is a multiply
# by ones), ``Shape`` (a size only known at run time is read off a tensor that
# has it), and anything resembling control flow. ``Slice``, ``Pad`` and
# ``Concat`` are used along an axis whose size is only known at run time;
# along any other axis an index table does (qat_graph.py says why they pass).
BACKWARD_OPS = frozenset(
    {
        "Add",
        "Cast",
        "Concat",
        "Div",
        "Exp",
        "Gather",
        "Greater",
        "Identity",
        "Less",
        "MatMul",
        "Mul",
        "Neg",
        "Pad",
        "ReduceMean",
        "ReduceSum",
        "Reshape",
        "Slice",
        "Sqrt",
        "Sub",
        "Transpose",
    }
)


class UnsupportedOpError(ValueError):
    """Raised for a node whose op type has no VJP rule.

    Also raised for a node whose op type *is* covered but whose particular
    configuration is not (a 1-D ``MatMul`` operand, a ``Reduce*`` whose
    reduced axes cannot be recovered from the shapes alone). The distinction
    does not matter to a caller: either way this module refuses to
    differentiate that node, and the caller must exclude it from the slice --
    which is the point. Guessing would produce a gradient that is quietly
    wrong.
    """


#: Genuine control-flow ops -- never differentiated, and never will be:
#: differentiating one for real means routing gradient through whichever
#: branch/iteration actually ran, which this module's single-pass, no-tape
#: design has no mechanism for. Named here only so the refusal these raise
#: (below) can add one extra sentence: a caller hitting this is often not
#: looking at genuine runtime branching at all but an ``If`` a tracer (e.g.
#: PyTorch's) inserted for something statically resolvable (a shape-derived
#: condition, an export-time flag), which
#: ``onnxsim.onnx_simplifier.simplify()`` already eliminates on its own --
#: see the ``eliminate_if_with_const_cond`` pass, part of onnxsim's default
#: pass set specifically for this ("works well especially when used
#: together with constant folding" is that pass's own docstring). Simplify
#: first and this module never sees the node at all, rather than needing
#: to differentiate it.
_CONTROL_FLOW_OPS = frozenset({"If", "Loop", "Scan"})


def _attr(node: onnx.NodeProto, name: str, default: Any) -> Any:
    """One of ``node``'s attributes by name, or ``default``.

    Typed loosely on purpose: an ONNX attribute is an int, a float or a list
    of ints depending on which one it is, and every caller below knows which
    it asked for.
    """
    for attribute in node.attribute:
        if attribute.name == name:
            return onnx.helper.get_attribute_value(attribute)
    return default


class _Backward:
    """Build-time state shared by the rules: the builder they append to, and
    the static shape of every tensor in the slice.

    Shapes are needed at build time, not run time, because the two things a
    correct VJP cannot do without -- undoing a broadcast, and undoing a
    reduction -- are both shape arithmetic. Requiring them up front is also
    why this module never emits ``Shape``/``Gather`` plumbing, which is the
    part of a generic autodiff implementation that accelerator backends
    handle worst.

    A dimension may be a plain ``int`` (its static size) or a ``str`` (an
    ONNX ``dim_param`` -- a size only known at ``Run()`` time, e.g. a batch
    axis). A rule is free to use a ``str`` entry exactly like an ``int`` one
    everywhere the shape arithmetic in this module is genuinely structural
    (a rank, a position, an equality check -- broadcasting a `[3]` onto a
    `["batch", 3]` still means "prepend one axis and sum it away on the way
    back", whatever that axis's own size turns out to be); it will misbehave
    -- an exception from a failed ``int()``/arithmetic conversion, not a
    silently wrong gradient -- the moment a rule tries to do real arithmetic
    with it (computing a reduction's ``1/N``, say), which is exactly the
    signal that particular rule does not (yet) support a dynamic dimension
    there. Every builtin rule this repo actually differentiates a dynamic
    batch axis through today keeps to the structural half; see
    ``tools/onnx-finetune/scripts/generate_distillation_step_graph.py``'s own
    "Dynamic batch size" docstring section for the one rule (``ReduceMean``)
    whose current implementation does not, and how that caller works around
    it rather than needing this module changed further.
    """

    def __init__(
        self, b: qat_graph.GraphBuilder, shapes: Dict[str, Sequence[Union[int, str]]]
    ) -> None:
        self.b = b
        self.shapes = shapes
        # Forward constant operands are fixed during backward construction;
        # preserve first-match behavior if a malformed graph repeats a name.
        self._initializers: Dict[str, onnx.TensorProto] = {}
        for tensor in b.initializer:
            self._initializers.setdefault(tensor.name, tensor)
        # The "value" tensor of each Constant node of the forward graph, filled by build_backward.
        self._constants: Dict[str, onnx.TensorProto] = {}
        # Shape metadata is fixed for one build_backward call; normalize on first use.
        self._shape_cache: Dict[str, Tuple[Union[int, str], ...]] = {}

    def add_constants(self, nodes: Sequence[onnx.NodeProto]) -> None:
        """Record the value of every Constant node; the first Constant of a name wins, as the first initializer does."""
        for node in nodes:
            if node.op_type != "Constant" or not node.output:
                continue
            for attr in node.attribute:
                if attr.name == "value" and attr.type == onnx.AttributeProto.TENSOR:
                    self._constants.setdefault(node.output[0], attr.t)
                    break

    def constant(self, name: str) -> Optional[onnx.TensorProto]:
        """The tensor a shape, axes, pads or index operand names: an initializer, or the value of a Constant node."""
        tensor = self._initializers.get(name)
        return tensor if tensor is not None else self._constants.get(name)

    def shape(self, name: str) -> Tuple[Union[int, str], ...]:
        cached = self._shape_cache.get(name)
        if cached is not None:
            return cached
        if name not in self.shapes:
            raise ValueError(
                f"no static shape given for tensor {name!r}; build_backward needs "
                "the shape of every value the slice touches"
            )
        shape = tuple(d if isinstance(d, str) else int(d) for d in self.shapes[name])
        self._shape_cache[name] = shape
        return shape

    def int64_const(self, values: Sequence[Union[int, str]], hint: str = "i") -> str:
        """An int64 initializer, for the ``axes``/``shape`` inputs that
        ``ReduceSum`` and ``Reshape`` take as tensors from opset 13 on.

        ``GraphBuilder.const`` is float32-only, which is right for everything
        it was written for; these two are the exceptions. ``values`` accepts
        a dynamic (``str``) entry only in the type-checking sense -- an
        actual int64 constant cannot hold one, so ``np.asarray(..., dtype=
        np.int64)`` below fails with its own clear ``ValueError`` if one
        slips through, the same "misbehave via a failed conversion" contract
        class ``_Backward``'s own docstring describes.
        """
        array = np.asarray(values, dtype=np.int64)
        name = self.b.name(hint)
        self.b.initializer.append(onnx.numpy_helper.from_array(array, name))
        return name

    def reduce_to(
        self,
        grad: str,
        grad_shape: Sequence[Union[int, str]],
        target_shape: Sequence[Union[int, str]],
    ) -> str:
        """Sums ``grad`` back down to ``target_shape``, undoing a numpy-style
        broadcast.

        A binary op broadcasts a ``[3]`` operand against a ``[4, 3]`` one by
        replicating it four times; each replica gets its own gradient, and the
        gradient of the original is their sum. Leading axes the operand did
        not have at all are summed away entirely; axes it had as size 1 are
        summed with ``keepdims`` and then reshaped back, since ONNX's
        ``ReduceSum`` cannot drop *some* axes and keep others as size 1 in one
        node.

        A dynamic (``str``) entry in ``grad_shape`` is only ever handled
        structurally: it can only appear among the *leading* axes summed away
        unconditionally (``axes = list(range(offset))`` below), since the
        loop that follows compares ``target_shape``'s own entries -- which,
        for every rule in this module, describe a plain weight and so never
        contain one themselves -- never a dynamic entry against a static one.
        A dynamic entry in ``target_shape`` (this module has no rule that
        produces one) would still raise below the same way an unexpected
        mismatched *static* one does, via the ``dim == actual`` comparison
        simply never matching.
        """
        grad_shape = tuple(d if isinstance(d, str) else int(d) for d in grad_shape)
        target_shape = tuple(d if isinstance(d, str) else int(d) for d in target_shape)
        if grad_shape == target_shape:
            return grad

        offset = len(grad_shape) - len(target_shape)
        if offset < 0:
            raise ValueError(
                f"cannot reduce a gradient of shape {grad_shape} to {target_shape}: "
                "the gradient has fewer dimensions than the tensor it belongs to"
            )
        axes = list(range(offset))
        for i, dim in enumerate(target_shape):
            actual = grad_shape[offset + i]
            if dim == actual:
                continue
            if dim == 1:
                axes.append(offset + i)
            else:
                raise ValueError(
                    f"gradient shape {grad_shape} is not a broadcast of {target_shape}"
                )

        out = grad
        if axes:
            out = self.b.op(
                "ReduceSum",
                [out, self.int64_const(axes, "axes")],
                "unbcast",
                keepdims=1,
            )
        axes_set = set(axes)
        summed = tuple(1 if i in axes_set else d for i, d in enumerate(grad_shape))
        if summed != target_shape:
            out = self.b.op(
                "Reshape", [out, self.int64_const(target_shape, "shape")], "unbcast"
            )
        return out

    def transpose_last_two(self, name: str, shape: Sequence[Union[int, str]]) -> str:
        """``name`` with its last two axes swapped -- what a MatMul's own VJP
        needs, and what a bare ``Transpose`` (which reverses *all* axes) would
        get wrong for a batched operand."""
        rank = len(shape)
        perm = list(range(rank - 2)) + [rank - 1, rank - 2]
        return self.b.transpose(name, perm)

    def mask_greater(self, x: str, bound: str) -> str:
        """``(x > bound)`` as a float32 0/1 tensor, with ``bound`` a tensor
        name rather than ``GraphBuilder.greater_mask``'s python float."""
        gt = self.b.op("Greater", [x, bound])
        return self.b.op("Cast", [gt], to=onnx.TensorProto.FLOAT)

    def mask_less(self, x: str, bound: str) -> str:
        """``(x < bound)`` as a float32 0/1 tensor."""
        lt = self.b.op("Less", [x, bound])
        return self.b.op("Cast", [lt], to=onnx.TensorProto.FLOAT)


# A rule takes the build context, the forward node, and the name of the
# gradient flowing into that node's single output; it appends nodes and
# returns one gradient name per node input (``None`` where an input takes no
# gradient -- a ``Reshape``'s shape operand, a ``Clip``'s bounds).
Rule = Callable[[_Backward, onnx.NodeProto, str], List[Optional[str]]]

# A multi-output rule takes one gradient *per node output* instead of one --
# ``None`` in the same position where nothing downstream needs that output --
# and otherwise returns exactly what :data:`Rule` does. Kept for callers that
# name the type; a registered rule is for a node with one output.
MultiOutputRule = Callable[
    [_Backward, onnx.NodeProto, List[Optional[str]]], List[Optional[str]]
]


#: The op types :func:`build_backward` differentiates by itself, that is, the
#: ones the proved implementation has a rule for (docs/proved-grad.md). An op
#: with a rule registered through :func:`register_gradient` is in
#: :func:`supported_ops`, not here.
SUPPORTED_OPS = frozenset(
    {
        "Abs",
        "Add",
        "AveragePool",
        "BatchNormalization",
        "Cast",
        "Clip",
        "Concat",
        "Conv",
        "DepthToSpace",
        "DequantizeLinear",
        "Div",
        "Dropout",
        "Elu",
        "Erf",
        "Exp",
        "Expand",
        "Flatten",
        "Gather",
        "Gemm",
        "GlobalAveragePool",
        "Identity",
        "InstanceNormalization",
        "IsNaN",
        "LayerNormalization",
        "LeakyRelu",
        "Log",
        "LogSoftmax",
        "MatMul",
        "Max",
        "MaxPool",
        "Min",
        "Mul",
        "Neg",
        "PRelu",
        "Pad",
        "QuantizeLinear",
        "Reciprocal",
        "ReduceMax",
        "ReduceMean",
        "ReduceMin",
        "ReduceSum",
        "Relu",
        "Reshape",
        "Sigmoid",
        "Slice",
        "Softmax",
        "Softplus",
        "Split",
        "Sqrt",
        "Squeeze",
        "Sub",
        "Tanh",
        "Transpose",
        "Unsqueeze",
        "Where",
    }
)

#: Custom gradient rules registered via :func:`register_gradient`, kept in a
#: table separate from the builtin op types of :data:`SUPPORTED_OPS`. Process-global
#: -- see :func:`register_gradient`'s docstring for the test-isolation
#: implications, and :func:`custom_gradient` for a scoped alternative.
_CUSTOM_RULES: Dict[str, Rule] = {}


def supported_ops() -> frozenset:
    """:data:`SUPPORTED_OPS` together with every op type that currently has a
    rule registered through :func:`register_gradient`: what
    :func:`build_backward` can differentiate right now."""
    return SUPPORTED_OPS | frozenset(_CUSTOM_RULES)


def register_gradient(
    op_type: str, rule: Optional[Rule] = None, *, override: bool = False
):
    """Registers ``rule`` as the gradient for ``op_type``, usable by every
    caller of :func:`build_backward` that leaves its ``rules`` argument at
    the default ``None`` -- which includes every public onnxsim entry point
    that differentiates a block (:func:`onnxsim.apply_qat`,
    :func:`onnxsim.apply_qat_all_blocks`, :func:`onnxsim.train_lora`, and
    everything built on :func:`onnxsim.qat._refuse_unsupported`'s block-scope
    check, which now tests against :func:`supported_ops` rather than the
    builtin-only :data:`SUPPORTED_OPS`). The relationship to the caller is
    the same one :func:`torch.autograd.Function.backward` has to a custom
    torch op: write the vector-Jacobian product once, register it, and every
    later differentiation of that op type uses it with no further plumbing.

    Works as a decorator::

        @graph_grad.register_gradient("MyCustomOp")
        def _grad_my_custom_op(ctx, node, g):
            ...
            return [dx, dy]  # one entry per node.input, None where there is
                              # no gradient for that input (Reshape's shape
                              # operand is the builtin example)

    or as a direct call: ``graph_grad.register_gradient("MyCustomOp", rule)``.

    ``rule`` must match :data:`Rule`'s signature -- ``(ctx, node, g) ->
    List[Optional[str]]``, the contract of :data:`Rule`; see ``tests/test_graph_grad_registry.py`` for the
    shape of ``ctx`` (a :class:`_Backward`, offering ``ctx.b`` -- the
    :class:`onnxsim.qat_graph.GraphBuilder` to append new nodes to -- plus
    ``ctx.shape``/``ctx.reduce_to``/``ctx.int64_const`` and friends).
    :func:`build_backward` asserts the returned list is the same length as
    ``node.input``; nothing here can check that in advance since it would
    mean calling the rule speculatively.

    Refuses to silently replace an existing rule -- builtin or a previously
    registered custom one -- unless ``override=True``, the same "a surprising
    collision is refused, not resolved by whichever registration happened to
    run last" stance :class:`UnsupportedOpError` itself takes toward an
    unrecognized op. Overriding a *builtin* op's rule changes differentiation
    for Python callers only: it has no effect on the C++/WASM path (the
    browser QAT/LoRA panels), whose step graphs come from ``qat_entry.cpp``'s
    own hardcoded, unregistrable rule table -- so a block containing that op
    type will train differently in the browser than it does here, a real and
    easy-to-miss divergence worth thinking twice about before reaching for
    ``override=True`` on anything already in :data:`SUPPORTED_OPS`.

    Global and *not* automatically cleaned up -- a test that registers a rule
    and does not call :func:`unregister_gradient` (or use
    :func:`custom_gradient` instead) leaves it registered for every test that
    runs afterward in the same process. Prefer :func:`custom_gradient` for
    anything scoped to one test or one call.

    :raises ValueError: if ``op_type`` already has a rule (builtin or
            custom) and ``override`` is not set.
    """

    def _register(fn: Rule) -> Rule:
        if not override:
            if op_type in SUPPORTED_OPS:
                raise ValueError(
                    f"{op_type!r} already has a builtin gradient rule; pass "
                    "override=True to replace it (the builtin one is "
                    "machine-checked, a replacement is the caller's own)"
                )
            if op_type in _CUSTOM_RULES:
                raise ValueError(
                    f"{op_type!r} already has a custom gradient rule "
                    "registered; pass override=True to replace it, or call "
                    "unregister_gradient(op_type) first"
                )
        _CUSTOM_RULES[op_type] = fn
        return fn

    return _register if rule is None else _register(rule)


def unregister_gradient(op_type: str) -> None:
    """Removes a rule :func:`register_gradient` registered for ``op_type``.
    Builtin op types (:data:`SUPPORTED_OPS`) are never affected -- there is nothing to
    unregister for an op :func:`register_gradient` was never used on.

    :raises KeyError: if no custom rule is currently registered for
            ``op_type``.
    """
    if op_type not in _CUSTOM_RULES:
        raise KeyError(f"no custom gradient rule is registered for {op_type!r}")
    del _CUSTOM_RULES[op_type]


@contextlib.contextmanager
def custom_gradient(
    op_type: str, rule: Rule, *, override: bool = False
) -> Iterator[None]:
    """Scoped form of :func:`register_gradient`: registers ``rule`` for
    ``op_type`` on entry and unregisters it on exit (success or exception
    alike), so a test or a one-off call cannot leak a registration into
    whatever else shares this process -- the leak risk :func:`register_gradient`'s
    own docstring warns about. ::

        with graph_grad.custom_gradient("MyCustomOp", my_rule):
            tuned = onnxsim.apply_qat(float_model, quant_model, ...)
    """
    register_gradient(op_type, rule, override=override)
    try:
        yield
    finally:
        unregister_gradient(op_type)


def build_backward(
    b: qat_graph.GraphBuilder,
    nodes: Sequence[onnx.NodeProto],
    shapes: Dict[str, Sequence[Union[int, str]]],
    grad_outputs: Dict[str, str],
    targets: Sequence[str],
    rules: Optional[Dict[str, Rule]] = None,
    assumptions: Optional[List[Tuple[str, str]]] = None,
) -> Dict[str, str]:
    """Appends the reverse-mode gradient of ``nodes`` to ``b`` and returns
    where each target's gradient landed.

    The forward slice is differentiated by walking it backwards: each node's
    rule turns the gradient of its output into gradients of its inputs, and a
    tensor read by several nodes collects the sum of their contributions
    (which is the chain rule for a value used more than once -- a residual
    connection's own input being the case that matters here).

    Nothing is added to the forward graph, and no forward node is modified:
    the rules read the forward tensors by name, including node *outputs*
    where reusing them is cheaper than recomputing (``Sigmoid``, ``Tanh``,
    ``Exp``, ``Sqrt``, ``Softmax``). So the caller must place these nodes
    after the forward ones in the same graph, and keep the forward
    intermediates available -- which for a step graph they always are, since
    it is one graph evaluated once.

    :param b: the builder to append gradient nodes to. Passing the same
            builder the forward was built with is the normal case; the point
            is that the result composes with
            :func:`onnxsim.qat_graph.adam_update` and
            :func:`onnxsim.qat_graph.make_step_graph`.
    :param nodes: the forward nodes to differentiate, topologically ordered
            (the order they appear in a valid ONNX graph). Nodes outside the
            slice -- everything upstream of its inputs, everything downstream
            of where ``grad_outputs`` starts -- must not be included.
    :param shapes: the static shape of every tensor the slice touches, its
            inputs and outputs included. ``onnx.shape_inference.infer_shapes``
            on the forward model is the usual source.
    :param grad_outputs: ``{forward tensor name: tensor holding dL/d(that
            tensor)}``, the seed of the backward pass -- typically the single
            output of the block, with the gradient of the reconstruction loss
            against it. Seeding an *intermediate* tensor is allowed and adds
            to whatever the slice itself contributes to it, which is what an
            auxiliary loss on an intermediate activation means.
    :param targets: the tensors to return gradients for -- the parameters
            being trained, and any activation whose gradient the caller wants
            to propagate further.
    :returns: ``{target name: the tensor holding its gradient}``. A returned
            name may be one of ``grad_outputs``' own values when the path is
            a pure alias (a lone ``Identity``), so it is not guaranteed to be
            produced by a node in ``b``.
    :raises UnsupportedOpError: for a node this module will not
            differentiate. It is raised for *every* node in the slice with an
            unknown op type, including one no gradient reaches, so a caller
            learns the slice is out of scope from the shape of the graph
            rather than from whether a particular seed happened to reach it.
    :raises ValueError: if a target is not reachable from ``grad_outputs``
            through ``nodes`` (a disconnected target almost always means the
            slice or the target list is wrong, and a zero gradient would hide
            it), or if a shape is missing from ``shapes``.
    :param rules: rules of the caller's for this call only, by op type, on
            top of those registered with :func:`register_gradient` (and
            before them for the same op type). The slice is cut at the nodes
            that have one; see :func:`onnxsim.proved_grad.build_backward_with_rules`.
    :param assumptions: a list to allow sizes that must agree and are not
            known to (two symbolic dimensions with different names, a symbol
            and a number, dimensions without a name) to be taken as equal;
            each pair so assumed is appended to it. Without it such a slice
            is refused. See :func:`onnxsim.proved_grad.build_backward_proved`.
    """
    from onnxsim import proved_grad

    custom = dict(rules) if rules else {}
    for node in nodes:
        if node.op_type in _CUSTOM_RULES and node.op_type not in custom:
            custom[node.op_type] = _CUSTOM_RULES[node.op_type]
    custom = {
        op_type: rule
        for op_type, rule in custom.items()
        if any(node.op_type == op_type for node in nodes)
    }
    if not custom:
        return proved_grad.build_backward_proved(
            b, nodes, shapes, grad_outputs, targets, assumptions=assumptions
        )
    ctx = _Backward(b, shapes)
    ctx.add_constants(nodes)
    return proved_grad.build_backward_with_rules(
        b, nodes, shapes, grad_outputs, targets, custom, ctx, assumptions=assumptions
    )

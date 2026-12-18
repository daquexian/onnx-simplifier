"""Run a single-sample ONNX graph over any batch size with batch-1 peak memory.

A graph exported at batch 1 has the batch size baked in (it rejects any other
batch), and re-exporting at batch ``B`` multiplies the live activations by
roughly ``B``: for DeFormer-S that is ~2.3 GB per extra sample, so a modest
batch exhausts memory long before the model itself is large.

:func:`wrap_in_batch_loop` turns such a graph into one whose batch dimension is
dynamic by wrapping it in an ONNX ``Loop``: iteration ``i`` slices sample ``i``
off every input, runs the *whole original graph* on it, and appends the result
to a scan output. A runtime executes the iterations one after another and frees
each iteration's intermediates, so peak memory is that of one sample (plus the
output buffer), whatever the batch size.

Assumptions: every graph input and output carries the batch on axis 0, and the
original graph was exported with batch size 1 (the slices keep a size-1 leading
axis, so the body sees exactly the shapes it was built for).
"""

from typing import Dict, Optional, Sequence

_SLICE_SUFFIX = "__batch_slice"
_BODY_SUFFIX = "__batch_body"
_SCAN_SUFFIX = "__batch_scan"


def _rename(nodes, mapping: Dict[str, str]) -> None:
    """Rename value names in ``nodes`` (inputs and outputs, recursing into
    subgraph attributes such as ``If`` / ``Loop`` bodies)."""
    for node in nodes:
        for i, name in enumerate(node.input):
            if name in mapping:
                node.input[i] = mapping[name]
        for i, name in enumerate(node.output):
            if name in mapping:
                node.output[i] = mapping[name]
        for attr in node.attribute:
            graphs = list(attr.graphs)
            if attr.HasField("g"):
                graphs.append(attr.g)
            for sub in graphs:
                _rename(sub.node, mapping)
                for vi in list(sub.output):
                    if vi.name in mapping:
                        vi.name = mapping[vi.name]


def wrap_in_batch_loop(
    model,
    input_names: Optional[Sequence[str]] = None,
    output_names: Optional[Sequence[str]] = None,
    batch_dim: str = "batch",
):
    """Return a copy of ``model`` (a ``ModelProto`` built for batch size 1)
    whose batch axis is dynamic, evaluated one sample at a time in a ``Loop``.

    ``input_names`` / ``output_names`` default to every graph input that is not
    an initializer, and every graph output.
    """
    import onnx
    from onnx import TensorProto, helper

    model = onnx.ModelProto.FromString(model.SerializeToString())  # don't mutate
    g = model.graph
    initializers = {i.name for i in g.initializer}
    ins = list(input_names or [i.name for i in g.input if i.name not in initializers])
    outs = list(output_names or [o.name for o in g.output])
    if not ins or not outs:
        raise ValueError("graph needs at least one input and one output to loop over")
    taken = {n for node in g.node for n in list(node.input) + list(node.output)}
    taken |= initializers | {i.name for i in g.input} | {o.name for o in g.output}
    for suffix in (_SLICE_SUFFIX, _BODY_SUFFIX, _SCAN_SUFFIX):
        if any(n.endswith(suffix) for n in taken):
            raise ValueError(f"graph already uses names ending in {suffix!r}")

    # --- the loop body: slice sample i, run the original nodes, emit outputs --
    rename = {n: n + _SLICE_SUFFIX for n in ins}
    rename.update({n: n + _BODY_SUFFIX for n in outs})
    body_nodes = []
    body_nodes.append(helper.make_node("Constant", [], ["_bl_one"], value_ints=[1]))
    body_nodes.append(helper.make_node("Constant", [], ["_bl_axis0"], value_ints=[0]))
    body_nodes.append(
        helper.make_node("Unsqueeze", ["_bl_iter", "_bl_axis0"], ["_bl_start"])
    )
    body_nodes.append(helper.make_node("Add", ["_bl_start", "_bl_one"], ["_bl_end"]))
    for n in ins:
        body_nodes.append(
            helper.make_node(
                "Slice", [n, "_bl_start", "_bl_end", "_bl_axis0"], [n + _SLICE_SUFFIX]
            )
        )
    original_nodes = [onnx.NodeProto.FromString(n.SerializeToString()) for n in g.node]
    _rename(original_nodes, rename)
    body_nodes.extend(original_nodes)
    body_nodes.append(helper.make_node("Identity", ["_bl_cond_in"], ["_bl_cond_out"]))

    out_info = {o.name: o for o in g.output}
    body_outputs = [helper.make_tensor_value_info("_bl_cond_out", TensorProto.BOOL, [])]
    for n in outs:
        elem = out_info[n].type.tensor_type.elem_type
        shape = [
            d.dim_value if d.HasField("dim_value") else d.dim_param or None
            for d in out_info[n].type.tensor_type.shape.dim
        ]
        body_outputs.append(
            helper.make_tensor_value_info(n + _BODY_SUFFIX, elem, shape)
        )
    body = helper.make_graph(
        body_nodes,
        "batch_loop_body",
        [
            helper.make_tensor_value_info("_bl_iter", TensorProto.INT64, []),
            helper.make_tensor_value_info("_bl_cond_in", TensorProto.BOOL, []),
        ],
        body_outputs,
    )

    # --- the outer graph: same initializers, dynamic batch, the Loop ---------
    nodes = [
        helper.make_node("Shape", [ins[0]], ["_bl_shape"]),
        helper.make_node(
            "Constant",
            [],
            ["_bl_idx0"],
            value=helper.make_tensor("v", TensorProto.INT64, [], [0]),
        ),
        helper.make_node("Gather", ["_bl_shape", "_bl_idx0"], ["_bl_trip"], axis=0),
        helper.make_node("Constant", [], ["_bl_axes1"], value_ints=[1]),
        helper.make_node(
            "Loop",
            ["_bl_trip", ""],
            [n + _SCAN_SUFFIX for n in outs],
            body=body,
        ),
    ]
    for n in outs:
        nodes.append(helper.make_node("Squeeze", [n + _SCAN_SUFFIX, "_bl_axes1"], [n]))

    new_inputs = []
    for vi in g.input:
        if vi.name in ins:
            copy = onnx.ValueInfoProto()
            copy.CopyFrom(vi)
            copy.type.tensor_type.shape.dim[0].dim_param = batch_dim
            new_inputs.append(copy)
        else:
            new_inputs.append(vi)
    new_outputs = []
    for vi in g.output:
        copy = onnx.ValueInfoProto()
        copy.CopyFrom(vi)
        if vi.name in outs:
            copy.type.tensor_type.shape.dim[0].dim_param = batch_dim
        new_outputs.append(copy)

    outer = helper.make_graph(
        nodes,
        g.name + "_batched",
        new_inputs,
        new_outputs,
        initializer=list(g.initializer),
        sparse_initializer=list(g.sparse_initializer),
    )
    model.graph.CopyFrom(outer)
    return model

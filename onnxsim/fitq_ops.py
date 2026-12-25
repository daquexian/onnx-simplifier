"""The ``ai.onnxsim.fitq`` operator domain: FITQ 2.0 matrices kept packed in an
ONNX model, and the format's dynamic INT8 activations ("A8").

FITQ itself defines no ONNX operators, so this domain is onnxsim's own. Every
operator is a model-local function whose body uses standard ONNX operators only.
A runtime that has a kernel for one can match it by name; any other runtime runs
the body. The operators are:

``TrellisDecode_<code>(streams) -> q``
    The packed ``uint32[K/16, N/16, W]`` tiles of an ``N x K`` matrix to its
    ``uint8[N, K]`` codes. One operator per code, because a FITQ code name stands
    for one fixed formula forever (FORMAT.md section 1.2). A model carries only
    the ones it uses.
``Hadamard_<b>(x) -> y``
    Multiplies each length-``b`` block of the last axis by the normalized
    Sylvester Hadamard matrix.
``MatMulA8<unit, centre, block>(x, q, s_row) -> y``
    ``x`` times the transposed matrix ``(q - centre) * unit * s_row``, with ``x``
    quantized on the fly to INT8, one scale per ``block`` values (section 4).
``MatMulA16<unit, centre>(x, q, s_row) -> y``
    The same product with ``x`` left in floating point.
``GatherRows<unit, centre>(q, scale, indices) -> y``
    Embedding lookup in an 8-bit table.

A rotated FITQ matrix ``W = S_out H_out W~ H_in S_in`` therefore becomes
``x * s_in -> Hadamard -> MatMulA8 -> Hadamard -> * s_out``.

The model file holds the packed weights. ONNX Runtime decodes them when it folds
constants at load time, so there they take 8 bits per weight in memory (32 under
``MatMulA16``). Running the function body to do that is slow and takes many times
the matrix's size in temporary memory; :func:`register_fitq_kernels` gives ONNX
Runtime native ``TrellisDecode_<code>`` kernels to use instead.

Checked against FITQ's published 256x512 forward references for all 15 codes
(``vectors_v2/e2e_256x512`` in its repository), which are too big to keep here.
"""

from __future__ import annotations

import math
import os
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
import onnx
import onnx.numpy_helper
import onnx.parser

from onnxsim.fitq import (
    _CODES,
    _K0,
    _K1,
    PackedMatrix,
    _Code,
    _decode_codes,
    _FitqCheckpoint,
    _ring_words,
)

DOMAIN = "ai.onnxsim.fitq"
DOMAIN_VERSION = 1

_HEADER = f'<domain: "{DOMAIN}", opset_import: ["" : 17]>'


def _const(name: str, dtype: str, values: np.ndarray) -> str:
    """A tensor constant in ONNX text form."""
    dims = ",".join(str(d) for d in values.shape)
    items = ",".join(str(v) for v in values.ravel().tolist())
    return f"{name} = Constant <value = {dtype}[{dims}] {{{items}}}> ()\n"


# The bodies below must not end in a Reshape to a computed shape. If the model
# continues with another Reshape, onnxruntime's ReshapeFusion (seen in 1.29) can
# fail to load it: "Attempting to get index by a name which does not exist".
def _function(signature: str, body: str) -> onnx.FunctionProto:
    return onnx.parser.parse_function(f"{_HEADER}\n{signature}\n{{\n{body}}}")


def _fine_body(code: _Code, steps: int, coarse_words: int) -> str:
    """Computes ``fine``, each weight's extra bits. FITQ stores four weights'
    bits in the four bytes of a word (section 3)."""
    t = np.arange(steps)
    byte = 8 * np.arange(4)
    if code.fine_bits != 3:
        per_word = 8 // code.fine_bits
        word, shift = t // per_word, code.fine_bits * (t % per_word)
        return (
            _const("fine_at", "int64", coarse_words + word)
            + _const("fine_shift", "uint32", shift[:, None] + byte)
            + f"fine_mod = Constant <value = uint32 {{{1 << code.fine_bits}}}> ()\n"
            "fine_words = Gather <axis = 1> (words, fine_at)\n"
            "fine_lanes = Unsqueeze (fine_words, last)\n"
            'fine_shifted = BitShift <direction = "RIGHT"> (fine_lanes, fine_shift)\n'
            "fine = Mod (fine_shifted, fine_mod)\n"
        )
    # Three bits do not divide a byte, so in each group of eight steps the last
    # two are split over two words: (word, shift, modulus, factor) per piece.
    first = [(s // 2, 3 * (s % 2), 8, 1) for s in range(6)]
    first += [(0, 6, 4, 1), (1, 7, 2, 1)]
    second = [(0, 0, 1, 0)] * 6 + [(1, 6, 2, 4), (2, 6, 4, 2)]
    body = ""
    for name, table in (("p", first), ("r", second)):
        word, shift, modulus, factor = np.array(table)[t % 8].T
        body += (
            _const(f"{name}_at", "int64", coarse_words + 3 * (t // 8) + word)
            + _const(f"{name}_shift", "uint32", shift[:, None] + byte)
            + _const(f"{name}_mod", "uint32", modulus[:, None])
            + _const(f"{name}_factor", "uint32", factor[:, None])
            + f"{name}_words = Gather <axis = 1> (words, {name}_at)\n"
            f"{name}_lanes = Unsqueeze ({name}_words, last)\n"
            f'{name}_shifted = BitShift <direction = "RIGHT"> '
            f"({name}_lanes, {name}_shift)\n"
            f"{name}_bits = Mod ({name}_shifted, {name}_mod)\n"
            f"{name}_value = Mul ({name}_bits, {name}_factor)\n"
        )
    return body + "fine = Add (p_value, r_value)\n"


def _coarse_terms(code: _Code) -> Tuple[int, List[Tuple[str, np.ndarray]]]:
    """Section 2.1 one weight at a time: a weight's coarse value is the sum,
    over the returned (hash, shift of each weight) terms, of the hash's bits at
    that shift modulo the returned number."""
    byte = 8 * np.arange(4)
    if code.family == "V16_LIN":
        return 4, [("a", np.concatenate([byte + 2 * q for q in range(4)]))]
    if code.family == "V16_TERN":
        low = np.concatenate([byte + 2 * q for q in range(4)])
        return 2, [("a", low), ("a", low + 1)]
    if code.family == "U4_V8":
        return 16, [("a", np.concatenate([byte, byte + 4]))]
    if code.family == "Q2" and code.v == 8:
        return 16, [("ab", np.tile(byte, 2)), ("ab", np.tile(byte + 4, 2))]
    terms = [("a", byte), ("a", byte + 4)]
    if code.family in ("Q3", "Q4"):
        terms.append(("b", byte))
    if code.family == "Q4":
        terms.append(("b", byte + 4))
    return 16, terms


def _trellis_decode(name: str) -> onnx.FunctionProto:
    code = _CODES[name]
    steps = 256 // code.v
    coarse_words, fine_words = _ring_words(steps, code)
    ring_bits = 32 * coarse_words
    start = (np.arange(1, steps + 1) * code.coarse_bits - code.window) % ring_bits
    phase = np.arange(steps) % 4

    body = (
        "last = Constant <value_ints = [-1]> ()\n"
        f"tile_words = Constant <value_ints = [-1, {coarse_words + fine_words}]> ()\n"
        "by_row = Transpose <perm = [1, 0, 2]> (streams)\n"
        "words = Reshape (by_row, tile_words)\n"
        # The state: `window` bits that may straddle two words of the ring.
        + _const("high_at", "int64", start // 32)
        + _const("low_at", "int64", (start // 32 + 1) % coarse_words)
        + _const("state_shift", "uint64", 64 - code.window - start % 32)
        + f"state_mod = Constant <value = uint64 {{{1 << code.window}}}> ()\n"
        "word_bits = Constant <value = uint64 {32}> ()\n"
        "wide = Cast <to = 13> (words)\n"
        "high = Gather <axis = 1> (wide, high_at)\n"
        "low = Gather <axis = 1> (wide, low_at)\n"
        'high_up = BitShift <direction = "LEFT"> (high, word_bits)\n'
        "pair = Add (high_up, low)\n"
        'pair_down = BitShift <direction = "RIGHT"> (pair, state_shift)\n'
        "state_wide = Mod (pair_down, state_mod)\n"
        "state_flat = Cast <to = 12> (state_wide)\n"
        "state = Unsqueeze (state_flat, last)\n"
        # The two hashes: products modulo 2**32.
        + _const("k0", "uint32", _K0[phase][:, None])
        + _const("k1", "uint32", _K1[phase][:, None])
        + "a = Mul (state, k0)\n"
        "b = Mul (state, k1)\n"
    )
    modulus, terms = _coarse_terms(code)
    if terms[0][0] == "ab":
        body += (
            "quad = Constant <value_ints = [1, 1, 4]> ()\n"
            "a4 = Tile (a, quad)\n"
            "b4 = Tile (b, quad)\n"
            "ab = Concat <axis = 2> (a4, b4)\n"
        )
    body += f"coarse_mod = Constant <value = uint32 {{{modulus}}}> ()\n"
    for i, (source, shift) in enumerate(terms):
        body += (
            _const(f"c{i}_shift", "uint32", shift)
            + f'c{i}_down = BitShift <direction = "RIGHT"> ({source}, c{i}_shift)\n'
            f"c{i}_bits = Mod (c{i}_down, coarse_mod)\n"
        )
        body += (
            f"sum{i} = Add (sum{i - 1}, c{i}_bits)\n"
            if i
            else "sum0 = Identity (c0_bits)\n"
        )
    value = f"sum{len(terms) - 1}"
    if code.fine_bits:
        body += _fine_body(code, steps, coarse_words) + (
            f"scale = Constant <value = uint32 {{{code.scale}}}> ()\n"
            f"delta = Constant <value = uint32 {{{code.delta}}}> ()\n"
            f"scaled = Mul ({value}, scale)\n"
            "fine_scaled = Mul (fine, delta)\n"
            "value = Add (scaled, fine_scaled)\n"
        )
        value = "value"
    body += (
        f"codes = Cast <to = 2> ({value})\n"
        # 16x16 row-major tiles to the matrix.
        "streams_shape = Shape (streams)\n"
        "zero = Constant <value_ints = [0]> ()\n"
        "one = Constant <value_ints = [1]> ()\n"
        "sixteen = Constant <value_ints = [16]> ()\n"
        "tile_cols = Gather (streams_shape, zero)\n"
        "tile_rows = Gather (streams_shape, one)\n"
        "tiled = Concat <axis = 0> (tile_rows, tile_cols, sixteen, sixteen)\n"
        "tiles = Reshape (codes, tiled)\n"
        "rows_first = Transpose <perm = [0, 2, 1, 3]> (tiles)\n"
        "cols = Mul (tile_cols, sixteen)\n"
        "matrix = Concat <axis = 0> (last, cols)\n"
        "q = Reshape (rows_first, matrix)\n"
    )
    return _function(f"TrellisDecode_{name} (streams) => (q)", body)


def _hadamard_signs(n: int) -> np.ndarray:
    h = np.ones((1, 1))
    while len(h) < n:
        h = np.block([[h, h], [h, -h]])
    return h


def _hadamard(block: int) -> onnx.FunctionProto:
    # H_b is the Kronecker product of two smaller Hadamard matrices, so one
    # small product per factor replaces a b x b one.
    log2 = block.bit_length() - 1
    left, right = 1 << (log2 // 2), 1 << (log2 - log2 // 2)
    body = (
        _const("left", "float", _hadamard_signs(left))
        + _const("right", "float", _hadamard_signs(right))
        + f"norm = Constant <value = float {{{math.sqrt(block)!r}}}> ()\n"
        f"grid = Constant <value_ints = [-1, {left}, {right}]> ()\n"
        "shape = Shape (x)\n"
        "blocks = Reshape (x, grid)\n"
        "half = MatMul (blocks, right)\n"
        "full = MatMul (left, half)\n"
        "unscaled = Reshape (full, shape)\n"
        "y = Div (unscaled, norm)\n"
    )
    return _function(f"Hadamard_{block} (x) => (y)", body)


def _matmul_a8() -> onnx.FunctionProto:
    return _function(
        "MatMulA8 <unit, centre, block> (x, q, s_row) => (y)",
        """
        unit = Constant <value_float: float = @unit> ()
        centre = Constant <value_float: float = @centre> ()
        block = Constant <value_int: int = @block> ()
        axis0 = Constant <value_ints = [0]> ()
        last = Constant <value_ints = [-1]> ()
        block_1d = Reshape (block, last)

        rows = Shape <start = 0, end = 1> (q)
        cols = Shape <start = 1, end = 2> (q)
        n_blocks = Div (cols, block_1d)

        x_grid = Concat <axis = 0> (last, n_blocks, block_1d)
        x_blocks = Reshape (x, x_grid)
        x_abs = Abs (x_blocks)
        x_max = ReduceMax <axes = [-1], keepdims = 1> (x_abs)
        floor = Constant <value = float {1e-8}> ()
        amax = Max (x_max, floor)
        c127 = Constant <value = float {127}> ()
        minus127 = Constant <value = float {-127}> ()
        inverse = Div (c127, amax)
        stretched = Mul (x_blocks, inverse)
        rounded = Round (stretched)
        clipped = Clip (rounded, minus127, c127)
        a_by_token = Cast <to = 3> (clipped)
        scale_by_token = Div (amax, c127)

        a = Transpose <perm = [1, 0, 2]> (a_by_token)
        scale = Transpose <perm = [1, 0, 2]> (scale_by_token)
        q_grid = Concat <axis = 0> (rows, n_blocks, block_1d)
        q_blocks = Reshape (q, q_grid)
        q_t = Transpose <perm = [1, 2, 0]> (q_blocks)
        dots = MatMulInteger (a, q_t)

        a_wide = Cast <to = 6> (a)
        a_sum = ReduceSum <keepdims = 1> (a_wide, last)
        dots_f = Cast <to = 1> (dots)
        a_sum_f = Cast <to = 1> (a_sum)
        offset = Mul (a_sum_f, centre)
        centred = Sub (dots_f, offset)
        per_block = Mul (centred, scale)
        total = ReduceSum <keepdims = 0> (per_block, axis0)
        batch = Shape <start = 0, end = -1> (x)
        y_shape = Concat <axis = 0> (batch, rows)
        unscaled = Reshape (total, y_shape)
        row_scale = Mul (s_row, unit)
        y = Mul (unscaled, row_scale)
        """,
    )


def _matmul_a16() -> onnx.FunctionProto:
    return _function(
        "MatMulA16 <unit, centre> (x, q, s_row) => (y)",
        """
        unit = Constant <value_float: float = @unit> ()
        centre = Constant <value_float: float = @centre> ()
        q_t = Transpose <perm = [1, 0]> (q)
        q_f = Cast <to = 1> (q_t)
        centred = Sub (q_f, centre)
        scaled = Mul (centred, unit)
        w_t = Mul (scaled, s_row)
        y = MatMul (x, w_t)
        """,
    )


def _gather_rows() -> onnx.FunctionProto:
    return _function(
        "GatherRows <unit, centre> (q, scale, indices) => (y)",
        """
        unit = Constant <value_float: float = @unit> ()
        centre = Constant <value_float: float = @centre> ()
        last = Constant <value_ints = [-1]> ()
        rows = Gather <axis = 0> (q, indices)
        row_scale = Gather <axis = 0> (scale, indices)
        rows_f = Cast <to = 1> (rows)
        centred = Sub (rows_f, centre)
        scaled = Mul (centred, unit)
        row_scale_1 = Unsqueeze (row_scale, last)
        y = Mul (scaled, row_scale_1)
        """,
    )


def _build_function(name: str) -> onnx.FunctionProto:
    prefix, _, suffix = name.partition("_")
    if prefix == "TrellisDecode":
        return _trellis_decode(suffix)
    if prefix == "Hadamard":
        return _hadamard(int(suffix))
    return {
        "MatMulA8": _matmul_a8,
        "MatMulA16": _matmul_a16,
        "GatherRows": _gather_rows,
    }[name]()


class _Rewriter:
    def __init__(self, model: onnx.ModelProto, checkpoint: _FitqCheckpoint, a8: bool):
        self._model = model
        self._checkpoint = checkpoint
        self._a8 = a8
        self._nodes: List[onnx.NodeProto] = []
        self._used: Dict[str, None] = {}
        self._initializers: Dict[str, onnx.TensorProto] = {}
        # Projections that read the same activations usually share their input
        # rotation too (q/k/v, gate/up).
        self._rotated: Dict[Tuple[str, str, int], str] = {}

    def _constant(self, name: str, value: np.ndarray) -> str:
        if name not in self._initializers:
            value = np.asarray(value)
            value = value.astype(value.dtype.newbyteorder("="))
            self._initializers[name] = onnx.numpy_helper.from_array(value, name)
        return name

    def _op(self, op: str, inputs: List[str], output: str, **attrs: Any) -> str:
        """Append one of this domain's operators."""
        self._used[op] = None
        self._nodes.append(
            onnx.helper.make_node(
                op, inputs, [output], name=output, domain=DOMAIN, **attrs
            )
        )
        return output

    def _mul(self, x: str, y: str, output: str) -> str:
        self._nodes.append(onnx.helper.make_node("Mul", [x, y], [output], name=output))
        return output

    def _matmul(self, weight: str, m: PackedMatrix, x: str, output: str) -> None:
        if m.streams is not None:
            streams = self._constant(f"{weight}.streams", m.streams)
            q = self._op(f"TrellisDecode_{m.code_name}", [streams], f"{weight}.q")
        else:
            assert m.q is not None
            q = self._constant(f"{weight}.q", m.q)

        if m.sign_in is not None:
            assert m.sign_in_name is not None
            key = (x, m.sign_in_name, m.rot_in)
            if key not in self._rotated:
                signs = self._constant(
                    f"{m.sign_in_name}.signs", m.sign_in.astype(np.float32)
                )
                signed = self._mul(x, signs, f"{weight}.x_signed")
                self._rotated[key] = self._op(
                    f"Hadamard_{m.rot_in}", [signed], f"{weight}.x_rot"
                )
            x = self._rotated[key]

        product = output if m.sign_out is None else f"{weight}.y_rot"
        inputs = [x, q, self._constant(f"{weight}.s_row", m.row_scale)]
        attrs: Dict[str, Any] = {"unit": float(m.unit), "centre": m.centre}
        # FITQ leaves the activations of an unrotated matrix unquantized.
        if self._a8 and m.rot_in > 1:
            block = self._checkpoint.a8_block(m.shape[1])
            self._op("MatMulA8", inputs, product, block=block, **attrs)
        else:
            self._op("MatMulA16", inputs, product, **attrs)

        if m.sign_out is not None:
            y = self._op(f"Hadamard_{m.rot_out}", [product], f"{weight}.y_unrot")
            signs = self._constant(f"{weight}.out_signs", m.sign_out.astype(np.float32))
            self._mul(y, signs, output)

    def _gather(self, weight: str, m: PackedMatrix, node: onnx.NodeProto) -> None:
        q = self._constant(f"{weight}.q", _decode_codes(m))
        scale = self._constant(f"{weight}.scales", m.row_scale)
        self._op(
            "GatherRows",
            [q, scale, node.input[1]],
            node.output[0],
            unit=float(m.unit),
            centre=m.centre,
        )

    def run(self, weights: List[str]) -> List[str]:
        graph = self._model.graph
        users: Dict[str, List[onnx.NodeProto]] = {}
        for node in graph.node:
            for name in node.input:
                users.setdefault(name, []).append(node)
        # Transposed weights that only feed one MatMul's right-hand side.
        transposed = {}
        for name in weights:
            uses = users.get(name, [])
            if len(uses) == 1 and uses[0].op_type == "Transpose":
                output = uses[0].output[0]
                products = users.get(output, [])
                if len(products) == 1 and (
                    products[0].op_type == "MatMul" and products[0].input[0] != output
                ):
                    transposed[output] = name

        done = set()
        for node in graph.node:
            if node.op_type == "MatMul" and node.input[1] in transposed:
                name = transposed[node.input[1]]
                m = self._checkpoint.matrix(name)
                if m is not None and not m.table:
                    self._matmul(name, m, node.input[0], node.output[0])
                    done.add(name)
                    continue
            if node.op_type == "Gather" and node.input[0] in weights:
                name = node.input[0]
                m = self._checkpoint.matrix(name)
                if m is not None and m.table and len(users[name]) == 1:
                    self._gather(name, m, node)
                    done.add(name)
                    continue
            self._nodes.append(node)

        nodes = [
            n
            for n in self._nodes
            if not (n.op_type == "Transpose" and transposed.get(n.output[0]) in done)
        ]
        kept = [t for t in graph.initializer if t.name not in done]
        del graph.node[:]
        graph.node.extend(nodes)
        del graph.initializer[:]
        graph.initializer.extend(kept)
        graph.initializer.extend(self._initializers.values())
        if self._used:
            self._model.opset_import.add(domain=DOMAIN, version=DOMAIN_VERSION)
            self._model.functions.extend(_build_function(op) for op in self._used)
        return [name for name in weights if name not in done]


def use_fitq_ops(
    model: onnx.ModelProto, checkpoint: _FitqCheckpoint, weights: List[str], a8: bool
) -> List[str]:
    """Replace, in place, ``MatMul(x, Transpose(w))`` and ``Gather(w, indices)``
    on the named float initializers by this domain's operators on the
    checkpoint's stored form. Returns the weights still used as floats."""
    return _Rewriter(model, checkpoint, a8).run(weights)


def register_fitq_kernels(session_options: Any) -> None:
    """Let ONNX Runtime sessions decode packed FITQ weights with onnxsim's
    native CPU kernels, which makes loading such a model much faster and
    lighter. The results are the same with or without them.

    :param session_options: the ``onnxruntime.SessionOptions`` to create the
            session with. Needs onnxruntime 1.16 or later
    :raises RuntimeError: if this build of onnxsim does not include the kernels
    """
    suffix = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    library = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), f"libonnxsim_fitq_ort{suffix}"
    )
    if not os.path.exists(library):
        raise RuntimeError(f"this onnxsim build has no FITQ kernels ({library})")
    session_options.register_custom_ops_library(library)

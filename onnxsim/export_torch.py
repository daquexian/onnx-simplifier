"""Model-agnostic PyTorch -> ONNX export for spectrogram / attention models.

``torch.onnx.export`` cannot export ``torch.stft`` / ``torch.istft`` (complex
tensors), emits attention as a full ``[B, H, Lq, Lk]`` score matrix, and does
nothing about a model's big intermediate activations. :func:`export_torch_model`
exports *any* ``nn.Module`` with those three problems handled by independent,
opt-in pieces, all applied only for the duration of the export (the model and
``torch`` are restored afterwards):

``lower_stft`` -- :func:`lower_complex_stft`
    ``torch.stft`` / ``torch.istft`` and the complex helpers around them are
    replaced by a real-pair stand-in (:class:`RealComplex`), so an *unmodified*
    model that does ``view_as_real(stft(...))`` / ``istft(view_as_complex(...))``
    exports to plain ``Conv``/``ConvTranspose`` ops. Supported complex surface:
    ``view_as_real``/``view_as_complex``, ``.real``/``.imag``/``abs``/
    ``angle``/``conj``/``polar``/``complex``, ``+ - *`` and ``/`` by a real,
    indexing, ``permute``/``transpose``/``reshape``/``unsqueeze``/``squeeze``,
    and ``istft``. Anything else raises with a pointer to ``view_as_real``.

``attention_op`` -- :func:`onnxsim.sdpa_export.sdpa_as_onnx_attention`
    4-D ``scaled_dot_product_attention`` exports as the opset-23 ``Attention``
    op, with non-causal calls split along the query axis so no node's score
    matrix exceeds ``attention_max_score_elements``.

``chunk_modules`` -- :func:`chunk_module_batches`
    named sub-modules are evaluated in slices along their leading dimension and
    re-concatenated, bounding each one's largest intermediate (an MLP's
    ``4 x dim`` hidden layer, a ``3 x dim`` QKV projection, ...) to
    ``max_activation_elements``. Exact for any module whose leading-dimension
    items are independent (position-wise MLPs, attention over a later axis).

Needs the optional ``torch`` package; imported lazily.
"""

import contextlib
from typing import Callable, Iterable, Optional, Sequence, Union


def _torch():
    try:
        import torch
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "onnxsim.export_torch needs PyTorch (`pip install torch`)"
        ) from e
    return torch


# ---------------------------------------------------------------------------
# Real-pair stand-in for complex tensors
# ---------------------------------------------------------------------------

_UNSUPPORTED = (
    "{op} is not supported on a lowered complex tensor; operate on "
    "torch.view_as_real(z) (shape [..., 2]) instead"
)


class RealComplex:
    """A complex tensor held as a real tensor of shape ``[..., 2]``.

    Only produced inside :func:`lower_complex_stft`; never exported. Dims of
    the logical complex tensor map onto dims of ``pair`` (the trailing 2 is
    hidden), so negative dims shift by one.
    """

    __slots__ = ("pair",)

    def __init__(self, pair):
        if pair.shape[-1] != 2:
            raise ValueError(f"last dim must be 2 (re, im), got {tuple(pair.shape)}")
        self.pair = pair

    # -- structure -----------------------------------------------------
    @property
    def shape(self):
        return self.pair.shape[:-1]

    def size(self, dim=None):
        return self.shape if dim is None else self.shape[dim]

    def dim(self):
        return self.pair.dim() - 1

    @property
    def ndim(self):
        return self.dim()

    @property
    def dtype(self):
        return self.pair.dtype

    @property
    def device(self):
        return self.pair.device

    @staticmethod
    def _d(dim):
        return dim if dim >= 0 else dim - 1

    # -- parts ---------------------------------------------------------
    @property
    def real(self):
        return self.pair[..., 0]

    @property
    def imag(self):
        return self.pair[..., 1]

    def abs(self):
        torch = _torch()
        return torch.sqrt(self.real * self.real + self.imag * self.imag)

    def angle(self):
        torch = _torch()
        return torch.atan2(self.imag, self.real)

    def conj(self):
        torch = _torch()
        return RealComplex(torch.stack([self.real, -self.imag], dim=-1))

    # -- arithmetic ----------------------------------------------------
    def _coerce(self, other):
        torch = _torch()
        if isinstance(other, RealComplex):
            return other.real, other.imag
        if isinstance(other, torch.Tensor):
            if other.is_complex():
                raise TypeError("native complex tensors cannot mix with a lowered one")
            return other, torch.zeros_like(other)
        return other, 0.0

    def __add__(self, other):
        torch = _torch()
        a, b = self._coerce(other)
        return RealComplex(torch.stack([self.real + a, self.imag + b], dim=-1))

    __radd__ = __add__

    def __sub__(self, other):
        torch = _torch()
        a, b = self._coerce(other)
        return RealComplex(torch.stack([self.real - a, self.imag - b], dim=-1))

    def __rsub__(self, other):
        return (-self) + other

    def __neg__(self):
        return RealComplex(-self.pair)

    def __mul__(self, other):
        torch = _torch()
        a, b = self._coerce(other)
        re = self.real * a - self.imag * b
        im = self.real * b + self.imag * a
        return RealComplex(torch.stack([re, im], dim=-1))

    __rmul__ = __mul__

    def __truediv__(self, other):
        torch = _torch()
        if isinstance(other, RealComplex):
            raise NotImplementedError(_UNSUPPORTED.format(op="complex / complex"))
        return RealComplex(
            self.pair / other.unsqueeze(-1)
            if isinstance(other, torch.Tensor)
            else self.pair / other
        )

    # -- shape manipulation -------------------------------------------
    def __getitem__(self, idx):
        if not isinstance(idx, tuple):
            idx = (idx,)
        # The trailing slice keeps the hidden (re, im) dim intact, also after '...'.
        return RealComplex(self.pair[idx + (slice(None),)])

    def permute(self, *dims):
        if len(dims) == 1 and isinstance(dims[0], (tuple, list)):
            dims = tuple(dims[0])
        n = self.dim()
        return RealComplex(self.pair.permute(*[d % n for d in dims], n))

    def transpose(self, d0, d1):
        return RealComplex(self.pair.transpose(self._d(d0), self._d(d1)))

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list, _torch().Size)):
            shape = tuple(shape[0])
        return RealComplex(self.pair.reshape(*shape, 2))

    view = reshape

    def unsqueeze(self, dim):
        return RealComplex(self.pair.unsqueeze(self._d(dim) if dim < 0 else dim))

    def squeeze(self, dim=None):
        if dim is None:
            raise NotImplementedError(_UNSUPPORTED.format(op="squeeze() without a dim"))
        return RealComplex(self.pair.squeeze(self._d(dim)))

    def flatten(self, start_dim=0, end_dim=-1):
        return RealComplex(
            self.pair.flatten(start_dim % self.dim(), end_dim % self.dim())
        )

    def contiguous(self):
        return RealComplex(self.pair.contiguous())

    def to(self, *args, **kwargs):
        return RealComplex(self.pair.to(*args, **kwargs))

    def float(self):
        return RealComplex(self.pair.float())

    def __getattr__(self, name):
        raise NotImplementedError(_UNSUPPORTED.format(op=f"`.{name}`"))


def _lowered_ops(istft_op):
    """Replacement callables for the torch functions a complex STFT model uses."""
    torch = _torch()
    from onnxsim import complex_lowering as cl

    orig = {
        name: getattr(torch, name)
        for name in (
            "stft",
            "istft",
            "view_as_real",
            "view_as_complex",
            "abs",
            "angle",
            "real",
            "imag",
            "conj",
            "polar",
            "complex",
        )
    }

    def stft(
        input,
        n_fft,
        hop_length=None,
        win_length=None,
        window=None,
        center=True,
        pad_mode="reflect",
        normalized=False,
        onesided=None,
        return_complex=None,
    ):
        if return_complex is not True:
            raise NotImplementedError(
                "lower_complex_stft needs torch.stft(..., return_complex=True)"
            )
        if onesided is False:
            raise NotImplementedError("onesided=False is not supported")
        hop = hop_length if hop_length is not None else n_fft // 4
        pair = cl.real_stft(
            input, n_fft, hop, window, normalized, center, pad_mode, win_length
        )
        return RealComplex(pair)

    def istft(
        input,
        n_fft,
        hop_length=None,
        win_length=None,
        window=None,
        center=True,
        normalized=False,
        onesided=None,
        length=None,
        return_complex=False,
    ):
        if not isinstance(input, RealComplex):
            return orig["istft"](
                input,
                n_fft,
                hop_length,
                win_length,
                window,
                center,
                normalized,
                onesided,
                length,
                return_complex,
            )
        if return_complex:
            raise NotImplementedError("istft(return_complex=True) is not supported")
        hop = hop_length if hop_length is not None else n_fft // 4
        return cl.real_istft(
            input.pair,
            n_fft,
            hop,
            window,
            normalized,
            center,
            length,
            win_length,
            use_op=istft_op,
        )

    def view_as_real(t):
        return t.pair if isinstance(t, RealComplex) else orig["view_as_real"](t)

    def view_as_complex(t):
        if t.is_complex():
            return t
        return RealComplex(t)

    def _wrap(name, method):
        def f(t, *a, **k):
            return (
                method(t, *a, **k)
                if isinstance(t, RealComplex)
                else orig[name](t, *a, **k)
            )

        return f

    def polar(abs_, angle_):
        return RealComplex(
            torch.stack([abs_ * torch.cos(angle_), abs_ * torch.sin(angle_)], dim=-1)
        )

    def complex_(real, imag):
        return RealComplex(torch.stack([real, imag], dim=-1))

    return {
        "stft": stft,
        "istft": istft,
        "view_as_real": view_as_real,
        "view_as_complex": view_as_complex,
        "abs": _wrap("abs", RealComplex.abs),
        "angle": _wrap("angle", RealComplex.angle),
        "real": _wrap("real", lambda t: t.real),
        "imag": _wrap("imag", lambda t: t.imag),
        "conj": _wrap("conj", RealComplex.conj),
        "polar": polar,
        "complex": complex_,
    }, orig


@contextlib.contextmanager
def lower_complex_stft(istft_op: bool = False):
    """Within the block, ``torch.stft`` / ``torch.istft`` (and the
    ``Tensor.stft`` / ``Tensor.istft`` methods) run on :class:`RealComplex`
    real pairs, so tracing never sees a complex tensor.

    ``istft_op=True`` makes each inverse transform export as one
    ``ai.onnxsim::ISTFT`` node (embed its body afterwards with
    :func:`onnxsim.attach_istft_function`) instead of Conv/ScatterElements ops.
    """
    torch = _torch()
    fns, orig = _lowered_ops(istft_op)
    method_orig = {n: getattr(torch.Tensor, n, None) for n in ("stft", "istft")}
    for name, fn in fns.items():
        setattr(torch, name, fn)
    torch.Tensor.stft = lambda self, *a, **k: fns["stft"](self, *a, **k)
    torch.Tensor.istft = lambda self, *a, **k: fns["istft"](self, *a, **k)
    try:
        yield
    finally:
        for name, fn in orig.items():
            setattr(torch, name, fn)
        for name, fn in method_orig.items():
            if fn is not None:
                setattr(torch.Tensor, name, fn)


# ---------------------------------------------------------------------------
# Bounding intermediate activations
# ---------------------------------------------------------------------------


def sequence_after(x, prev):
    """``x`` with a data dependency on ``prev`` (``x + isnan(prev[0])``).

    ONNX has no control-dependency edge and a runtime is free to schedule
    independent branches breadth-first -- onnxruntime runs the first stage of
    *every* chunk of a chunked block before any chunk's second stage, so all
    chunks' intermediates are alive together and chunking bounds nothing. Making
    chunk ``i+1``'s input depend on chunk ``i``'s output forces them to run one
    after another, so each chunk's intermediates are freed before the next
    starts.

    The added term is ``isnan`` of one element: exactly 0 for any non-NaN
    ``prev`` (a NaN ``prev`` already poisons the result), and -- unlike
    ``0 * prev[0]``, which simplifiers fold away, silently dropping the edge --
    not provably constant, so it survives onnxsim.
    """
    if prev is None:
        return x
    dep = _torch().isnan(prev.reshape(-1)[:1])
    return x + dep.reshape((1,) * x.dim()).to(x.dtype)


DEFAULT_MAX_ACTIVATION_ELEMENTS = 1 << 25  # 32M floats = 128 MB

ModuleSelector = Union[type, str, Callable]


def _selected(module, name, selectors) -> bool:
    for sel in selectors:
        if isinstance(sel, str):
            if type(module).__name__ == sel or name == sel:
                return True
        elif isinstance(sel, type):
            if isinstance(module, sel):
                return True
        elif callable(sel) and sel(module):
            return True
    return False


def position_wise(module) -> bool:
    """True for a feed-forward ``nn.Sequential`` made only of ``Linear`` and
    element-wise activations -- every row is independent, so it can always be
    chunked. Handy as a selector: ``chunk_modules=[position_wise]``."""
    nn = _torch().nn
    ok = (
        nn.Linear,
        nn.GELU,
        nn.ReLU,
        nn.SiLU,
        nn.Tanh,
        nn.Sigmoid,
        nn.Dropout,
        nn.Identity,
    )
    return (
        isinstance(module, nn.Sequential)
        and any(isinstance(c, nn.Linear) for c in module)
        and all(isinstance(c, ok) for c in module)
    )


@contextlib.contextmanager
def chunk_module_batches(
    model,
    selectors: Iterable[ModuleSelector],
    max_elements: Optional[int] = DEFAULT_MAX_ACTIVATION_ELEMENTS,
    serialize: bool = True,
):
    """Evaluate every sub-module of ``model`` matched by ``selectors`` in slices
    along one dimension of its first argument, so its widest ``Linear`` output
    never exceeds ``max_elements``. Yields the list of wrapped module names.

    A selector is a class, a class / module name, or a predicate; give
    ``(selector, dim)`` to choose the slicing dimension: an int (default ``0``),
    or ``"auto"`` for the largest non-feature dimension. Slicing is exact only
    along a dimension whose items are independent -- ``0`` for an attention block
    over a later axis, ``"auto"`` for position-wise modules (an MLP whose batch
    dimension is 1 still has big token dimensions to slice). Nested matches are
    not wrapped twice (the outermost one wins).

    ``serialize=True`` (default) chains the slices with :func:`sequence_after`
    so a runtime evaluates them one at a time; without it a breadth-first
    scheduler may keep every slice's intermediates alive together, which defeats
    the point of chunking.
    """
    torch = _torch()
    nn = torch.nn
    specs = []
    for sel in selectors:
        if (
            isinstance(sel, tuple)
            and len(sel) == 2
            and (isinstance(sel[1], int) or sel[1] == "auto")
        ):
            specs.append(sel)
        else:
            specs.append((sel, 0))
    wrapped = []

    def make(orig, width, dim_spec):
        def forward(x, *args, **kwargs):
            if max_elements is None or not isinstance(x, torch.Tensor) or x.dim() < 2:
                return orig(x, *args, **kwargs)
            if dim_spec == "auto":
                dim = max(range(x.dim() - 1), key=lambda d: x.shape[d])
            else:
                dim = dim_spec % x.dim()
            n = x.shape[dim]
            if n < 2 or dim == x.dim() - 1:
                return orig(x, *args, **kwargs)
            per_item = max(1, x.numel() // n // max(1, x.shape[-1])) * width
            chunk = max(1, max_elements // per_item)
            if n <= chunk:
                return orig(x, *args, **kwargs)
            outs = []
            for i in range(0, n, chunk):
                piece = x.narrow(dim, i, min(chunk, n - i))
                if serialize and outs:
                    piece = sequence_after(piece, outs[-1])
                outs.append(orig(piece, *args, **kwargs))
            return torch.cat(outs, dim=dim)

        return forward

    claimed: list = []
    for name, module in model.named_modules():
        if any(name == c or name.startswith(c + ".") for c in claimed):
            continue
        dim_spec = next(
            (d for sel, d in specs if name and _selected(module, name, (sel,))), None
        )
        if name and dim_spec is not None:
            width = max(
                (m.out_features for m in module.modules() if isinstance(m, nn.Linear)),
                default=1,
            )
            module.forward = make(module.forward, width, dim_spec)
            wrapped.append((name, module))
            claimed.append(name)
    try:
        yield [n for n, _ in wrapped]
    finally:
        for _, module in wrapped:
            module.__dict__.pop("forward", None)


# ---------------------------------------------------------------------------
# One-call export
# ---------------------------------------------------------------------------


def export_torch_model(
    model,
    example_inputs: Sequence,
    output_path: str,
    *,
    input_names: Sequence[str] = ("input",),
    output_names: Sequence[str] = ("output",),
    dynamic_axes: Optional[dict] = None,
    opset_version: int = 17,
    lower_stft: bool = True,
    istft_op: bool = False,
    attention_op: bool = False,
    attention_max_score_elements: Optional[int] = 1 << 25,
    chunk_modules: Optional[Iterable[ModuleSelector]] = None,
    max_activation_elements: Optional[int] = DEFAULT_MAX_ACTIVATION_ELEMENTS,
    serialize_chunks: bool = True,
    batch_loop: bool = False,
    simplify: bool = True,
    simplifier: Optional[Callable] = None,
    simplify_kwargs: Optional[dict] = None,
):
    """Export ``model(*example_inputs)`` to ``output_path`` as ONNX.

    See the module docstring for ``lower_stft`` / ``attention_op`` /
    ``chunk_modules``. ``istft_op`` and ``attention_op`` embed onnxsim's
    ``ai.onnxsim::ISTFT`` function and raise the model to opset 23
    respectively. ``simplify=True`` then runs onnxsim on the result
    (``simplifier(model_proto) -> (model_proto, ok)`` overrides the default
    :func:`onnxsim.simplify`). Returns ``output_path``.

    ``batch_loop=True`` exports at batch size 1 (each example input is cut to
    its first sample) and then wraps the graph in an ONNX ``Loop`` over the
    batch axis (:func:`onnxsim.wrap_in_batch_loop`): the result accepts any
    batch size and runs one sample at a time, so peak memory is that of a
    single sample instead of growing with the batch.

    Dynamic axes are passed through, but a lowered STFT bakes the frame count
    in, so models using ``lower_stft`` should keep their time axis static.
    """
    torch = _torch()
    model = model.eval()
    example_inputs = tuple(example_inputs)
    if batch_loop:
        example_inputs = tuple(
            x[:1] if isinstance(x, torch.Tensor) and x.dim() > 0 else x
            for x in example_inputs
        )

    with contextlib.ExitStack() as stack:
        if lower_stft:
            stack.enter_context(lower_complex_stft(istft_op=istft_op))
        if attention_op:
            from onnxsim import sdpa_export

            stack.enter_context(
                sdpa_export.sdpa_as_onnx_attention(
                    attention_max_score_elements, serialize_chunks
                )
            )
            opset_version = min(opset_version, 20)  # TorchScript exporter ceiling
        if chunk_modules:
            stack.enter_context(
                chunk_module_batches(
                    model, chunk_modules, max_activation_elements, serialize_chunks
                )
            )
        stack.enter_context(torch.no_grad())
        torch.onnx.export(
            model,
            example_inputs,
            output_path,
            input_names=list(input_names),
            output_names=list(output_names),
            dynamic_axes=dynamic_axes,
            opset_version=opset_version,
            dynamo=False,
        )

    if istft_op or attention_op:
        import onnx

        from onnxsim import complex_lowering, sdpa_export

        proto = onnx.load(output_path)
        if attention_op:
            proto = sdpa_export.upgrade_to_attention_opset(proto)
        if istft_op:
            proto = complex_lowering.attach_istft_function(proto)
        onnx.save(proto, output_path)
    if simplify:
        import onnx

        if simplifier is None:
            from onnxsim.onnx_simplifier import simplify as _simplify

            def simplifier(m):
                return _simplify(m, **(simplify_kwargs or {}))

        simplified, ok = simplifier(onnx.load(output_path))
        if not ok:
            raise RuntimeError("onnxsim could not validate the simplified model")
        onnx.save(simplified, output_path)
    if batch_loop:
        import onnx

        from onnxsim.batch_loop import wrap_in_batch_loop

        onnx.save(wrap_in_batch_loop(onnx.load(output_path)), output_path)
    return output_path

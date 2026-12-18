"""Python copy of the ``ai.onnxsim::ISTFT`` function body.

The authoritative text is the ``kISTFT*`` raw strings in
``contrib_schemas.cpp`` (what onnxsim's own schema registry builds). This
module carries the same text so a *Python-side* export can embed the function
in the model it writes -- a wheel has no C++ source to read at runtime.
``tests/test_istft_op.py`` fails if the two copies ever differ.
"""

DOMAIN = "ai.onnxsim"
OPSET = 18  # standard-domain opset the body is written against

HEAD = """
nfft = Constant <value_int: int = @n_fft> ()
hop = Constant <value_int: int = @hop_length> ()
norm_i = Constant <value_int: int = @normalized> ()
center_i = Constant <value_int: int = @center> ()
zero = Constant <value_int: int = 0> ()
one = Constant <value_int: int = 1> ()
two = Constant <value_int: int = 2> ()
ax0 = Constant <value_ints: ints = [0]> ()
ax1 = Constant <value_ints: ints = [1]> ()
neg_one_1d = Constant <value_ints: ints = [-1]> ()
nfft_1d = Unsqueeze (nfft, ax0)
half = Div (nfft, two)
n_freq = Add (half, one)
k = Range (zero, n_freq, one)
n = Range (zero, nfft, one)
"""

WINDOW_FROM_INPUT = """
w = Identity (window)
"""

WINDOW_ONES = """
w = ConstantOfShape <value: tensor = float[1] {1.0}> (nfft_1d)
"""

TAIL = """
k_col = Unsqueeze (k, ax1)
n_row = Unsqueeze (n, ax0)
kn = Mul (k_col, n_row)
kn_mod = Mod (kn, nfft)
kn_f = Cast <to: int = 1> (kn_mod)
nfft_f = Cast <to: int = 1> (nfft)
two_pi = Constant <value_float: float = 6.283185307179586> ()
kn_w = Mul (kn_f, two_pi)
theta = Div (kn_w, nfft_f)
cos_t = Cos (theta)
sin_t = Sin (theta)
w_row = Unsqueeze (w, ax0)
two_k = Mul (k, two)
is_dc = Equal (k, zero)
is_nyq = Equal (two_k, nfft)
edge = Or (is_dc, is_nyq)
c_one = Constant <value_float: float = 1.0> ()
c_two = Constant <value_float: float = 2.0> ()
c_vec = Where (edge, c_one, c_two)
c_col = Unsqueeze (c_vec, ax1)
norm_f = Cast <to: int = 1> (norm_i)
sqrt_n = Sqrt (nfft_f)
sqrt_n_m1 = Sub (sqrt_n, c_one)
extra = Mul (norm_f, sqrt_n_m1)
fac = Add (c_one, extra)
inv_scale = Div (fac, nfft_f)
cw = Mul (c_col, w_row)
cw_s = Mul (cw, inv_scale)
re_basis = Mul (cw_s, cos_t)
im_pos = Mul (cw_s, sin_t)
im_basis = Neg (im_pos)
synth = Concat <axis: int = 0> (re_basis, im_basis)
z4 = Transpose <perm: ints = [0, 2, 3, 1]> (spec)
z_shape = Constant <value_ints: ints = [0, 0, -1]> ()
z = Reshape (z4, z_shape)
frames = MatMul (z, synth)
spec_shape = Shape (spec)
t_idx = Constant <value_ints: ints = [2]> ()
t_1d = Gather <axis: int = 0> (spec_shape, t_idx)
nb_1d = Gather <axis: int = 0> (spec_shape, ax0)
t_s = Squeeze (t_1d)
t_range = Range (zero, t_s, one)
t_starts = Mul (t_range, hop)
starts_col = Unsqueeze (t_starts, ax1)
idx = Add (starts_col, n_row)
t_m1 = Sub (t_s, one)
hop_span = Mul (hop, t_m1)
l_full = Add (nfft, hop_span)
l_full_1d = Unsqueeze (l_full, ax0)
out_shape = Concat <axis: int = 0> (nb_1d, l_full_1d)
zero_f = Constant <value_float: float = 0.0> ()
zeros2 = Expand (zero_f, out_shape)
flat2 = Constant <value_ints: ints = [0, -1]> ()
frames_flat = Reshape (frames, flat2)
idx_row_shape = Constant <value_ints: ints = [1, -1]> ()
idx_row = Reshape (idx, idx_row_shape)
frames_shape = Shape (frames_flat)
idx_exp = Expand (idx_row, frames_shape)
y_full = ScatterElements <axis: int = 1, reduction: string = "add"> (zeros2, idx_exp, frames_flat)
w2 = Mul (w, w)
w2_row = Unsqueeze (w2, ax0)
tn_shape = Concat <axis: int = 0> (t_1d, nfft_1d)
w2_tile = Expand (w2_row, tn_shape)
w2_flat = Reshape (w2_tile, neg_one_1d)
idx_flat = Reshape (idx, neg_one_1d)
zeros1 = Expand (zero_f, l_full_1d)
env = ScatterElements <axis: int = 0, reduction: string = "add"> (zeros1, idx_flat, w2_flat)
y_norm = Div (y_full, env)
start_s = Mul (center_i, half)
end_s = Sub (l_full, start_s)
start_1d = Unsqueeze (start_s, ax0)
end_1d = Unsqueeze (end_s, ax0)
output = Slice (y_norm, start_1d, end_1d, ax1)
"""


def istft_function(has_window=False, opset=OPSET):
    """The ``ai.onnxsim::ISTFT`` ``FunctionProto``.

    Like the C++ builder, the formal inputs are always ``(spec, window)``;
    ``has_window=False`` synthesises a rectangular window and leaves
    ``window`` unreferenced, so a call site may omit it. ``opset`` is the
    default-domain version the function imports; ONNX requires it to equal the
    enclosing model's, so :func:`onnxsim.attach_istft_function` passes that.
    """
    from onnx import parser

    body = HEAD + (WINDOW_FROM_INPUT if has_window else WINDOW_ONES) + TAIL
    return parser.parse_function(
        f"""<domain: "{DOMAIN}", opset_import: ["" : {opset}]>
        ISTFT <n_fft, hop_length, normalized, center> (spec, window) => (output) {{
        {body}
        }}"""
    )

# SPDX-License-Identifier: Apache-2.0
"""Export a trained 3D Gaussian Splatting scene to ONNX.

A splat scene is not a neural network: it is a table of Gaussians plus a
renderer, and the renderer is normally a fused CUDA kernel (``gsplat``,
`InstantGS <https://github.com/jonggul2/InstantGS>`_, the original
``diff-gaussian-rasterization``) that no ONNX exporter can trace. This module
writes the renderer out in standard ONNX operators instead, with the scene's
Gaussians as initializers:

* :func:`load_splat_ply` reads the ``.ply`` those tools save, including
  InstantGS's int8 spherical harmonics with one exponent per 32 Gaussians;
* :func:`export_splat_projection` emits camera -> 2D Gaussians (centre,
  covariance, colour, opacity, depth order), for a renderer that draws them;
* :func:`export_splat_renderer` emits camera -> finished image.

The image model follows InstantGS's rasterizer: 16x8 tiles, a 0.1 pixel^2
filter variance with the matching opacity compensation, a 1/256 alpha cutoff,
and ``compact_box_mult``, which decides the tiles a Gaussian is drawn in. It
computes in float32 (float64 for the transmittance prefix sum) where InstantGS
uses half floats, approximate reciprocals and an early exit once a pixel's
transmittance reaches 1/8192, so images agree closely rather than bit for bit.
It is a reference renderer: every (Gaussian, tile) pair materializes 128 pixel
values, one row of tiles at a time, with none of the CUDA kernel's early exit. See ``docs/gaussian-splatting.md``.
"""

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import onnx
from onnx import numpy_helper, parser

__all__ = [
    "SplatScene",
    "export_splat_projection",
    "export_splat_renderer",
    "load_splat_ply",
]

_OPSET = 21  # blocked DequantizeLinear
_IR_VERSION = 10

TILE_W, TILE_H = 16, 8
_EXPONENT_BLOCK = 32
_NEAR = 0.2
_FRUSTUM_GUARD = 1.3
_FILTER_VARIANCE = 0.1
_DETERMINANT_FLOOR = 1e-6
_HALF_LOG2E = 0.5 * 1.4426950408889634

_PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "<i2", "int16": "<i2", "ushort": "<u2", "uint16": "<u2",
    "int": "<i4", "int32": "<i4", "uint": "<u4", "uint32": "<u4",
    "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
}  # fmt: skip


@dataclass
class SplatScene:
    """Raw (pre-activation) parameters of ``N`` Gaussians.

    ``scaling`` is a natural log, ``opacity`` a logit, ``rotation`` an
    unnormalized scalar-first quaternion. ``sh_rest`` is ``[N, 3, K]`` with
    ``K`` = 0, 3, 8 or 15: float values, or int8 codes when
    ``sh_rest_exponent`` (int8, ``[ceil(N / 32), 3, K]``) is given.
    """

    xyz: np.ndarray
    scaling: np.ndarray
    rotation: np.ndarray
    opacity: np.ndarray
    sh_dc: np.ndarray
    sh_rest: np.ndarray
    sh_rest_exponent: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        n = len(self.xyz)
        if n == 0:
            raise ValueError("a splat scene needs at least one Gaussian")
        for name, shape in (
            ("xyz", (n, 3)),
            ("scaling", (n, 3)),
            ("rotation", (n, 4)),
            ("opacity", (n,)),
            ("sh_dc", (n, 3)),
        ):
            value = np.asarray(getattr(self, name), dtype=np.float32)
            if value.shape != shape:
                raise ValueError(f"{name} must have shape {shape}, got {value.shape}")
            setattr(self, name, value)
        rest = np.asarray(self.sh_rest)
        if rest.ndim != 3 or rest.shape[:2] != (n, 3) or rest.shape[2] not in _DEGREES:
            raise ValueError(
                f"sh_rest must have shape ({n}, 3, K) with K in "
                f"{sorted(_DEGREES)}, got {rest.shape}"
            )
        if self.sh_rest_exponent is None:
            self.sh_rest = rest.astype(np.float32, copy=False)
            return
        exponent = np.asarray(self.sh_rest_exponent)
        blocks = (n + _EXPONENT_BLOCK - 1) // _EXPONENT_BLOCK
        if exponent.shape != (blocks, 3, rest.shape[2]):
            raise ValueError(
                f"sh_rest_exponent must have shape {(blocks, 3, rest.shape[2])}, "
                f"got {exponent.shape}"
            )
        if rest.dtype != np.int8 or exponent.dtype != np.int8:
            raise ValueError("quantized sh_rest and its exponents must be int8")

    def __len__(self) -> int:
        return len(self.xyz)

    @property
    def sh_degree(self) -> int:
        return _DEGREES[self.sh_rest.shape[2]]


_DEGREES = {0: 0, 3: 1, 8: 2, 15: 3}


def _read_ply(path: str) -> Dict[str, np.ndarray]:
    elements: List[Tuple[str, int, List[Tuple[str, str]]]] = []
    with open(path, "rb") as f:
        if f.readline(4096).strip() != b"ply":
            raise ValueError(f"{path}: not a PLY file")
        if f.readline(4096).split() != [b"format", b"binary_little_endian", b"1.0"]:
            raise ValueError(f"{path}: only binary_little_endian PLY is supported")
        while True:
            line = f.readline(4096)
            words = line.decode("ascii", "replace").split()
            if words == ["end_header"]:
                break
            if words[:1] in (["comment"], ["obj_info"]):
                continue
            if len(words) == 3 and words[0] == "element" and words[2].isdigit():
                elements.append((words[1], int(words[2]), []))
            elif (
                len(words) == 3
                and words[0] == "property"
                and words[1] in _PLY_TYPES
                and elements
            ):
                elements[-1][2].append((words[2], _PLY_TYPES[words[1]]))
            else:
                raise ValueError(f"{path}: unsupported PLY header line {line[:80]!r}")
        out = {}
        for name, count, properties in elements:
            data = np.fromfile(f, dtype=np.dtype(properties), count=count)
            if len(data) != count:
                raise ValueError(
                    f"{path}: truncated, element {name!r} has {len(data)} of {count} rows"
                )
            out[name] = data
    return out


def load_splat_ply(path: Union[str, "os.PathLike[str]"]) -> SplatScene:
    """Read a scene saved by InstantGS or any tool using the 3DGS PLY layout."""
    path = os.fspath(path)
    elements = _read_ply(path)
    vertex = elements.get("vertex")
    if vertex is None:
        raise ValueError(f"{path}: no 'vertex' element")

    def columns(data: np.ndarray, names: Sequence[str]) -> np.ndarray:
        missing = [name for name in names if name not in (data.dtype.names or ())]
        if missing:
            raise ValueError(f"{path}: not a Gaussian splat PLY, missing {missing}")
        return np.stack([data[name] for name in names], axis=1)

    n = len(vertex)
    rest_count = sum(name.startswith("f_rest_") for name in vertex.dtype.names or ())
    if rest_count % 3 or rest_count // 3 not in _DEGREES:
        raise ValueError(f"{path}: unexpected number of f_rest properties {rest_count}")
    names = [f"f_rest_{i}" for i in range(rest_count)]
    k = rest_count // 3
    exponent = None
    if k:
        rest = columns(vertex, names).reshape(n, 3, k)
        if rest.dtype == np.int8:
            if "f_rest_exponent" not in elements:
                raise ValueError(f"{path}: int8 f_rest without 'f_rest_exponent'")
            exponent = columns(elements["f_rest_exponent"], names).reshape(-1, 3, k)
    else:
        rest = np.zeros((n, 3, 0), np.float32)
    return SplatScene(
        xyz=columns(vertex, ["x", "y", "z"]),
        scaling=columns(vertex, [f"scale_{i}" for i in range(3)]),
        rotation=columns(vertex, [f"rot_{i}" for i in range(4)]),
        opacity=columns(vertex, ["opacity"])[:, 0],
        sh_dc=columns(vertex, [f"f_dc_{i}" for i in range(3)]),
        sh_rest=rest,
        sh_rest_exponent=exponent,
    )


class _Constants:
    """Initializers referenced from the text body, small ones shared by value."""

    def __init__(self) -> None:
        self.tensors: Dict[str, onnx.TensorProto] = {}

    def add(self, name: str, value: np.ndarray) -> str:
        self.tensors[name] = numpy_helper.from_array(value, name)
        return name

    def f(self, *values: float) -> str:
        return self._small("f", np.array(values, np.float32))

    def i(self, *values: int) -> str:
        return self._small("i", np.array(values, np.int64))

    def _small(self, kind: str, value: np.ndarray) -> str:
        name = f"c{kind}_" + "_".join(
            repr(v).replace("-", "m").replace(".", "p").replace("+", "")
            for v in value.tolist()
        )
        return self.add(name, value)


def _sh_text(c: _Constants, scene: SplatScene) -> str:
    """rgb [N, 3] from SH, viewed along xyz - camera centre."""
    c.add("sh_base", (0.28209479177387814 * scene.sh_dc + 0.5).astype(np.float32))
    degree = scene.sh_degree
    if degree == 0:
        return "rgb = Relu(sh_base)\n"
    c1 = 0.4886025119029199
    terms = [("y", -c1), ("z", c1), ("x", -c1)]
    body = f"""
        delta = Sub(xyz, centre)
        delta_len = ReduceL2<keepdims=1>(delta, {c.i(1)})
        dir = Div(delta, delta_len)
        x, y, z = Split<axis=1, num_outputs=3>(dir)
    """
    if degree >= 2:
        body += f"""
        xx = Mul(x, x)
        yy = Mul(y, y)
        zz = Mul(z, z)
        xy = Mul(x, y)
        yz = Mul(y, z)
        xz = Mul(x, z)
        r2 = Add(xx, yy)
        two_zz = Mul(zz, {c.f(2)})
        b5 = Sub(two_zz, r2)
        b7 = Sub(xx, yy)
        """
        a = 1.0925484305920792
        terms += [
            ("xy", a),
            ("yz", -a),
            ("b5", 0.31539156525252005),
            ("xz", -a),
            ("b7", 0.5462742152960396),
        ]
    if degree >= 3:
        body += f"""
        xx3 = Mul(xx, {c.f(3)})
        yy3 = Mul(yy, {c.f(3)})
        zz4 = Mul(zz, {c.f(4)})
        r23 = Mul(r2, {c.f(3)})
        t8 = Sub(xx3, yy)
        t10 = Sub(zz4, r2)
        t11 = Sub(two_zz, r23)
        t14 = Sub(xx, yy3)
        b8 = Mul(y, t8)
        b9 = Mul(xy, z)
        b10 = Mul(y, t10)
        b11 = Mul(z, t11)
        b12 = Mul(x, t10)
        b13 = Mul(z, b7)
        b14 = Mul(x, t14)
        """
        s3, s1 = 0.5900435899266435, 0.4570457994644658
        terms += [
            ("b8", -s3),
            ("b9", 2.890611442640554),
            ("b10", -s1),
            ("b11", 0.3731763325901154),
            ("b12", -s1),
            ("b13", 1.445305721320277),
            ("b14", -s3),
        ]
    c.add("sh_norm", np.array([v for _, v in terms], np.float32))
    if scene.sh_rest_exponent is None:
        c.add("sh_rest", scene.sh_rest)
    else:
        # One step per 32 Gaussians and coefficient is ONNX's blocked quantization.
        # The codes stay int8 in the file, and onnxsim.simplify does not fold them.
        c.add("sh_codes", scene.sh_rest)
        c.add("sh_steps", np.ldexp(np.float32(1), scene.sh_rest_exponent.astype(int)))
        body += f"""
        sh_rest = DequantizeLinear<axis=0, block_size={_EXPONENT_BLOCK}>(sh_codes, sh_steps)
        """
    return (
        body
        + f"""
        basis_raw = Concat<axis=1>({", ".join(name for name, _ in terms)})
        basis = Mul(basis_raw, sh_norm)
        basis_col = Unsqueeze(basis, {c.i(2)})
        sh_col = MatMul(sh_rest, basis_col)
        sh_view = Squeeze(sh_col, {c.i(2)})
        rgb_signed = Add(sh_base, sh_view)
        rgb = Relu(rgb_signed)
    """
    )


def _projection_text(c: _Constants, scene: SplatScene, width: int, height: int) -> str:
    """Everything per Gaussian. ``valid`` marks the ones that are drawn."""
    c.add("xyz", scene.xyz)
    c.add("scaling", scene.scaling)
    c.add("rotation", scene.rotation)
    c.add("opacity_logit", scene.opacity)
    size = c.f(width, height)
    return f"""
        # camera
        rot_view = Slice(view, {c.i(0, 0)}, {c.i(3, 3)}, {c.i(0, 1)})
        trans_col = Slice(view, {c.i(0, 3)}, {c.i(3, 4)}, {c.i(0, 1)})
        rot_view_t = Transpose<perm=[1, 0]>(rot_view)
        trans = Transpose<perm=[1, 0]>(trans_col)
        centre_neg = MatMul(trans, rot_view)
        centre = Neg(centre_neg)
        two_tan = Mul(tan_half_fov, {c.f(2)})
        focal = Div({size}, two_tan)
        guard = Mul(tan_half_fov, {c.f(_FRUSTUM_GUARD)})
        guard_neg = Neg(guard)

        # centre
        p_rot = MatMul(xyz, rot_view_t)
        p_view = Add(p_rot, trans)
        p_xy = Slice(p_view, {c.i(0)}, {c.i(2)}, {c.i(1)})
        depth_col = Slice(p_view, {c.i(2)}, {c.i(3)}, {c.i(1)})
        depth = Squeeze(depth_col, {c.i(1)})
        in_front_col = Greater(depth_col, {c.f(_NEAR)})
        z_col = Where(in_front_col, depth_col, {c.f(1)})
        ratio = Div(p_xy, z_col)
        offset2d = Mul(ratio, focal)
        mean2d = Add(offset2d, {c.f((width - 1) / 2, (height - 1) / 2)})

        # 3D covariance factor: rotation * scale
        scale = Exp(scaling)
        quat_len = ReduceL2<keepdims=1>(rotation, {c.i(1)})
        quat_len_safe = Max(quat_len, {c.f(1e-12)})
        quat = Div(rotation, quat_len_safe)
        qw, qx, qy, qz = Split<axis=1, num_outputs=4>(quat)
        qxx = Mul(qx, qx)
        qyy = Mul(qy, qy)
        qzz = Mul(qz, qz)
        qxy = Mul(qx, qy)
        qxz = Mul(qx, qz)
        qyz = Mul(qy, qz)
        qwx = Mul(qw, qx)
        qwy = Mul(qw, qy)
        qwz = Mul(qw, qz)
        h00 = Add(qyy, qzz)
        h11 = Add(qxx, qzz)
        h22 = Add(qxx, qyy)
        r01 = Sub(qxy, qwz)
        r10 = Add(qxy, qwz)
        r02 = Add(qxz, qwy)
        r20 = Sub(qxz, qwy)
        r12 = Sub(qyz, qwx)
        r21 = Add(qyz, qwx)
        r00 = Sub({c.f(0.5)}, h00)
        r11 = Sub({c.f(0.5)}, h11)
        r22 = Sub({c.f(0.5)}, h22)
        half_rot = Concat<axis=1>(r00, r01, r02, r10, r11, r12, r20, r21, r22)
        half_rot33 = Reshape(half_rot, {c.i(-1, 3, 3)})
        rot33 = Mul(half_rot33, {c.f(2)})
        scale_row = Unsqueeze(scale, {c.i(1)})
        factor3d = Mul(rot33, scale_row)

        # 2D covariance: J = focal / z * [I | -clamped ratio], times the view rotation
        ratio_low = Max(ratio, guard_neg)
        ratio_clamped = Min(ratio_low, guard)
        ratio_col = Unsqueeze(ratio_clamped, {c.i(2)})
        rot_xy = Slice(rot_view, {c.i(0)}, {c.i(2)}, {c.i(0)})
        rot_z = Slice(rot_view, {c.i(2)}, {c.i(3)}, {c.i(0)})
        tilt = Mul(ratio_col, rot_z)
        jac_dir = Sub(rot_xy, tilt)
        jac_scale = Div(focal, z_col)
        jac_scale_col = Unsqueeze(jac_scale, {c.i(2)})
        jac_world = Mul(jac_dir, jac_scale_col)
        factor2d = MatMul(jac_world, factor3d)
        u0 = Gather<axis=1>(factor2d, {c.add("i0", np.array(0, np.int64))})
        u1 = Gather<axis=1>(factor2d, {c.add("i1", np.array(1, np.int64))})
        u00 = Mul(u0, u0)
        u01 = Mul(u0, u1)
        u11 = Mul(u1, u1)
        sxx_raw = ReduceSum<keepdims=0>(u00, {c.i(1)})
        sxy = ReduceSum<keepdims=0>(u01, {c.i(1)})
        syy_raw = ReduceSum<keepdims=0>(u11, {c.i(1)})
        sxy2 = Mul(sxy, sxy)
        diag_raw = Mul(sxx_raw, syy_raw)
        det_raw = Sub(diag_raw, sxy2)
        det_floor = Max(det_raw, {c.f(_DETERMINANT_FLOOR)})
        sxx = Add(sxx_raw, {c.f(_FILTER_VARIANCE)})
        syy = Add(syy_raw, {c.f(_FILTER_VARIANCE)})
        diag = Mul(sxx, syy)
        det = Sub(diag, sxy2)
        det_ok = Greater(det, {c.f(0)})
        det_safe = Where(det_ok, det, {c.f(1)})

        # opacity, dimmed by the area the filter variance adds
        opacity_peak = Sigmoid(opacity_logit)
        area_ratio = Div(det_floor, det_safe)
        dimming = Sqrt(area_ratio)
        opacity_all = Mul(opacity_peak, dimming)
        bright = GreaterOrEqual(opacity_all, {c.f(1 / 256)})
        in_front = Squeeze(in_front_col, {c.i(1)})
        front_ok = And(in_front, det_ok)
        valid = And(front_ok, bright)
        {_sh_text(c, scene)}
    """


def _raster_text(
    c: _Constants,
    width: int,
    height: int,
    compact_box_mult: float,
    background: Sequence[float],
) -> str:
    cols, rows = (width + TILE_W - 1) // TILE_W, (height + TILE_H - 1) // TILE_H
    pixels = TILE_W * TILE_H
    grid = c.f(cols, rows)
    tile_size = c.f(TILE_W, TILE_H)
    c.add("px", np.tile(np.arange(TILE_W, dtype=np.float32), TILE_H))
    c.add("py", np.repeat(np.arange(TILE_H, dtype=np.float32), TILE_W))
    c.add("zero_ln", np.zeros((1, pixels), np.float64))
    c.add("zero_lit", np.zeros((1, pixels, 3), np.float64))
    c.add("no_tile_pairs", np.zeros(cols * rows, np.int64))
    c.add("tile_rows", np.array(rows, np.int64))
    c.add("always", np.array(True))
    c.add("one_f64", np.array(1, np.float64))
    c.add("axis0", np.array(0, np.int64))
    c.add("background", np.asarray(background, np.float32))
    return f"""
        # Tile rectangle of the ellipse q(d) <= compact_box_mult * log2(256 opacity),
        # q in log2 units.
        opacity_safe = Where(valid, opacity_all, {c.f(1)})
        opacity256 = Mul(opacity_safe, {c.f(256)})
        ln_full = Log(opacity256)
        t_scale = Mul(ln_full, {c.f(2 * _HALF_LOG2E * compact_box_mult)})
        ln_to_var = Mul(ln_full, {c.f(2 * compact_box_mult)})
        rx2 = Mul(ln_to_var, sxx)
        ry2 = Mul(ln_to_var, syy)
        r2_xy = Stack2(rx2, ry2)
        radius = Sqrt(r2_xy)
        lo_px = Sub(mean2d, radius)
        hi_px = Add(mean2d, radius)
        lo_t = Div(lo_px, {tile_size})
        hi_t = Div(hi_px, {tile_size})
        lo_floor = Floor(lo_t)
        hi_floor = Floor(hi_t)
        hi_next = Add(hi_floor, {c.f(1)})
        lo_pos = Max(lo_floor, {c.f(0)})
        hi_pos = Max(hi_next, {c.f(0)})
        rect_lo_all = Min(lo_pos, {grid})
        rect_hi_all = Min(hi_pos, {grid})
        rect_all = Sub(rect_hi_all, rect_lo_all)
        rect_min = ReduceMin<keepdims=0>(rect_all, {c.i(1)})
        on_screen = Greater(rect_min, {c.f(0)})
        drawn = And(valid, on_screen)

        # Drawn Gaussians, front to back.
        drawn_nz = NonZero(drawn)
        drawn_idx = Squeeze(drawn_nz, {c.i(0)})
        drawn_depth = Gather<axis=0>(depth, drawn_idx)
        drawn_count = Shape(drawn_idx)
        sorted_depth, by_depth = TopK<axis=0, largest=0, sorted=1>(drawn_depth, drawn_count)
        splat = Gather<axis=0>(drawn_idx, by_depth)

        # One row per (Gaussian, tile of its rectangle).
        rect_lo_f = Gather<axis=0>(rect_lo_all, splat)
        rect_f = Gather<axis=0>(rect_all, splat)
        rect = Cast<to=7>(rect_f)
        rect_w_col, rect_h_col = Split<axis=1, num_outputs=2>(rect)
        rect_w = Squeeze(rect_w_col, {c.i(1)})
        rect_h = Squeeze(rect_h_col, {c.i(1)})
        per_splat = Mul(rect_w, rect_h)
        first_pair = CumSum<exclusive=1>(per_splat, axis0)
        total = ReduceSum<keepdims=1>(per_splat, {c.i(0)})
        marks_zero = ConstantOfShape<value = int64[1] {{0}}>(total)
        marks_one = ConstantOfShape<value = int64[1] {{1}}>(drawn_count)
        first_pair_nd = Unsqueeze(first_pair, {c.i(1)})
        marks = ScatterND(marks_zero, first_pair_nd, marks_one)
        rank1 = CumSum(marks, axis0)
        rank = Sub(rank1, {c.i(1)})
        total_s = Squeeze(total, {c.i(0)})
        pair_no = Range(axis0, total_s, i1)
        pair_first = Gather<axis=0>(first_pair, rank)
        local = Sub(pair_no, pair_first)
        pair_w = Gather<axis=0>(rect_w, rank)
        local_y = Div(local, pair_w)
        local_x = Mod(local, pair_w)
        local_xy = Stack2(local_x, local_y)
        local_xy_f = Cast<to=1>(local_xy)
        pair_lo = Gather<axis=0>(rect_lo_f, rank)
        tile_xy = Add(pair_lo, local_xy_f)

        # Gaussian terms, one row per Gaussian in depth order.
        s_mean = Gather<axis=0>(mean2d, splat)
        s_sxx = Gather<axis=0>(sxx, splat)
        s_sxy = Gather<axis=0>(sxy, splat)
        s_syy = Gather<axis=0>(syy, splat)
        s_det = Gather<axis=0>(det, splat)
        s_k = Div({c.f(_HALF_LOG2E)}, s_det)
        qa = Mul(s_syy, s_k)
        qc = Mul(s_sxx, s_k)
        qb_pos = Mul(s_sxy, s_k)
        qb = Neg(qb_pos)
        qb2 = Mul(qb, {c.f(2)})
        s_opacity = Gather<axis=0>(opacity_all, splat)
        s_opacity_cap = Min(s_opacity, {c.f(255 / 256)})
        s_ln = Log(s_opacity_cap)
        s_peak = Mul(s_ln, {c.f(2 * _HALF_LOG2E)})
        s_t = Gather<axis=0>(t_scale, splat)
        s_rgb = Gather<axis=0>(rgb, splat)

        # Keep pairs whose tile box meets the ellipse: the minimum of q over the box.
        a_ = Gather<axis=0>(qa, rank)
        b_ = Gather<axis=0>(qb, rank)
        c_ = Gather<axis=0>(qc, rank)
        t_ = Gather<axis=0>(s_t, rank)
        p_mean = Gather<axis=0>(s_mean, rank)
        tile_org = Mul(tile_xy, {tile_size})
        org = Sub(tile_org, p_mean)
        end = Add(org, {tile_size})
        x0c, y0c = Split<axis=1, num_outputs=2>(org)
        x1c, y1c = Split<axis=1, num_outputs=2>(end)
        x0 = Squeeze(x0c, {c.i(1)})
        y0 = Squeeze(y0c, {c.i(1)})
        x1 = Squeeze(x1c, {c.i(1)})
        y1 = Squeeze(y1c, {c.i(1)})
        b_neg = Neg(b_)
        dydx = Div(b_neg, c_)
        dxdy = Div(b_neg, a_)
        b2 = Mul(b_, {c.f(2)})
        {_edge_min("ex0", "x0", "dydx", "y0", "y1", "a_", "c_")}
        {_edge_min("ex1", "x1", "dydx", "y0", "y1", "a_", "c_")}
        {_edge_min("ey0", "y0", "dxdy", "x0", "x1", "c_", "a_")}
        {_edge_min("ey1", "y1", "dxdy", "x0", "x1", "c_", "a_")}
        q_min = Min(ex0, ex1, ey0, ey1)
        touches_edge = LessOrEqual(q_min, t_)
        org_max = ReduceMax<keepdims=0>(org, {c.i(1)})
        end_min = ReduceMin<keepdims=0>(end, {c.i(1)})
        after_org = LessOrEqual(org_max, {c.f(0)})
        before_end = GreaterOrEqual(end_min, {c.f(0)})
        holds_mean = And(after_org, before_end)
        touches = Or(touches_edge, holds_mean)
        kept_nz = NonZero(touches)
        kept = Squeeze(kept_nz, {c.i(0)})

        # Order by tile, then depth.
        kept_count = Shape(kept)
        kept_xy_f = Gather<axis=0>(tile_xy, kept)
        kept_xy = Cast<to=7>(kept_xy_f)
        kept_tile_2 = Mul(kept_xy, {c.i(1, cols)})
        kept_tile = ReduceSum<keepdims=0>(kept_tile_2, {c.i(1)})
        kept_count_s = Squeeze(kept_count, {c.i(0)})
        kept_no = Range(axis0, kept_count_s, i1)
        tile_key = Mul(kept_tile, kept_count)
        key = Add(tile_key, kept_no)
        sorted_key, by_tile = TopK<axis=0, largest=0, sorted=1>(key, kept_count)
        order = Gather<axis=0>(kept, by_tile)
        o_rank = Gather<axis=0>(rank, order)
        o_tile = Gather<axis=0>(kept_tile, by_tile)

        # Composite one row of tiles per iteration, so that only that row's pairs
        # hold their 128 pixel values at a time.
        o_org = Gather<axis=0>(org, order)
        kept_ones = ConstantOfShape<value = int64[1] {{1}}>(kept_count)
        tile_pairs = ScatterElements<axis=0, reduction="add">(no_tile_pairs, kept_tile, kept_ones)
        tile_end = CumSum(tile_pairs, axis0)
        tile_begin = Sub(tile_end, tile_pairs)
        all_rows = Loop<body = tile_row (int64 row, bool go) => (bool go_on, float[{cols}, {pixels}, 3] row_out) {{
            go_on = Identity(go)
            row_1 = Unsqueeze(row, {c.i(0)})
            row_tile = Mul(row_1, {c.i(cols)})
            next_tile = Add(row_tile, {c.i(cols)})
            begins = Slice(tile_begin, row_tile, next_tile, {c.i(0)})
            ends = Slice(tile_end, row_tile, next_tile, {c.i(0)})
            begin = Slice(begins, {c.i(0)}, {c.i(1)}, {c.i(0)})
            stop = Slice(ends, {c.i(cols - 1)}, {c.i(cols)}, {c.i(0)})
            first = Sub(begins, begin)
            last = Sub(ends, begin)
            w_rank = Slice(o_rank, begin, stop, {c.i(0)})
            w_org = Slice(o_org, begin, stop, {c.i(0)})
            w_tile_all = Slice(o_tile, begin, stop, {c.i(0)})
            w_tile = Sub(w_tile_all, row_tile)

            # alpha
            ox, oy = Split<axis=1, num_outputs=2>(w_org)
            dx = Add(ox, px)
            dy = Add(oy, py)
            oa_1 = Gather<axis=0>(qa, w_rank)
            ob_1 = Gather<axis=0>(qb2, w_rank)
            oc_1 = Gather<axis=0>(qc, w_rank)
            op_1 = Gather<axis=0>(s_peak, w_rank)
            oa = Unsqueeze(oa_1, {c.i(1)})
            ob = Unsqueeze(ob_1, {c.i(1)})
            oc = Unsqueeze(oc_1, {c.i(1)})
            op = Unsqueeze(op_1, {c.i(1)})
            adx = Mul(oa, dx)
            bdy = Mul(ob, dy)
            qx_ = Add(adx, bdy)
            qxx_ = Mul(qx_, dx)
            cdy = Mul(oc, dy)
            qyy_ = Mul(cdy, dy)
            q = Add(qxx_, qyy_)
            power = Sub(op, q)
            alpha_ln = Mul(power, {c.f(0.6931471805599453)})
            alpha_all = Exp(alpha_ln)
            seen = GreaterOrEqual(power, {c.f(-8)})
            alpha = Where(seen, alpha_all, {c.f(0)})

            # Sums over a tile's pairs are differences of prefix sums over the row,
            # in float64. Not ScatterND(reduction="add"): onnxruntime's CPU kernel
            # (1.29) races on repeated indices and drops updates.
            alpha_d = Cast<to=11>(alpha)
            through = Sub(one_f64, alpha_d)
            ln_through = Log(through)
            ln_end = Concat<axis=0>(ln_through, zero_ln)
            ln_prefix = CumSum<exclusive=1>(ln_end, axis0)
            ln_first = Gather<axis=0>(ln_prefix, first)
            ln_last = Gather<axis=0>(ln_prefix, last)
            ln_start = Gather<axis=0>(ln_first, w_tile)
            w_count = Sub(stop, begin)
            ln_pairs = Slice(ln_prefix, {c.i(0)}, w_count, {c.i(0)})
            ln_before = Sub(ln_pairs, ln_start)
            before_d = Exp(ln_before)
            before = Cast<to=1>(before_d)
            weight = Mul(before, alpha)
            weight_c = Unsqueeze(weight, {c.i(2)})
            w_rgb = Gather<axis=0>(s_rgb, w_rank)
            w_rgb_c = Unsqueeze(w_rgb, {c.i(1)})
            lit = Mul(weight_c, w_rgb_c)
            lit_d = Cast<to=11>(lit)
            lit_end = Concat<axis=0>(lit_d, zero_lit)
            lit_prefix = CumSum<exclusive=1>(lit_end, axis0)
            lit_first = Gather<axis=0>(lit_prefix, first)
            lit_last = Gather<axis=0>(lit_prefix, last)
            tile_rgb_d = Sub(lit_last, lit_first)
            tile_rgb = Cast<to=1>(tile_rgb_d)
            tile_ln = Sub(ln_last, ln_first)
            tile_through_d = Exp(tile_ln)
            tile_through = Cast<to=1>(tile_through_d)
            tile_through_c = Unsqueeze(tile_through, {c.i(2)})
            backdrop = Mul(tile_through_c, background)
            row_out = Add(tile_rgb, backdrop)
        }}>(tile_rows, always)

        # Tiles to CHW.
        grid5 = Reshape(all_rows, {c.i(rows, cols, TILE_H, TILE_W, 3)})
        chw5 = Transpose<perm=[4, 0, 2, 1, 3]>(grid5)
        padded = Reshape(chw5, {c.i(3, rows * TILE_H, cols * TILE_W)})
        cropped = Slice(padded, {c.i(0, 0)}, {c.i(height, width)}, {c.i(1, 2)})
        image = Clip(cropped, zero_s, one_s)
    """


def _edge_min(out: str, fixed: str, slope: str, lo: str, hi: str, own: str, other: str):
    """Minimum of q along one box edge: ``fixed`` held, the other coordinate free."""
    return f"""
        {out}_free = Mul({fixed}, {slope})
        {out}_low = Max({out}_free, {lo})
        {out}_v = Min({out}_low, {hi})
        {out}_own = Mul({own}, {fixed})
        {out}_cross = Mul(b2, {out}_v)
        {out}_u = Add({out}_own, {out}_cross)
        {out}_uu = Mul({out}_u, {fixed})
        {out}_other = Mul({other}, {out}_v)
        {out}_vv = Mul({out}_other, {out}_v)
        {out} = Add({out}_uu, {out}_vv)
    """


def _build(name: str, c: _Constants, body: str, outputs: str) -> onnx.ModelProto:
    lines = []
    for line in body.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "= Stack2(" in line:
            # A pair of 1-D tensors as the columns of an [N, 2] one.
            out, args = line.split(" = Stack2(")
            a, b = args.rstrip(")").split(", ")
            axis = c.i(1)
            lines.append(f"{out}_a = Unsqueeze({a}, {axis})")
            lines.append(f"{out}_b = Unsqueeze({b}, {axis})")
            line = f"{out} = Concat<axis=1>({out}_a, {out}_b)"
        lines.append(line)
    text = "\n".join(lines)
    model = parser.parse_model(
        f'<ir_version: {_IR_VERSION}, opset_import: ["" : {_OPSET}], '
        f'producer_name: "onnxsim.gaussian_splat_export">\n'
        f"{name} (float[4, 4] view, float[2] tan_half_fov) => ({outputs}) {{\n{text}\n}}"
    )
    model.graph.initializer.extend(c.tensors.values())
    return model


def _check_size(width: int, height: int) -> None:
    if width < 1 or height < 1:
        raise ValueError(f"image size must be positive, got {width}x{height}")


def export_splat_projection(
    scene: SplatScene, width: int, height: int
) -> onnx.ModelProto:
    """Camera -> 2D Gaussians, for a renderer that draws the splats itself.

    Inputs of the model:

    * ``view`` ``float[4, 4]``: world-to-camera matrix acting on column vectors
      (the transpose of 3DGS's ``world_view_transform``), +z forward;
    * ``tan_half_fov`` ``float[2]``: tan of half the horizontal and vertical
      field of view.

    Outputs, one row per Gaussian: ``mean2d`` (pixels, pixel centres at
    integers), ``cov2d`` (xx, xy, yy, including the filter variance), ``rgb``,
    ``opacity`` (0 for a Gaussian that is not drawn), ``depth``, and
    ``order``, the Gaussian indices from front to back.
    """
    _check_size(width, height)
    c = _Constants()
    body = _projection_text(c, scene, width, height)
    axis = c.i(1)
    body += f"""
        cov_a = Unsqueeze(sxx, {axis})
        cov_b = Unsqueeze(sxy, {axis})
        cov_c = Unsqueeze(syy, {axis})
        cov2d = Concat<axis=1>(cov_a, cov_b, cov_c)
        opacity = Where(valid, opacity_all, {c.f(0)})
        order_depth, order = TopK<axis=0, largest=0, sorted=1>(depth, {c.i(len(scene))})
    """
    n = len(scene)
    return _build(
        "splat_projection",
        c,
        body,
        f"float[{n}, 2] mean2d, float[{n}, 3] cov2d, float[{n}, 3] rgb, "
        f"float[{n}] opacity, float[{n}] depth, int64[{n}] order",
    )


def export_splat_renderer(
    scene: SplatScene,
    width: int,
    height: int,
    *,
    compact_box_mult: float = 1.0,
    background: Sequence[float] = (0.0, 0.0, 0.0),
) -> onnx.ModelProto:
    """Camera -> ``image`` ``float[3, height, width]`` in ``[0, 1]``.

    Inputs are those of :func:`export_splat_projection`. ``compact_box_mult``
    must be the value the scene was trained with: InstantGS's benchmarks use
    0.25 or 0.7, other 3DGS trainers correspond to 1.
    """
    _check_size(width, height)
    if not compact_box_mult > 0:
        raise ValueError(f"compact_box_mult must be positive, got {compact_box_mult}")
    if len(background) != 3:
        raise ValueError("background must be 3 values")
    c = _Constants()
    c.add("zero_s", np.array(0, np.float32))
    c.add("one_s", np.array(1, np.float32))
    body = _projection_text(c, scene, width, height)
    body += _raster_text(c, width, height, compact_box_mult, background)
    return _build("splat_renderer", c, body, f"float[3, {height}, {width}] image")

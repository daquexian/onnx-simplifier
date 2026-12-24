# SPDX-License-Identifier: Apache-2.0
"""3D Gaussian Splatting scenes exported to ONNX (onnxsim.gaussian_splat_export).

The expected images come from ``_reference_render``, a scalar float64 port of
InstantGS's CUDA rasterizer (github.com/jonggul2/InstantGS, instantgs/rasterizer
and instantgs/common), including its slice-by-slice tile walk. The exported
graph finds the same tiles a different way (the minimum of the quadratic over
each tile box), so the two do not share that logic.
"""

import math

import numpy as np
import onnx
import pytest

import onnxsim
from onnxsim.gaussian_splat_export import (
    SplatScene,
    export_splat_projection,
    export_splat_renderer,
    load_splat_ply,
)

ort = pytest.importorskip("onnxruntime")

W, H = 70, 45  # not multiples of the 16x8 tile
TAN = np.array([0.7, 0.45], np.float32)


def _scene(n=200, k=15, quantized=False, seed=0):
    rng = np.random.default_rng(seed)
    rest = rng.normal(0, 0.15, (n, 3, k)).astype(np.float32)
    exponent = None
    if quantized:
        blocks = (n + 31) // 32
        exponent = rng.integers(-10, -7, (blocks, 3, k)).astype(np.int8)
        rest = rng.integers(-127, 128, (n, 3, k)).astype(np.int8)
    return SplatScene(
        xyz=rng.uniform([-2, -1.4, -1.5], [2, 1.4, 1.5], (n, 3)),
        scaling=rng.uniform(-4.5, -1.2, (n, 3)),
        rotation=rng.normal(size=(n, 4)),
        opacity=rng.uniform(-6, 5, n),
        sh_dc=rng.uniform(-1.5, 1.5, (n, 3)),
        sh_rest=rest,
        sh_rest_exponent=exponent,
    )


def _view(yaw=0.3, pitch=-0.2, distance=3.0):
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    view = np.eye(4)
    view[:3, :3] = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]]) @ np.array(
        [[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]
    )
    view[2, 3] = distance
    return view.astype(np.float32)


def _dequantized(scene):
    if scene.sh_rest_exponent is None:
        return scene.sh_rest.astype(np.float64)
    step = np.repeat(2.0**scene.sh_rest_exponent, 32, axis=0)[: len(scene)]
    return scene.sh_rest * step


def _sh_basis(d):
    """shRestBasis, common/gaussian.cuh."""
    x, y, z = d
    c1 = 0.4886025119029199
    c2 = [1.0925484305920792, -1.0925484305920792, 0.31539156525252005]
    c2 += [-1.0925484305920792, 0.5462742152960396]
    c3 = [-0.5900435899266435, 2.890611442640554, -0.4570457994644658]
    c3 += [0.3731763325901154, -0.4570457994644658, 1.445305721320277]
    c3 += [-0.5900435899266435]
    values = [-c1 * y, c1 * z, -c1 * x]
    deg2 = [x * y, y * z, 2 * z * z - x * x - y * y, x * z, x * x - y * y]
    deg3 = [
        y * (3 * x * x - y * y),
        x * y * z,
        y * (4 * z * z - x * x - y * y),
        z * (2 * z * z - 3 * x * x - 3 * y * y),
        x * (4 * z * z - x * x - y * y),
        z * (x * x - y * y),
        x * (x * x - 3 * y * y),
    ]
    values += [a * b for a, b in zip(c2, deg2)] + [a * b for a, b in zip(c3, deg3)]
    return np.array(values)


def _reference_project(scene, view, width, height):
    """preprocessGaussian, rasterizer/forward.cu: one dict per drawn Gaussian."""
    view = view.astype(np.float64)
    R, t = view[:3, :3], view[:3, 3]
    centre = -R.T @ t
    tan = TAN.astype(np.float64)
    focal = np.array([width, height]) / (2 * tan)
    rest = _dequantized(scene)
    out = {}
    for i in range(len(scene)):
        p = R @ scene.xyz[i] + t
        if not p[2] > 0.2:
            continue
        ratio = p[:2] / p[2]
        mean = focal * ratio + 0.5 * (np.array([width, height]) - 1)
        w, x, y, z = scene.rotation[i] / np.linalg.norm(scene.rotation[i])
        rot = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
            ]
        )
        q = np.clip(ratio, -1.3 * tan, 1.3 * tan)
        J = np.array(
            [
                [focal[0] / p[2], 0, -focal[0] * q[0] / p[2]],
                [0, focal[1] / p[2], -focal[1] * q[1] / p[2]],
            ]
        )
        cov3 = rot @ np.diag(np.exp(2.0 * scene.scaling[i])) @ rot.T
        cov = J @ R @ cov3 @ R.T @ J.T
        det_raw = max(1e-6, np.linalg.det(cov))
        cov = cov + 0.1 * np.eye(2)
        det = np.linalg.det(cov)
        opacity = math.sqrt(det_raw / det) / (1 + math.exp(-scene.opacity[i]))
        if opacity * 256 < 1:
            continue
        d = scene.xyz[i] - centre
        basis = _sh_basis(d / np.linalg.norm(d))[: rest.shape[2]]
        rgb = 0.28209479177387814 * scene.sh_dc[i] + rest[i] @ basis + 0.5
        out[i] = dict(
            mean=mean, cov=cov, opacity=opacity, depth=p[2], rgb=np.maximum(rgb, 0)
        )
    return out


def _reference_tiles(g, compact_box_mult, cols, rows):
    """prepareTileWalk + processTiles, rasterizer/tile_walk.cuh."""
    conic = np.linalg.inv(g["cov"]) * (0.5 * math.log2(math.e))
    a, b, c = conic[0, 0], conic[0, 1], conic[1, 1]
    px, py = g["mean"]
    disc = b * b - a * c
    t = compact_box_mult * math.log2(g["opacity"] * 256)
    rx, ry = math.sqrt(t * c / -disc), math.sqrt(t * a / -disc)

    def span(lo, hi, size, count):
        first = max(0, min(count, int(lo / size)))
        return first, max(0, min(count, int(hi / size + 1)))

    x_lo, x_hi = span(px - rx, px + rx, 16, cols)
    y_lo, y_hi = span(py - ry, py + ry, 8, rows)
    if (x_hi - x_lo) * (y_hi - y_lo) == 0:
        return []
    along_y = (y_hi - y_lo) < (x_hi - x_lo)
    if along_y:  # slices are tile rows
        pu, pv, ru, rv, au, av, tile_u, tile_v = py, px, ry, rx, c, a, 8, 16
        u_lo, u_hi, v_lo, v_hi = y_lo, y_hi, x_lo, x_hi
    else:
        pu, pv, ru, rv, au, av, tile_u, tile_v = px, py, rx, ry, a, c, 16, 8
        u_lo, u_hi, v_lo, v_hi = x_lo, x_hi, y_lo, y_hi
    shift = b * rv / au
    at_v_lo, at_v_hi = pu + shift, pu - shift

    def crossing(u):
        h = u - pu
        root = math.sqrt(max(0.0, disc * h * h + t * av))
        return (-b * h - root) / av + pv, (-b * h + root) / av + pv

    empty = (pv + rv, pv - rv)
    tiles = []
    u0 = u_lo * tile_u
    lower = crossing(u0) if pu - ru <= u0 else empty
    for u in range(u_lo, u_hi):
        u1 = u0 + tile_u
        upper = crossing(u1) if u1 <= pu + ru else empty
        lo = pv - rv if u0 <= at_v_lo < u1 else min(lower[0], upper[0])
        hi = pv + rv if u0 <= at_v_hi < u1 else max(lower[1], upper[1])
        first = max(v_lo, min(v_hi, int(lo / tile_v)))
        last = min(v_hi, max(v_lo, int(hi / tile_v + 1)))
        for v in range(first, last):
            tiles.append((v, u) if along_y else (u, v))
        lower, u0 = upper, u1
    return tiles


def _reference_render(scene, view, width, height, compact_box_mult=1.0, background=0.0):
    cols, rows = (width + 15) // 16, (height + 7) // 8
    lists = {}
    drawn = _reference_project(scene, view, width, height)
    for g in sorted(drawn.values(), key=lambda g: g["depth"]):
        for tile in _reference_tiles(g, compact_box_mult, cols, rows):
            lists.setdefault(tile, []).append(g)
    image = np.zeros((3, height, width))
    image += np.broadcast_to(np.reshape(background, (-1, 1, 1)), image.shape)
    for (tx, ty), gaussians in lists.items():
        ys = np.arange(ty * 8, min(ty * 8 + 8, height))
        xs = np.arange(tx * 16, min(tx * 16 + 16, width))
        if not len(ys) or not len(xs):
            continue
        T = np.ones((len(ys), len(xs)))
        rgb = np.zeros((3, len(ys), len(xs)))
        for g in gaussians:
            inv = np.linalg.inv(g["cov"])
            dx, dy = xs[None] - g["mean"][0], ys[:, None] - g["mean"][1]
            q = inv[0, 0] * dx * dx + 2 * inv[0, 1] * dx * dy + inv[1, 1] * dy * dy
            alpha = min(g["opacity"], 255 / 256) * np.exp(-0.5 * q)
            alpha[alpha < 1 / 256] = 0
            rgb += T * alpha * g["rgb"][:, None, None]
            T *= 1 - alpha
        rgb += T * np.reshape(background, (-1, 1, 1))
        image[:, ys[0] : ys[-1] + 1, xs[0] : xs[-1] + 1] = rgb
    return np.clip(image, 0, 1)


def _run(model, view):
    options = ort.SessionOptions()
    options.log_severity_level = 3
    session = ort.InferenceSession(
        model.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    outputs = session.run(None, {"view": view, "tan_half_fov": TAN})
    return dict(zip([o.name for o in session.get_outputs()], outputs))


def _assert_image(actual, expected):
    # A float32 fragment can fall on the other side of the 1/256 alpha cutoff
    # than the float64 reference, which moves one pixel by up to about 1/256.
    error = np.abs(actual - expected)
    assert error.max() < 6e-3
    assert np.mean(error > 1e-4) < 2e-3


@pytest.mark.parametrize("compact_box_mult", [1.0, 0.7, 0.25])
@pytest.mark.parametrize("quantized", [False, True])
def test_renderer_matches_reference(compact_box_mult, quantized):
    scene = _scene(quantized=quantized)
    model = export_splat_renderer(
        scene, W, H, compact_box_mult=compact_box_mult, background=(0.2, 0.5, 0.9)
    )
    onnx.checker.check_model(model, full_check=True)
    for yaw in (0.3, 2.4):
        view = _view(yaw)
        expected = _reference_render(
            scene, view, W, H, compact_box_mult, (0.2, 0.5, 0.9)
        )
        assert expected.std() > 0.05  # the scene is actually in view
        _assert_image(_run(model, view)["image"], expected)


@pytest.mark.parametrize("k", [0, 3, 8, 15])
def test_simplified_renderer(k):
    scene = _scene(k=k, seed=k)
    model = export_splat_renderer(scene, W, H, compact_box_mult=0.25)
    simplified, ok = onnxsim.simplify(model)
    assert ok
    assert len(simplified.graph.node) < len(model.graph.node)
    # The rotation, scale and base colour of a Gaussian do not depend on the
    # camera, so all of that arithmetic folds away.
    ops = [n.op_type for n in simplified.graph.node]
    assert "Sigmoid" not in ops
    assert ops.count("Exp") == model_exp_after_folding(model)
    view = _view()
    np.testing.assert_allclose(
        _run(simplified, view)["image"], _run(model, view)["image"], atol=2e-5
    )
    _assert_image(
        _run(simplified, view)["image"], _reference_render(scene, view, W, H, 0.25)
    )


def model_exp_after_folding(model):
    # One of the exported Exp nodes activates the scales; the others are alpha
    # and the two transmittances.
    return sum(n.op_type == "Exp" for n in model.graph.node) - 1


def test_simplify_keeps_int8_harmonics():
    scene = _scene(quantized=True)
    model = export_splat_renderer(scene, W, H)
    simplified, ok = onnxsim.simplify(model)
    assert ok
    (codes,) = [
        i for i in simplified.graph.initializer if i.data_type == onnx.TensorProto.INT8
    ]
    assert list(codes.dims) == [len(scene), 3, 15]
    view = _view()
    _assert_image(_run(simplified, view)["image"], _reference_render(scene, view, W, H))


def test_no_scatternd_reduction():
    # onnxruntime 1.29's CPU ScatterND races when a reduction meets repeated
    # indices: updates get lost, but only on scenes far larger than these.
    model = export_splat_renderer(_scene(), W, H)
    nodes = list(model.graph.node)
    for node in model.graph.node:
        nodes += [n for a in node.attribute for n in a.g.node]
    assert "Loop" in {n.op_type for n in nodes}
    for node in nodes:
        if node.op_type == "ScatterND":
            assert not node.attribute


def test_projection_matches_reference():
    scene = _scene()
    model = export_splat_projection(scene, W, H)
    onnx.checker.check_model(model, full_check=True)
    simplified, ok = onnxsim.simplify(model)
    assert ok
    view = _view(distance=1.0)  # some Gaussians are behind the camera
    expected = _reference_project(scene, view, W, H)
    assert 0 < len(expected) < len(scene)
    for m in (model, simplified):
        got = _run(m, view)
        assert set(np.flatnonzero(got["opacity"])) == set(expected)
        assert (np.diff(got["depth"][got["order"]]) >= 0).all()
        for i, g in expected.items():
            cov = [g["cov"][0, 0], g["cov"][0, 1], g["cov"][1, 1]]
            np.testing.assert_allclose(
                got["mean2d"][i], g["mean"], rtol=1e-3, atol=1e-2
            )
            scale = max(cov[0], cov[2])
            np.testing.assert_allclose(got["cov2d"][i], cov, atol=1e-3 * scale)
            np.testing.assert_allclose(got["rgb"][i], g["rgb"], atol=1e-4)
            np.testing.assert_allclose(got["opacity"][i], g["opacity"], atol=2e-3)
            np.testing.assert_allclose(got["depth"][i], g["depth"], rtol=1e-4)


def test_nothing_in_view_is_background():
    scene = _scene(n=5)
    model = export_splat_renderer(scene, W, H, background=(0.1, 0.2, 0.3))
    simplified, ok = onnxsim.simplify(model)
    assert ok
    for m in (model, simplified):
        image = _run(m, _view(distance=-100.0))["image"]
        assert image.shape == (3, H, W)
        np.testing.assert_allclose(image[:, 7, 9], [0.1, 0.2, 0.3], rtol=1e-6)
        assert (image == image[:, :1, :1]).all()


def _write_ply(path, scene, normals):
    quantized = scene.sh_rest_exponent is not None
    k = scene.sh_rest.shape[2]
    rest = [(f"f_rest_{i}", "i1" if quantized else "<f4") for i in range(3 * k)]
    names = ["x", "y", "z"] + (["nx", "ny", "nz"] if normals else [])
    names += [f"f_dc_{i}" for i in range(3)]
    tail = ["opacity"] + [f"scale_{i}" for i in range(3)]
    tail += [f"rot_{i}" for i in range(4)]
    dtype = [(n, "<f4") for n in names] + rest + [(n, "<f4") for n in tail]
    vertex = np.zeros(len(scene), dtype)
    for i, axis in enumerate("xyz"):
        vertex[axis] = scene.xyz[:, i]
        vertex[f"f_dc_{i}"] = scene.sh_dc[:, i]
        vertex[f"scale_{i}"] = scene.scaling[:, i]
    for i in range(4):
        vertex[f"rot_{i}"] = scene.rotation[:, i]
    vertex["opacity"] = scene.opacity
    for i in range(3 * k):
        vertex[f"f_rest_{i}"] = scene.sh_rest[:, i // k, i % k]
    elements = [("vertex", vertex)]
    if quantized:
        exponent = np.zeros(len(scene.sh_rest_exponent), rest)
        for i in range(3 * k):
            exponent[f"f_rest_{i}"] = scene.sh_rest_exponent[:, i // k, i % k]
        elements.append(("f_rest_exponent", exponent))
    ply_type = {"<f4": "float", "|i1": "char"}
    header = ["ply", "format binary_little_endian 1.0"]
    for name, data in elements:
        header.append(f"element {name} {len(data)}")
        for field in data.dtype.names:
            header.append(f"property {ply_type[data.dtype[field].str]} {field}")
    with open(path, "wb") as f:
        f.write(("\n".join(header + ["end_header"]) + "\n").encode())
        for _, data in elements:
            f.write(data.tobytes())


@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("k", [0, 15])
def test_load_ply(tmp_path, quantized, k):
    if quantized and not k:
        pytest.skip("no coefficients to quantize")
    scene = _scene(n=70, k=k, quantized=quantized)
    path = tmp_path / "point_cloud.ply"
    _write_ply(path, scene, normals=not quantized)
    loaded = load_splat_ply(path)
    for field in ("xyz", "scaling", "rotation", "opacity", "sh_dc", "sh_rest"):
        np.testing.assert_array_equal(getattr(loaded, field), getattr(scene, field))
    if quantized:
        np.testing.assert_array_equal(loaded.sh_rest_exponent, scene.sh_rest_exponent)
    else:
        assert loaded.sh_rest_exponent is None


def test_load_ply_errors(tmp_path):
    path = tmp_path / "bad.ply"
    path.write_bytes(b"not a ply\n")
    with pytest.raises(ValueError, match="not a PLY"):
        load_splat_ply(path)
    _write_ply(path, _scene(n=4), normals=False)
    path.write_bytes(path.read_bytes()[:-8])
    with pytest.raises(ValueError, match="truncated"):
        load_splat_ply(path)


def test_bad_arguments():
    scene = _scene(n=4)
    with pytest.raises(ValueError, match="compact_box_mult"):
        export_splat_renderer(scene, W, H, compact_box_mult=0)
    with pytest.raises(ValueError, match="image size"):
        export_splat_renderer(scene, 0, H)
    with pytest.raises(ValueError, match="sh_rest"):
        _scene(n=4, k=5)

# 3D Gaussian Splatting scenes in ONNX

`onnxsim.gaussian_splat_export` turns a trained splat scene into an ONNX model.
It was written for [InstantGS](https://github.com/jonggul2/InstantGS) (read at
its December 2026 release) and also reads the `.ply` of the original 3DGS code
and the tools that share its layout.

A splat scene is a table of Gaussians and a renderer, not a network, and the
renderer is a CUDA kernel that no exporter can trace. So the exporter writes the
renderer in ONNX operators (opset 21) and stores the Gaussians as initializers.

```python
import numpy as np, onnxruntime as ort, onnxsim

scene = onnxsim.load_splat_ply("point_cloud.ply")
model = onnxsim.export_splat_renderer(scene, 640, 360, compact_box_mult=0.25)
model, ok = onnxsim.simplify(model)
image = ort.InferenceSession(model.SerializeToString()).run(
    None,
    {
        "view": world_to_camera.astype(np.float32),  # 4x4, column vectors, +z forward
        "tan_half_fov": np.array([tan_x, tan_y], np.float32),
    },
)[0]  # float32 [3, 360, 640] in [0, 1]
```

`export_splat_projection` stops before rasterization and returns `mean2d`,
`cov2d`, `rgb`, `opacity`, `depth` and the front-to-back `order`.

`compact_box_mult` has to be the value used in training. InstantGS's benchmark
settings are 0.25 (Mip-NeRF360, Deep Blending) and 0.7 (Tanks&Temples); it
decides which 16x8 tiles a Gaussian is drawn in, so it changes the image.

## What was measured

* **Against a reference.** `tests/test_gaussian_splat_export.py` holds a scalar
  float64 port of InstantGS's rasterizer. On synthetic scenes the largest pixel
  difference seen was about 2e-6, for float and int8 harmonics and
  `compact_box_mult` 1 and 0.25. The images were **not** compared with
  InstantGS's own output, which needs an NVIDIA GPU. It uses half floats and
  approximate math, so expect small differences.
* **A real scene.** The 3DGS `bonsai` scene (1,244,819 Gaussians, standard PLY)
  at 519x346, onnxruntime 1.29, 4 CPU cores:

| model | nodes | size | after `simplify` | image vs unsimplified float |
| --- | --- | --- | --- | --- |
| float harmonics | 293 | 294 MB | 258 nodes, 304 MB | identical |
| int8 harmonics (InstantGS's format) | 294 | 133 MB | 259 nodes, 143 MB | 73.5 dB PSNR (the quantization) |

  One frame takes about 4 s and 1.4 GB of memory. This is a reference
  renderer, not a real-time one.

`simplify` folds everything that does not depend on the camera: activations,
rotation matrices, the 3D covariance factor, the base colour. The size grows
because the folded 3x3 factor is larger than the scale and quaternion it
replaces. The int8 harmonics are a blocked `DequantizeLinear` (one step per 32
Gaussians, InstantGS's own layout), which `simplify` leaves alone; written as
`Cast` and `Mul` they were folded to float32 and the model grew to 304 MB.

## onnxruntime's ScatterND reduction

The graph has no `ScatterND(reduction=...)`. onnxruntime 1.29's CPU kernel runs
it in parallel without synchronizing repeated indices: summing 2,000,000 ones
into 44 bins gave a wrong count in 6 of 10 runs with 4 threads and in none with
1. Per-tile sums are differences of float64 prefix sums instead, one row of
tiles per `Loop` iteration, which also bounds memory (11.5 GB without the loop).

## Training

Not supported. What stands in the way, most fundamental first:

1. **The number of Gaussians changes.** Density control splits, clones and
   prunes during training (every 40 iterations from 60 to 700 by default) and
   compacts parameters and optimizer state. An ONNX training step has fixed
   parameter shapes; it would need a maximum capacity with a live mask, or a
   host loop that rebuilds the tensors between steps.
2. **Gradient rules.** `graph_grad` has no rule for `CumSum`, `Loop` or
   `ReduceL2`, which the renderer differentiates through. `TopK`, `NonZero` and
   the tile search only produce indices and need no gradient, but `Gather` and
   `Slice` with run-time indices do need one: the present rules want constants.
3. **The backward pass has to be a different algorithm.** Differentiating the
   graph keeps every (pair, pixel) value. The scene above has 863,391 pairs in
   one 519x346 view: 110 million values, 442 MB for each float32 intermediate.
   InstantGS stores a checkpoint per bucket of pairs and recomputes the rest.
4. **The time budget.** 1,000 iterations in about 0.6 s is 0.6 ms for a whole
   step: 2 to 4 views, loss, backward and Adam. An RTX 5090 reads or writes
   1.8 TB/s, so writing and reading back *one* of those 442 MB intermediates
   takes about 0.5 ms.

So the speed is in the algorithm of the fused kernel, not in the compiler: a
code generator reaches it only by emitting that kernel. The practical route is
a custom operator for the rasterizer and its gradient, with InstantGS's kernels
behind it, and generated code for the rest (loss, regularizers, Adam).

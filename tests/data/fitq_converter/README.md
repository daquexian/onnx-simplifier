A FITQ 2.0 checkpoint written by the converter package of
<https://github.com/Morrowmake/fitq> (Apache-2.0) at commit
`a8bc31dbdd98fa17b973e5123457025fa1cd0f95`, from random numbers, by
`generate.py`. The vectors in `../fitq` come from the format's specification;
these come from the code that writes real checkpoints.

- `fitq_manifest.json`, `model.safetensors`, `model.safetensors.index.json`: a random matrix quantized to
  `fq4`, `fq5` and `fq6` by FITQ's encoder, and random contents in every code
  and storage kind.
- `expected.json`: SHA-256 of each weight as float32, decoded by FITQ's
  reference reader (`reader2`).
- `expected.npz`: the matrix that was quantized, and for each matrix an input
  `x` and the output `y` of FITQ's INT8 activation scheme (`fitq.convert.a8`).

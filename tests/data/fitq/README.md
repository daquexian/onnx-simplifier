FITQ 2.0 conformance vectors, from `vectors_v2/` of
<https://github.com/Morrowmake/fitq> at commit
`a8bc31dbdd98fa17b973e5123457025fa1cd0f95`. Copyright 2026 Morrowmake, licensed
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

- `fitq_manifest.json`, `model.safetensors`: `vectors_v2/single/`, unmodified.
- `expected.json`: reduced from `vectors_v2/EXPECTED.json` to each weight's
  kind, shape and the SHA-256 of its decoded little-endian values (float32, or
  the stored bytes for `exact` tensors).

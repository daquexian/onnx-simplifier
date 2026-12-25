# PINTO_model_zoo exports with period packages

[PINTO_model_zoo](https://github.com/PINTO0309/PINTO_model_zoo) carries the
scripts its author used to export many of its models. They were written against
the PyTorch of their day, and current releases export them differently or not at
all. `pinto_exports.py` runs them **unmodified**, each folder in its own
environment with its own lock file, then checks every model it gets: ONNX
Runtime must run it, and `onnxsim` must simplify it without changing the
outputs.

```sh
git clone --depth 1 https://github.com/PINTO0309/PINTO_model_zoo zoo
python pinto_exports.py run zoo              # everything
python pinto_exports.py run zoo --only 096   # one folder
```

This needs [`uv`](https://docs.astral.sh/uv/). The checks use the interpreter
that runs the script, so install the `onnxsim` to test there, with `onnx` and
`onnxruntime`. The exit code is non-zero if a script or a model fails, and
`pinto_exports_work/results.json` has the details.

## How the versions are chosen

- `packages.json` lists each folder's scripts, PyTorch version and date.
- `locks/<folder>.txt` pins every package, with hashes.
- **PyTorch** is the version recorded in the models shipped next to the scripts.
  Where there are none, it is the release current when the scripts were last
  changed, which is a guess.
- **Everything else** is resolved as of that date, with two exceptions.
  `onnx-graphsurgeon` is 0.5.2, the first usable release on PyPI, and folders
  older than May 2023 that need it get `onnx` 1.14.0.
- `onnxruntime` is locked because `onnxsim` releases of that time install
  whatever is newest on import if it is missing.

To redo the locks, `lock` needs the zoo's history:

```sh
git clone --filter=blob:none https://github.com/PINTO0309/PINTO_model_zoo zoo
python pinto_exports.py lock zoo
```

## What is left out

`NOT_STANDALONE` in the script lists the export scripts that need code, weights
or files that the zoo does not have, and why. Identical copies of a script run
once. Most of the scripts export post-processing graphs; the backbones mostly
come from their authors' own repositories, which this does not fetch.

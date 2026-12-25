"""Run PINTO_model_zoo's own ONNX export scripts, each folder with the packages
of its time.

    pinto_exports.py lock ZOO              # rewrite packages.json and locks/
    pinto_exports.py run ZOO [--only 096]  # export, run and simplify

``lock`` needs a zoo clone with history (``git clone --filter=blob:none``): a
folder's packages are resolved as of the last commit to its export scripts.
``run`` only needs the files. See README.md.
"""

import argparse
import concurrent.futures
import datetime
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
PACKAGES = HERE / "packages.json"
LOCKS = HERE / "locks"
TORCH_INDEX = "https://download.pytorch.org/whl/cpu"

# When each release with Python 3.8 wheels reached PyPI, to pick the one that a script was written with if
# no shipped model recorded it.
TORCH_RELEASES = {
    "1.7.0": "2020-10-27",
    "1.7.1": "2020-12-10",
    "1.8.0": "2021-03-04",
    "1.8.1": "2021-03-25",
    "1.9.0": "2021-06-15",
    "1.9.1": "2021-09-20",
    "1.10.0": "2021-10-21",
    "1.10.1": "2021-12-15",
    "1.10.2": "2022-01-27",
    "1.11.0": "2022-03-10",
    "1.12.0": "2022-06-28",
    "1.12.1": "2022-08-05",
    "1.13.0": "2022-10-28",
    "1.13.1": "2022-12-15",
    "2.0.0": "2023-03-15",
    "2.0.1": "2023-05-08",
    "2.1.0": "2023-10-04",
    "2.1.1": "2023-11-15",
    "2.1.2": "2023-12-14",
    "2.2.0": "2024-01-30",
    "2.2.1": "2024-02-22",
    "2.2.2": "2024-03-27",
    "2.3.0": "2024-04-24",
    "2.3.1": "2024-06-05",
    "2.4.0": "2024-07-24",
    "2.4.1": "2024-09-04",
}

# Import name -> requirement, for what the scripts import beyond the basics.
EXTRA = {
    "sor4onnx": "sor4onnx",
    "snc4onnx": "snc4onnx",
    "soa4onnx": "soa4onnx",
    "sod4onnx": "sod4onnx",
}
# onnxruntime is there for onnxsim: releases of that time install whatever is
# newest on import if it is missing.
BASE = ["torch", "onnx", "onnxruntime", "onnxsim", "numpy", "protobuf"]

# Scripts that cannot run from the zoo alone, and why.
NOT_STANDALONE = {
    "087_DeepSort/feature_extractor.py": "a module of the DeepSort repository",
    "115_MoveNet/PINTO_Special/barracuda_gathernd_split/make_broadcast_sub.py": (
        "a helper that needs arguments"
    ),
    "115_MoveNet/PINTO_Special/barracuda_gathernd_split/make_split_replace.py": (
        "a helper that needs arguments"
    ),
    "395_FFNet/export.py": "imports the FFNet repository",
    "326_YOLOPv2/post_process_gen_tools/make_split_for_trace_model.py": (
        "needs an anchor file that is not in the zoo"
    ),
    "428_ISR/": "needs weights from the ISR repository",
    "430_FastReID/": "imports the fast_reid repository",
    "yolov9/export_qat.py": "imports the YOLOv9 repository",
    "yolov9/models/quantize.py": "imports the YOLOv9 repository",
}


# Scripts that export and then fail, merging the result into a backbone that is
# only in the folder's archive. They count as done once they wrote a model.
MERGE_AFTER_EXPORT = {
    "342_ALIKE/PINTO_special/make_mnn_matcher.py",
    "350_P-STMO/make_noflip_flip_merge.py",
    "393_RTMPose_WholeBody/PINTO_special/make_get_simcc_maximum.py",
}


def why_not_standalone(script):
    return next((why for key, why in NOT_STANDALONE.items() if key in script), None)


def find_scripts(zoo):
    """Distinct scripts that call torch.onnx.export: {folder: [script, ...]}."""
    found, seen = {}, set()
    for path in sorted(zoo.rglob("*.py")):
        if not path.is_file():
            continue
        source = path.read_bytes()
        digest = hashlib.sha256(source).hexdigest()
        if b"onnx.export(" not in source or digest in seen:
            continue
        seen.add(digest)
        script = path.relative_to(zoo).as_posix()
        found.setdefault(script.split("/")[0], []).append(script)
    return found


def recorded_torch(zoo, scripts):
    """The PyTorch that wrote the models shipped next to the scripts, if any."""
    import onnx

    versions = set()
    for directory in {(zoo / s).parent for s in scripts}:
        for path in directory.glob("*.onnx"):
            model = onnx.load(path, load_external_data=False)
            if model.producer_name == "pytorch":
                versions.add(model.producer_version)
    key = lambda v: [int(x) for x in re.findall(r"\d+", v)]  # noqa: E731
    return max(versions, key=key) if versions else None


def lock(zoo, history, only):
    """Resolve every folder's packages as of its scripts' last commit."""
    packages = json.loads(PACKAGES.read_text()) if only else {}
    if not only:
        shutil.rmtree(LOCKS, ignore_errors=True)
    LOCKS.mkdir(exist_ok=True)

    def one(item):
        folder, scripts = item
        date = subprocess.check_output(
            ["git", "-C", history, "log", "-1", "--format=%cs", "HEAD", "--", *scripts],
            text=True,
        ).strip()
        torch, source = recorded_torch(zoo, scripts), "recorded in the shipped models"
        if torch is None:
            torch = max((d, v) for v, d in TORCH_RELEASES.items() if d <= date)[1]
            source = "release current on the scripts' date"
        # Early versions are recorded without the patch level.
        if torch.count(".") == 1:
            torch = [v for v in TORCH_RELEASES if v.startswith(f"{torch}.")][-1]
        imports = set()
        for script in scripts:
            text = (zoo / script).read_text()
            imports |= set(re.findall(r"^\s*(?:from|import)\s+(\w+)", text, re.M))
        wanted = [f"torch=={torch}+cpu", *BASE[1:]]
        wanted += sorted(EXTRA[i] for i in imports if i in EXTRA)
        if any(i.endswith("4onnx") for i in imports):
            # They all import it without declaring it.
            wanted.append("onnx-graphsurgeon==0.5.2")
            # That release needs onnx 1.14, a little newer than some scripts.
            if date < "2023-05-05":
                wanted[wanted.index("onnx")] = "onnx==1.14.0"
        # The day after, since --exclude-newer is a point in time.
        day = datetime.date.fromisoformat(date) + datetime.timedelta(days=1)
        python = "3.8"  # The one version that every release here has wheels for.
        target = LOCKS / f"{folder}.txt"
        command = ["uv", "pip", "compile", "-", "-o", str(target), "-q"]
        command += ["--python-version", python, "--generate-hashes", "--no-header"]
        command += ["--exclude-newer", day.isoformat()]
        # PyTorch's index has no dates, and NVIDIA put its package on PyPI later.
        undated = ["torch", "onnx-graphsurgeon"]
        if "onnx==1.14.0" in wanted:
            undated.append("onnx")
        for package in undated:
            command += ["--exclude-newer-package", f"{package}=false"]
        command += ["--extra-index-url", TORCH_INDEX]
        command += ["--index-strategy", "unsafe-best-match"]
        result = subprocess.run(
            command, input="\n".join(wanted), capture_output=True, text=True
        )
        if result.returncode:
            return folder, None, result.stderr
        return (
            folder,
            {
                "python": python,
                "packages_as_of": date,
                "torch": torch,
                "torch_from": source,
                "scripts": scripts,
            },
            "",
        )

    todo = {
        folder: kept
        for folder, scripts in find_scripts(zoo).items()
        if (not only or folder.startswith(only))
        and (kept := [s for s in scripts if not why_not_standalone(s)])
    }
    failed = 0
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        for folder, entry, error in pool.map(one, todo.items()):
            if entry is None:
                failed += 1
                print(f"{folder}: cannot be locked\n{error}", file=sys.stderr)
                continue
            packages[folder] = entry
            print(f"{folder}: torch {entry['torch']}, as of {entry['packages_as_of']}")
    PACKAGES.write_text(json.dumps(dict(sorted(packages.items())), indent=2) + "\n")
    return failed


CHECK = """
import json, sys
import numpy as np, onnx, onnxruntime as ort
import onnxsim
TYPES = {"float": np.float32, "float16": np.float16, "double": np.float64,
         "int64": np.int64, "int32": np.int32, "uint8": np.uint8, "bool": np.bool_}
def feeds(session, size):
    rng, out = np.random.default_rng(0), {}
    for i in session.get_inputs():
        shape = [d if isinstance(d, int) and d > 0 else 1 if k == 0 else size
                 for k, d in enumerate(i.shape)]
        out[i.name] = (rng.random(shape) * 4).astype(TYPES[i.type[7:-1]])
        out[i.name] = np.asarray(out[i.name])
    return out
def run(model, x):
    s = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    return s.run(None, x)
ort.set_default_logger_severity(4)
model = onnx.load(sys.argv[1])
result = {"producer": model.producer_name + " " + model.producer_version,
          "nodes": len(model.graph.node)}
try:
    session = ort.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"])
    for size in (64, 8, 4, 1):
        try:
            x = feeds(session, size)
            before = session.run(None, x)
            break
        except Exception as e:
            error = e
    else:
        raise error
    result["runs"] = True
    simplified = onnxsim.simplify(model)[0]
    result["simplified_nodes"] = len(simplified.graph.node)
    after = run(simplified, x)
    result["matches"] = all(
        a.shape == b.shape and np.allclose(a, b, rtol=1e-3, atol=1e-4, equal_nan=True)
        for a, b in zip(before, after))
except Exception as e:
    result["error"] = f"{type(e).__name__}: {e}"[:300]
print(json.dumps(result))
"""


def run(zoo, work, only, timeout):
    """Export with each folder's lock, then check with this interpreter."""
    packages = json.loads(PACKAGES.read_text())
    packages = {f: p for f, p in packages.items() if not only or f.startswith(only)}
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"}
    env.pop("PYTHONPATH", None)

    def export(folder):
        entry = packages[folder]
        venv = work / "venvs" / folder
        subprocess.run(
            ["uv", "venv", "-q", "--clear", "--python", entry["python"], venv],
            check=True,
        )
        command = ["uv", "pip", "install", "-q", "--python", venv / "bin/python"]
        command += ["--require-hashes", "--extra-index-url", TORCH_INDEX]
        command += ["--index-strategy", "unsafe-best-match"]
        command += ["-r", LOCKS / f"{folder}.txt"]
        installed = subprocess.run(command, capture_output=True, text=True)
        if installed.returncode:
            return [{"folder": folder, "error": installed.stderr[-600:]}]
        rows = []
        for script in entry["scripts"]:
            # A copy, without the models that the zoo already ships.
            copy = work / "out" / script.replace("/", "__")
            shutil.rmtree(copy, ignore_errors=True)
            shutil.copytree(
                (zoo / script).parent,
                copy,
                symlinks=True,
                ignore=shutil.ignore_patterns("*.onnx"),
            )
            row = {"folder": folder, "script": script, "models": []}
            rows.append(row)
            # The scripts put their own tools on PATH's python.
            path = f"{venv / 'bin'}{os.pathsep}{env['PATH']}"
            try:
                done = subprocess.run(
                    [venv / "bin/python", pathlib.Path(script).name],
                    cwd=copy,
                    env={**env, "PATH": path},
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
                wrote = any(copy.rglob("*.onnx"))
                if done.returncode and not (script in MERGE_AFTER_EXPORT and wrote):
                    row["error"] = done.stderr[-600:] or f"exit {done.returncode}"
                elif not wrote:
                    row["error"] = "wrote no model"
            except subprocess.TimeoutExpired:
                row["error"] = "timed out"
            for model in sorted(copy.rglob("*.onnx")):
                try:
                    checked = subprocess.run(
                        [sys.executable, "-c", CHECK, model],
                        cwd=work,
                        capture_output=True,
                        text=True,
                        timeout=timeout,
                    )
                    lines = checked.stdout.splitlines()
                    result = json.loads(lines[-1]) if checked.returncode == 0 else {}
                    if checked.returncode:
                        result["error"] = checked.stderr[-300:]
                except subprocess.TimeoutExpired:
                    result = {"error": "timed out"}
                row["models"].append({"file": model.name, **result})
        shutil.rmtree(venv, ignore_errors=True)
        return rows

    (work / "out").mkdir(parents=True, exist_ok=True)
    rows = []
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        for folder_rows in pool.map(export, packages):
            for row in folder_rows:
                rows.append(row)
                models = row.get("models", [])
                good = sum(bool(m.get("matches")) for m in models)
                state = "FAILED" if "error" in row else "ok"
                print(state, row.get("script", row["folder"]), f"{good}/{len(models)}")
    (work / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
    models = [m for r in rows for m in r.get("models", [])]
    exported = sum("error" not in r for r in rows)
    matching = sum(bool(m.get("matches")) for m in models)
    print(f"{exported}/{len(rows)} scripts, {matching}/{len(models)} models match")
    return exported < len(rows) or matching < len(models)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["lock", "run"])
    parser.add_argument("zoo", type=pathlib.Path, help="PINTO_model_zoo checkout")
    parser.add_argument("--history", help="a clone with history, if ZOO is shallow")
    parser.add_argument("--only", default="", help="only folders with this prefix")
    parser.add_argument(
        "--work", type=pathlib.Path, default=pathlib.Path("pinto_exports_work")
    )
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()
    zoo = args.zoo.resolve()
    if args.command == "lock":
        return lock(zoo, args.history or str(zoo), args.only)
    return run(zoo, args.work.resolve(), args.only, args.timeout)


if __name__ == "__main__":
    sys.exit(main())

// Check the proved autograd library, built as an Emscripten side module
// (scripts/build_proved_autograd.sh DIR pyodide), inside a real Pyodide:
// load it with ctypes and compare its answers with nfcxx's fixtures. This is
// scripts/check_proved_autograd.py itself, run by the Pyodide interpreter.
//
// Usage: node pyodide_proved_autograd_test.mjs LIBRARY CASES_DIR CHECKER.py [EXTRA_PROGRAM.txt ...]
//   (run from a directory where `npm install pyodide@VERSION` was done)
// An EXTRA_PROGRAM is only run, not compared: it is there for depth. Pyodide
// has no thread to give the call a stack of its own, and a program that
// recurses too deep takes the whole interpreter down ("Maximum call stack
// size exceeded"), which fails this script.
import { readFileSync, readdirSync } from "node:fs";
import { basename, join } from "node:path";
import { loadPyodide } from "pyodide";

const [library, casesDir, checker, ...extra] = process.argv.slice(2);
if (!library || !casesDir || !checker) {
  console.error("usage: node pyodide_proved_autograd_test.mjs LIBRARY CASES_DIR CHECKER.py [EXTRA.txt ...]");
  process.exit(2);
}
const pyodide = await loadPyodide();
pyodide.FS.writeFile("/libonnx_autograd.so", readFileSync(library));
pyodide.FS.mkdir("/cases");
for (const name of readdirSync(casesDir)) {
  if (name.endsWith(".txt") || name.endsWith(".want")) {
    pyodide.FS.writeFile(`/cases/${name}`, readFileSync(join(casesDir, name)));
  }
}
pyodide.FS.mkdir("/extra");
for (const file of extra) pyodide.FS.writeFile(`/extra/${basename(file)}`, readFileSync(file));
pyodide.FS.writeFile("/checker.py", readFileSync(checker));

const status = pyodide.runPython(`
import ctypes, os, runpy, sys
sys.argv = ["checker.py", "/libonnx_autograd.so", "/cases"]
try:
    runpy.run_path("/checker.py", run_name="__main__")
    status = 0
except SystemExit as e:
    status = e.code or 0
if status == 0:
    lib = ctypes.CDLL("/libonnx_autograd.so")
    lib.leanrt_call_string.restype = ctypes.c_void_p
    lib.leanrt_call_string.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
    lib.leanrt_free_string.argtypes = [ctypes.c_void_p]
    for name in sorted(os.listdir("/extra")):
        data = open("/extra/" + name, "rb").read()
        n = ctypes.c_size_t()
        p = lib.leanrt_call_string(data, len(data), ctypes.byref(n))
        head = ctypes.string_at(p, min(n.value, 2)) if p else b""
        if head != b"ok":
            print(f"FAIL {name}: not differentiated")
            status = 1
        else:
            print(f"ok: {name} ({len(data)} bytes in, {n.value} bytes out)")
        if p:
            lib.leanrt_free_string(p)
status
`);
process.exit(status);

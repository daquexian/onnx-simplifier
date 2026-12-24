#!/usr/bin/env python3
"""Check a build of the proved autograd library against nfcxx's fixtures.

Usage: check_proved_autograd.py LIBRARY CASES_DIR

LIBRARY is what scripts/build_proved_autograd.sh built (a .so, .dylib or
.dll); CASES_DIR is nfcxx's tests/lean-pathb/autograd/cases, whose NAME.txt is
a program and NAME.want what Lean's own compiler prints for it. Standard
library only (ctypes): this runs on a machine that has the library and
nothing else of onnxsim, which is how the macOS and Windows builds are checked
before any wheel exists (.github/workflows/build-and-test.yml, proved-grad.yml).
"""

import ctypes
import pathlib
import sys


def expected(want: str) -> str:
    """What leanrt_call_string returns for a case, from its .want file: the
    lines the program prints and then `exit N`."""
    lines = want.rstrip("\n").split("\n")
    body, status = lines[:-1], lines[-1]
    if status == "exit 0":
        return "\n".join(["ok"] + body)
    return "\n".join(
        "error: " + line[len("onnx_autograd: ") :]
        if line.startswith("onnx_autograd: ")
        else line
        for line in body
    )


def main() -> int:
    library, cases = sys.argv[1], pathlib.Path(sys.argv[2])
    lib = ctypes.CDLL(library)
    call = lib.leanrt_call_string
    call.restype = ctypes.c_void_p
    call.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
    lib.leanrt_free_string.restype = None
    lib.leanrt_free_string.argtypes = [ctypes.c_void_p]
    lib.leanrt_last_panic.restype = ctypes.c_char_p
    texts = sorted(cases.glob("*.txt"))
    if not texts:
        print(f"no cases in {cases}")
        return 1
    bad = 0
    # Twice over: a second call in the same process meets the first one's state.
    for text in texts + texts:
        # A Windows checkout may hold the fixtures with CRLF line ends; the format has LF.
        data = text.read_bytes().replace(b"\r\n", b"\n")
        length = ctypes.c_size_t()
        pointer = call(data, len(data), ctypes.byref(length))
        if not pointer:
            print(f"FAIL {text.name}: the call failed: {lib.leanrt_last_panic()!r}")
            bad += 1
            continue
        got = ctypes.string_at(pointer, length.value).decode("utf-8")
        lib.leanrt_free_string(pointer)
        want = expected(text.with_suffix(".want").read_text(encoding="utf-8"))
        if got != want:
            print(f"FAIL {text.name}: differs from {text.with_suffix('.want').name}")
            for n, (g, w) in enumerate(zip(got.split("\n"), want.split("\n")), 1):
                if g != w:
                    print(f"  line {n}: got {g[:120]!r}, want {w[:120]!r}")
                    break
            bad += 1
    if bad:
        return 1
    print(
        f"ok: {library} answers {len(texts)} cases as Lean's own compiler does (each twice)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env bash
# Build the machine-checked gradient implementation onnxsim.proved_grad loads (docs/proved-grad.md) and put it in
# the package: onnxsim/libonnx_autograd.so (Linux, Pyodide), libonnx_autograd.dylib (macOS) or onnx_autograd.dll
# (Windows). A wheel built with that file in place ships it, and graph_grad.build_backward then uses it by default.
#
# Usage: scripts/build_proved_autograd.sh [DIR [TARGET]]
#   Without DIR, the bundle this repository carries is built: third_party/proved_autograd, the portable C generated
#   from the nfcxx commit named in its NFCXX_REF (scripts/update_proved_autograd.sh writes it, and CI checks that it
#   is what that commit generates). setup.py does this for every build that does not find the library in place.
#   DIR is one of
#     - a C bundle whose module is compressed (module.c.xz), as third_party/proved_autograd is;
#     - a C bundle (module.c + runtime + build.sh, made by nfcxx's `scripts/lean-pathb-run.sh -c`): portable C, for
#       any target with a C compiler. This is what the macOS, Windows and Pyodide wheels use;
#     - an assembly bundle (module.s + runtime + build.sh, `lean-pathb-run.sh -s`): Linux, for the architecture it
#       was made on. This is what the Linux wheels use, inside their manylinux container;
#     - an nfcxx checkout, which needs Lean (elan), Ruby and, for the assembly, QBE: the bundle is made first.
#   TARGET names the platform the library is for, when it is not the one this runs on:
#     windows   cross-compile a DLL; CC must be a mingw-w64 compiler (default x86_64-w64-mingw32-gcc);
#     pyodide   an Emscripten side module for Pyodide; CC defaults to emcc, which must be the Emscripten version of
#               the Pyodide the wheel is for.
#   CC, CFLAGS and LDFLAGS are passed on to the bundle's build.sh.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
src=${1:-$root/third_party/proved_autograd}
target=${2:-native}

case "$target" in
  native)
    case "$(uname -s)" in
      Darwin) name=libonnx_autograd.dylib ;;
      MINGW*|MSYS*|CYGWIN*) name=onnx_autograd.dll ;;
      *) name=libonnx_autograd.so ;;
    esac ;;
  windows)
    name=onnx_autograd.dll
    export CC=${CC:-x86_64-w64-mingw32-gcc} ;;
  pyodide)
    name=libonnx_autograd.so
    export CC=${CC:-emcc}
    # No threads in Pyodide: the call runs on the caller's stack. The main module of Pyodide 0.28 and later is built
    # with WebAssembly exceptions, and a side module's setjmp has to be the same kind.
    em="-fwasm-exceptions -sSUPPORT_LONGJMP=wasm"
    export CFLAGS="-DLEANRT_NO_THREADS $em ${CFLAGS:-}"
    export LDFLAGS="-sSIDE_MODULE=2 $em -sEXPORTED_FUNCTIONS=_leanrt_call_string,_leanrt_call_string_here,_leanrt_free_string,_leanrt_last_panic ${LDFLAGS:-}" ;;
  *) echo "error: unknown target $target (windows, pyodide, or none for this machine)" >&2; exit 1 ;;
esac
out="$root/onnxsim/$name"

if [ -f "$src/build.sh" ] && [ -f "$src/module.c.xz" ] && [ ! -f "$src/module.c" ]; then
  # Unpacked beside a copy of the runtime, so that the tree it came from stays as it is.
  bundle=$(mktemp -d "${TMPDIR:-/tmp}/onnx-autograd-bundle-XXXXXX")
  trap 'rm -rf "$bundle"' EXIT
  cp -R "$src/build.sh" "$src/tests" "$src/tools" "$bundle/"
  if command -v xz >/dev/null 2>&1; then
    xz -dc "$src/module.c.xz" > "$bundle/module.c"
  else
    "${PYTHON:-python3}" -c 'import lzma, sys; sys.stdout.buffer.write(lzma.open(sys.argv[1]).read())' \
      "$src/module.c.xz" > "$bundle/module.c"
  fi
elif [ -f "$src/build.sh" ] && { [ -f "$src/module.c" ] || [ -f "$src/module.s" ]; }; then
  bundle=$src
elif [ -f "$src/scripts/lean-pathb-run.sh" ]; then
  bundle=$(mktemp -d "${TMPDIR:-/tmp}/onnx-autograd-bundle-XXXXXX")
  trap 'rm -rf "$bundle"' EXIT
  (cd "$src/lean" && lake build LeanPathB Autograd Arith >/dev/null)
  # Assembly for a Linux library of this machine, as the Linux wheels have it; portable C for everything else.
  kind=-c
  if [ "$target" = native ] && [ "$(uname -s)" = Linux ] && [ "${ONNXSIM_PROVED_AUTOGRAD_C:-0}" != 1 ]; then kind=-s; fi
  LEANPATHB_SKIP_LAKE=1 bash "$src/scripts/lean-pathb-run.sh" $kind "$bundle" "$src/lean/ArithMain.lean" \
    Nfcxx.provedCall
else
  echo "error: $src is neither a source bundle nor an nfcxx checkout" >&2
  exit 1
fi
if [ -f "$bundle/module.s" ] && [ "$target" != native ]; then
  echo "error: an assembly bundle is for Linux only; target $target needs a C bundle (lean-pathb-run.sh -c)" >&2
  exit 1
fi
if [ -f "$bundle/ARCH" ] && [ "$(cat "$bundle/ARCH")" != "$(uname -m)" ]; then
  echo "error: the bundle is for $(cat "$bundle/ARCH"), this machine is $(uname -m)" >&2
  exit 1
fi
sh "$bundle/build.sh" "$out.tmp.$$"
mv -f "$out.tmp.$$" "$out"
echo "built: $out"

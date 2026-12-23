#!/bin/sh
# Usage: build.sh OUT -- the shared library (OUT.so, OUT.dylib, OUT.dll: the name decides nothing) from the C beside
# this script (nfcxx scripts/lean-pathb-run.sh -c). Two files, standard C:
#   module.c                              the lowered module
#   tests/lean-pathb/runtime/leanrt.c     the runtime, with -DLEANRT_PORTABLE
# CC, CFLAGS and LDFLAGS are honoured, so the same script cross-compiles: for Windows,
#   CC=x86_64-w64-mingw32-gcc ./build.sh onnx_autograd.dll
# and for WebAssembly add -DLEANRT_NO_THREADS to CFLAGS (the call then runs on the caller's stack). As a side module
# for Pyodide 0.28 or later, whose main module uses WebAssembly exceptions (this is what was run, with ctypes):
#   EM="-fwasm-exceptions -sSUPPORT_LONGJMP=wasm"
#   CC=emcc CFLAGS="-DLEANRT_NO_THREADS $EM" \
#     LDFLAGS="-sSIDE_MODULE=2 $EM -sEXPORTED_FUNCTIONS=_leanrt_call_string,_leanrt_free_string,_leanrt_last_panic" \
#     ./build.sh libonnx_autograd.so
set -eu
here=$(cd "$(dirname "$0")" && pwd)
cc=${CC:-cc}
inc="-I$here/tests/lean-pathb/runtime"
case "$(uname -s 2>/dev/null || echo unknown)" in
  Darwin) shared=-dynamiclib ;;
  *) shared=-shared ;;
esac
# -pthread where the call's thread is a POSIX one: not without threads, and not for Windows, where it is a Win32
# thread and the flag would make the DLL depend on libwinpthread.
threads=-pthread
case " ${CFLAGS:-} " in *" -DLEANRT_NO_THREADS "*) threads= ;; esac
winlibs=
case "$($cc -dumpmachine 2>/dev/null || true)" in
  *mingw*|*windows*) threads=; winlibs=-static-libgcc ;;  # no libgcc_s DLL beside ours either
  *wasm*) threads= ;;
esac
# -O1: the module is large and its code is already lowered; the runtime gets -O2.
$cc -std=c99 -O1 -fPIC -DLEANRT_PORTABLE ${CFLAGS:-} $inc -c -o "$here/module.o" "$here/module.c"
$cc -std=c99 -O2 -fPIC -DLEANRT_PORTABLE ${CFLAGS:-} $inc -c -o "$here/leanrt.o" "$here/tests/lean-pathb/runtime/leanrt.c"
$cc $shared -o "$1" "$here/module.o" "$here/leanrt.o" ${LDFLAGS:-} $winlibs $threads -lm

#!/usr/bin/env bash
# Build onnxsim/libonnx_autograd.so, the machine-checked gradient implementation onnxsim.proved_grad loads
# (docs/proved-grad.md). A wheel built with that file in place ships it, and graph_grad.build_backward then uses it
# by default.
#
# Usage: scripts/build_proved_autograd.sh DIR
#   DIR is either a source bundle (assembly + runtime + build.sh, made by nfcxx's
#   `scripts/lean-pathb-run.sh -s`), which needs a C compiler only -- this is what the wheel builds use, inside
#   their manylinux container -- or an nfcxx checkout, which needs Lean (elan), Ruby and QBE as well and makes the
#   bundle first.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
src=${1:?usage: $0 BUNDLE_OR_NFCXX_DIR}
out="$root/onnxsim/libonnx_autograd.so"
if [ -f "$src/build.sh" ] && [ -f "$src/module.s" ]; then
  bundle=$src
elif [ -f "$src/scripts/lean-pathb-run.sh" ]; then
  bundle=$(mktemp -d "${TMPDIR:-/tmp}/onnx-autograd-bundle-XXXXXX")
  trap 'rm -rf "$bundle"' EXIT
  (cd "$src/lean" && lake build LeanPathB Autograd >/dev/null)
  LEANPATHB_SKIP_LAKE=1 bash "$src/scripts/lean-pathb-run.sh" -s "$bundle" "$src/lean/AutogradMain.lean" \
    Nfcxx.Autograd.differentiateText
else
  echo "error: $src is neither a source bundle nor an nfcxx checkout" >&2
  exit 1
fi
if [ -f "$bundle/ARCH" ] && [ "$(cat "$bundle/ARCH")" != "$(uname -m)" ]; then
  echo "error: the bundle is for $(cat "$bundle/ARCH"), this machine is $(uname -m)" >&2
  exit 1
fi
sh "$bundle/build.sh" "$out.tmp.$$"
mv -f "$out.tmp.$$" "$out"
echo "built: $out"

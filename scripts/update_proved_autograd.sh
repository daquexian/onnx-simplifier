#!/usr/bin/env bash
# Regenerate third_party/proved_autograd from an nfcxx checkout: the proved `backward` of nfcxx's lean/Autograd and
# the proved arithmetic of its lean/Arith as portable C (nfcxx's `scripts/lean-pathb-run.sh -c`), their runtime, and
# the fixtures the builds are checked against.
# Run it after nfcxx's lean/Autograd or lean/Arith changes, commit the result, and set NFCXX_REF in
# .github/workflows/proved-grad.yml to the same commit: that workflow regenerates the bundle from NFCXX_REF and fails
# if it is not byte for byte what is committed here.
#
# Usage: scripts/update_proved_autograd.sh NFCXX_DIR     (needs Lean via elan, and Ruby)
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
nfcxx=${1:?usage: $0 NFCXX_DIR}
out="$root/third_party/proved_autograd"
work=$(mktemp -d "${TMPDIR:-/tmp}/onnx-autograd-update-XXXXXX")
trap 'rm -rf "$work"' EXIT
(cd "$nfcxx/lean" && lake build LeanPathB Autograd Arith >/dev/null)
LEANPATHB_SKIP_LAKE=1 bash "$nfcxx/scripts/lean-pathb-run.sh" -c "$work/bundle" "$nfcxx/lean/ArithMain.lean" \
  Nfcxx.provedCall
rm -rf "$out"
mkdir -p "$out"
cp -R "$work/bundle/build.sh" "$work/bundle/tests" "$work/bundle/tools" "$out/"
# One thread and no timestamps in the container: the same input gives the same file.
xz -9 -T1 -c "$work/bundle/module.c" > "$out/module.c.xz"
cp -R "$nfcxx/tests/lean-pathb/autograd/cases" "$out/cases"
git -C "$nfcxx" rev-parse HEAD > "$out/NFCXX_REF"
if [ -n "$(git -C "$nfcxx" status --porcelain -- lean scripts tools tests/lean-pathb)" ]; then
  echo "warning: $nfcxx has uncommitted changes; NFCXX_REF does not describe what was generated" >&2
fi
echo "updated: $out (nfcxx $(cat "$out/NFCXX_REF"))"

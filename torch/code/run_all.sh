#!/bin/bash
# run_all.sh <tag> — full aten op coverage for one version, with segfault recovery.
# Usage: bash run_all.sh 2.15   (venv mapping inside)
set -u
TAG=$1
: "${VENV_ROOT:?set VENV_ROOT to the directory containing the per-version venvs}"
case "$TAG" in
  2.0)  VENV=$VENV_ROOT/venv-test-2.0 ;;
  2.4)  VENV=$VENV_ROOT/venv-test-2.4 ;;
  2.6)  VENV=$VENV_ROOT/venv-test-2.6 ;;
  2.8)  VENV=$VENV_ROOT/venv-test-2.8 ;;
  2.10) VENV=$VENV_ROOT/venv-test-2.10 ;;
  2.13) VENV=$VENV_ROOT/venv-test ;;
  2.15) VENV=$VENV_ROOT/venv-2.15 ;;
  *) echo "unknown tag $TAG"; exit 2 ;;
esac
: "${HPCC_PATH:?set HPCC_PATH to the Mars SDK root}"
export PATH=$HPCC_PATH/htgpu_llvm/bin:$HPCC_PATH/tools/cu-bridge/tools:$HPCC_PATH/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/lib:$HPCC_PATH/htgpu_llvm/lib:$HPCC_PATH/ompi/lib:${LD_LIBRARY_PATH:-}
OUTDIR=${OPCOV_DIR:-./opcov-out}
SCRIPT=${OPCOV_SCRIPT:-./op_coverage.py}
mkdir -p "$OUTDIR"
OUT=$OUTDIR/$TAG.jsonl
POISON=$OUTDIR/$TAG.poison
touch "$POISON"
for i in $(seq 1 60); do
  echo "=== $TAG attempt $i ==="
  "$VENV/bin/python" "$SCRIPT" "$OUT" "$POISON" && break
  rc=$?
  echo "attempt $i died rc=$rc"
  # poison the op that was in flight (marker) so the retry skips it
  if [ -f "$OUT.marker" ]; then
    M=$(cat "$OUT.marker")
    if ! grep -qxF "$M" "$POISON"; then echo "$M" >> "$POISON"; fi
    if [ "$i" -ge 5 ]; then echo "WARNING: repeated crashes"; fi
  else
    echo "no marker; sleeping"; sleep 5
  fi
done
echo "=== $TAG summary ==="
cat "$OUT.summary" 2>/dev/null || echo "NO SUMMARY (incomplete)"
echo "RUNALL-DONE $TAG"

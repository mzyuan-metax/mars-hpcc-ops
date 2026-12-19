#!/bin/bash
# run_all2.sh <tag> — full aten op coverage for one version, with a stall watchdog:
# if the python process makes no JSONL progress for 3 minutes, kill it
# (the wrapper then poisons the marker op and resumes).
#
# Env:
#   VENV_ROOT     (required) root dir containing the per-version venvs
#   OPCOV_DIR     (optional) output dir   (default ./opcov-out)
#   OPCOV_SCRIPT  (optional) op_coverage.py path (default ./op_coverage.py)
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
for i in $(seq 1 80); do
  echo "=== $TAG attempt $i ==="
  "$VENV/bin/python" "$SCRIPT" "$OUT" "$POISON" &
  PYID=$!
  LAST=$(wc -l < "$OUT" 2>/dev/null || echo 0)
  STUCK=0
  while kill -0 "$PYID" 2>/dev/null; do
    sleep 30
    CUR=$(wc -l < "$OUT" 2>/dev/null || echo 0)
    if [ "$CUR" = "$LAST" ]; then
      STUCK=$((STUCK+1))
      if [ "$STUCK" -ge 6 ]; then
        echo "STALL: no progress 3min, killing $PYID (marker op will be poisoned)"
        kill -9 "$PYID" 2>/dev/null
        break
      fi
    else
      STUCK=0
      LAST=$CUR
    fi
  done
  wait "$PYID" 2>/dev/null
  rc=$?
  [ "$rc" -eq 0 ] && break
  echo "attempt $i ended rc=$rc"
  if [ -f "$OUT.marker" ]; then
    M=$(cat "$OUT.marker")
    if ! grep -qxF "$M" "$POISON"; then echo "$M" >> "$POISON"; fi
  else
    echo "no marker; sleeping"; sleep 5
  fi
done
echo "=== $TAG summary ==="
cat "$OUT.summary" 2>/dev/null || echo "NO SUMMARY (incomplete)"
echo "RUNALL-DONE $TAG"

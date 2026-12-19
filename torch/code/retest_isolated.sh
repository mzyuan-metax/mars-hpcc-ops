#!/bin/bash
# retest_isolated.sh <tag> — retest each still-poisoned op in a FRESH process
# (clean CUDA context per op -> correct crash attribution).
# Input:  $OPCOV_DIR/<tag>.jsonl  (batch-retested records)
#         $OPCOV_DIR/<tag>.poison (ops still poisoned after batch retest)
# Output: $ISOTEST_DIR/<tag>.jsonl       (complete records incl. resolved ops)
#         $ISOTEST_DIR/<tag>.confirmed   (ops that crash/hang/corrupt in isolation)
#         $ISOTEST_DIR/<tag>.victims     (ops resolved as non-crash)
#
# Env:
#   VENV_ROOT     (required) root dir containing the per-version venvs
#   HPCC_PATH     (required) Mars SDK root
#   OPCOV_DIR     (optional) input dir   (default ./opcov-retest)
#   ISOTEST_DIR   (optional) output dir  (default ./opcov-iso)
#   OPCOV_SCRIPT  (optional) op_coverage.py path (default ./op_coverage.py)
set -u
TAG=$1
: "${VENV_ROOT:?set VENV_ROOT to the directory containing the per-version venvs}"
: "${HPCC_PATH:?set HPCC_PATH to the Mars SDK root}"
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
export PATH=$HPCC_PATH/htgpu_llvm/bin:$HPCC_PATH/tools/cu-bridge/tools:$HPCC_PATH/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/lib:$HPCC_PATH/htgpu_llvm/lib:$HPCC_PATH/ompi/lib:${LD_LIBRARY_PATH:-}
RETEST_DIR=${OPCOV_DIR:-./opcov-retest}
ISOTEST_DIR=${ISOTEST_DIR:-./opcov-iso}
SCRIPT=${OPCOV_SCRIPT:-./op_coverage.py}
TMPD=${TMPDIR:-/tmp}
mkdir -p "$ISOTEST_DIR"
SRC=$RETEST_DIR/$TAG.jsonl
POI=$RETEST_DIR/$TAG.poison
ISO_JSONL=$ISOTEST_DIR/$TAG.jsonl
cp "$SRC" "$ISO_JSONL" 2>/dev/null || : > "$ISO_JSONL"
: > "$ISOTEST_DIR/$TAG.confirmed"
: > "$ISOTEST_DIR/$TAG.victims"
n=0
while IFS= read -r op; do
  [ -z "$op" ] && continue
  n=$((n+1))
  echo "=== $TAG iso $n: $op ==="
  rm -f "$TMPD/iso-one.jsonl" "$TMPD/iso-one.poison"
  : > "$TMPD/iso-one.jsonl"
  : > "$TMPD/iso-one.poison"
  timeout 150 "$VENV/bin/python" "$SCRIPT" "$TMPD/iso-one.jsonl" "$TMPD/iso-one.poison" --only "$op" >/dev/null 2>&1
  rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "$op" >> "$ISOTEST_DIR/$TAG.confirmed"
    echo "    CONFIRMED (rc=$rc)"
  else
    echo "$op" >> "$ISOTEST_DIR/$TAG.victims"
    cat "$TMPD/iso-one.jsonl" >> "$ISO_JSONL" 2>/dev/null || true
    echo "    RESOLVED"
  fi
done < "$POI"
echo "ISO-DONE $TAG confirmed=$(wc -l < "$ISOTEST_DIR/$TAG.confirmed") victims=$(wc -l < "$ISOTEST_DIR/$TAG.victims")"

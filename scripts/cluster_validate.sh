#!/usr/bin/env bash
set -euo pipefail

ROOT="${1:-$PWD}"
GPU="${2:-0}"
RUN_ROOT="${RUN_ROOT:-$HOME/runs/dyan}"
# Run ids default to the current date.  They are internal archive names and
# must not carry release numbers into the public documentation.
STAMP="${STAMP:-$(date +%Y%m%d)}"
PERSISTENT_RUN="${PERSISTENT_RUN:-persistent_${STAMP}}"
MULTIPERIOD_RUN="${MULTIPERIOD_RUN:-multiperiod_${STAMP}}"
BINDING_RUN="${BINDING_RUN:-binding_${STAMP}}"
GRAPH_RUN="${GRAPH_RUN:-graph_${STAMP}}"
CONFORMANCE_RUN="${CONFORMANCE_RUN:-conformance_${STAMP}}"
MAIN_RUN="${MAIN_RUN:-main_${STAMP}}"
AUDIT_RUN="${AUDIT_RUN:-cluster_audit_${STAMP}.md}"
RUN_BINDING="${RUN_BINDING:-1}"
RUN_GRAPH="${RUN_GRAPH:-1}"
FORMAL="${FORMAL:-1}"
BUILD_METADATA="${BUILD_METADATA:-$ROOT/cuosqp/build/build_metadata.json}"
export CUOSQP_BUILD_METADATA="$BUILD_METADATA"

cd "$ROOT"

echo "[cluster] root=$ROOT gpu=$GPU"
echo "[cluster] source=$(git -c safe.directory="$ROOT" -C "$ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
python scripts/cluster_preflight.py \
  --project-root "$ROOT" \
  --run-root "$RUN_ROOT" \
  --gpu "$GPU"
python -c "from scripts.run_all import project_fingerprint; print('[cluster] fingerprint=' + project_fingerprint())"

VERIFY_ARGS=(
  --require-build-provenance
  --require-external-run-root
)
if [[ "$FORMAL" == "1" ]]; then
  if [[ -n "$(git -c safe.directory="$ROOT" -C "$ROOT" status --porcelain --untracked-files=all)" ]]; then
    echo "[cluster] error: formal validation requires a clean Git worktree"
    echo "[cluster] use FORMAL=0 only for a non-reportable diagnostic run"
    exit 1
  fi
  VERIFY_ARGS+=(--require-clean-git)
else
  echo "[cluster] warning: FORMAL=0 diagnostic run; results are not reportable"
fi

python -m pytest -q
python -m compileall -q portfolio scripts experiments tests
python -m pyflakes portfolio scripts experiments tests

# Build the single-precision and double-precision CUDA solvers used by the
# structured full5 runners. The cluster build script detects the CUDA toolkit
# and compute capability.
python scripts/build.py --skip-cpu --skip-um --metadata-out "$BUILD_METADATA"

python scripts/run_all.py \
  --profile conformance \
  --run-root "$RUN_ROOT" \
  --run-id "$CONFORMANCE_RUN" \
  --gpu "$GPU" \
  --skip-build \
  --overwrite
python scripts/verify_run.py "$RUN_ROOT/$CONFORMANCE_RUN" \
  "${VERIFY_ARGS[@]}"

python scripts/run_all.py \
  --profile main \
  --run-root "$RUN_ROOT" \
  --run-id "$MAIN_RUN" \
  --gpu "$GPU" \
  --skip-build \
  --skip-plots \
  --only full5_summary \
  --overwrite
python scripts/verify_run.py "$RUN_ROOT/$MAIN_RUN" \
  "${VERIFY_ARGS[@]}"

python scripts/run_all.py \
  --profile persistent \
  --run-root "$RUN_ROOT" \
  --run-id "$PERSISTENT_RUN" \
  --gpu "$GPU" \
  --skip-build \
  --overwrite
python scripts/verify_run.py "$RUN_ROOT/$PERSISTENT_RUN" \
  "${VERIFY_ARGS[@]}"

python scripts/run_all.py \
  --profile multiperiod \
  --run-root "$RUN_ROOT" \
  --run-id "$MULTIPERIOD_RUN" \
  --gpu "$GPU" \
  --skip-build \
  --overwrite
python scripts/verify_run.py "$RUN_ROOT/$MULTIPERIOD_RUN" \
  "${VERIFY_ARGS[@]}"

if [[ "$RUN_BINDING" == "1" ]]; then
  python scripts/run_all.py \
    --profile binding \
    --run-root "$RUN_ROOT" \
    --run-id "$BINDING_RUN" \
    --gpu "$GPU" \
    --skip-build \
    --overwrite
  python scripts/verify_run.py "$RUN_ROOT/$BINDING_RUN" \
    "${VERIFY_ARGS[@]}"
fi

if [[ "$RUN_GRAPH" == "1" ]]; then
  python scripts/run_all.py \
    --profile graph \
    --run-root "$RUN_ROOT" \
    --run-id "$GRAPH_RUN" \
    --gpu "$GPU" \
    --skip-build \
    --overwrite
  python scripts/verify_run.py "$RUN_ROOT/$GRAPH_RUN" \
    "${VERIFY_ARGS[@]}"
fi

AUDIT_ARGS=(
  --persistent-run "$RUN_ROOT/$PERSISTENT_RUN"
  --multiperiod-run "$RUN_ROOT/$MULTIPERIOD_RUN"
  --require-build-provenance
  --require-external-run-root
  --out "$RUN_ROOT/$AUDIT_RUN"
)
if [[ "$FORMAL" == "1" ]]; then
  AUDIT_ARGS+=(--require-clean-git)
fi
if [[ "$RUN_BINDING" == "1" ]]; then
  AUDIT_ARGS+=(--binding-run "$RUN_ROOT/$BINDING_RUN")
fi
if [[ "$RUN_GRAPH" == "1" ]]; then
  AUDIT_ARGS+=(--graph-run "$RUN_ROOT/$GRAPH_RUN")
fi
python scripts/audit_cluster_results.py "${AUDIT_ARGS[@]}"

if [[ "${CHECK_REPORT_VALUES:-0}" == "1" ]]; then
  python scripts/formal_report_values.py \
    --comparison "$RUN_ROOT/$MAIN_RUN/portfolio/full5_comparison.csv" \
    --macros-out report/formal_values.tex \
    --check
fi

echo "[cluster] validation complete"
echo "[cluster] conformance: $RUN_ROOT/$CONFORMANCE_RUN"
echo "[cluster] main:        $RUN_ROOT/$MAIN_RUN"
echo "[cluster] persistent:  $RUN_ROOT/$PERSISTENT_RUN"
echo "[cluster] multiperiod: $RUN_ROOT/$MULTIPERIOD_RUN"
if [[ "$RUN_BINDING" == "1" ]]; then
  echo "[cluster] binding:     $RUN_ROOT/$BINDING_RUN"
fi
if [[ "$RUN_GRAPH" == "1" ]]; then
  echo "[cluster] graph:       $RUN_ROOT/$GRAPH_RUN"
fi
echo "[cluster] audit:       $RUN_ROOT/$AUDIT_RUN"

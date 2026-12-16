#!/bin/bash
#SBATCH --job-name=KM32_LCO_stage3
#SBATCH --account=gts-ikimchi3
#SBATCH --partition=cpu-large
#SBATCH --qos=inferno
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=192G
#SBATCH --time=3-00:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/stage3_%A_%a.out
#SBATCH --error=logs/stage3_%A_%a.err
set -euo pipefail

PKG="${REPRO_DIR:-${SLURM_SUBMIT_DIR:?}}"
PY="${PYTHON_BIN:-/storage/scratch1/4/mli826/conda_envs/diverge-test/bin/python}"
BINARY="${DIVERGE_BINARY:-/storage/home/hcoda1/4/mli826/.local/lib/python3.10/site-packages/diverge/libdivERGe.so}"
DIVERGE_SRC="${DIVERGE_SOURCE:-/storage/scratch1/4/mli826/divERGe_test_run/official/diverge/src}"
OUT="${OUTPUT_ROOT:-/storage/scratch1/4/mli826/kagome_TUfRG_32x32_reproduction}"
CASE="$OUT/lnn0p5_U3p0_V1p5_nk32_nkf32"

export PYTHONPATH="$PKG/flow:$PKG/diagnosis${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

[[ -x "$PY" && -f "$BINARY" && -f "$DIVERGE_SRC/diverge_model.h" ]] || { echo 'Missing Python/divERGe binary/source headers' >&2; exit 2; }
[[ -s "$CASE/metadata.json" ]] || { echo "Flow not completed: $CASE" >&2; exit 2; }

# Precritical iteration is selected from metadata (normally iter_0072), not hard-coded.
if [[ "${SLURM_ARRAY_TASK_ID:?}" == 0 ]]; then
  SNAP=$("$PY" - "$CASE/metadata.json" <<'PY'
import sys,json
m=json.load(open(sys.argv[1]))
assert m.get('status')=='success',m.get('status')
s=[x['name'] for x in m['snapshots'] if x['name']!='final']
assert len(s)==1,s
print(s[0])
PY
)
elif [[ "$SLURM_ARRAY_TASK_ID" == 1 ]]; then SNAP=final
else echo 'Unknown array ID' >&2; exit 3
fi

SNAPDIR="$CASE/snapshots/$SNAP"
RESULT="$OUT/diagnosis/$SNAP"
for file in "$SNAPDIR/O.dvg" "$SNAPDIR/T.dvg" "$SNAPDIR/metadata.json" "$PKG/diagnosis/TUfRG_restore.c"; do
  [[ -f "$file" ]] || { echo "MISSING $file" >&2; exit 4; }
done
[[ ! -e "$RESULT" ]] || { echo "Refusing overwrite: $RESULT" >&2; exit 5; }
mkdir -p "$RESULT"
cd "$PKG"
printf 'BEGIN STAGE3 snap=%s job=%s\n' "$SNAP" "${SLURM_JOB_ID:-NA}"
"$PY" -u "$PKG/flow/TUfRG_archive.py" \
  --case "$SNAPDIR" --binary "$BINARY" --require-soc \
  --json "$RESULT/archive_preflight.json"
"$PY" -u "$PKG/diagnosis/TUfRG_diagnose.py" \
  --case "$SNAPDIR" --out-dir "$RESULT" \
  --diverge-src "$DIVERGE_SRC" --binary "$BINARY" \
  --c-bridge "$PKG/diagnosis/TUfRG_restore.c" \
  --require-soc --ph-q trim
"$PY" -u "$PKG/diagnosis/stage3_final_gate.py" --out-dir "$RESULT"
printf 'STAGE3_COMPLETE snapshot=%s\n' "$SNAP"

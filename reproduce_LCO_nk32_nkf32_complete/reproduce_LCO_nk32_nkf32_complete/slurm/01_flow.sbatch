#!/bin/bash
#SBATCH --job-name=KM32_LCO_flow
#SBATCH --account=gts-ikimchi3
#SBATCH --partition=cpu-large
#SBATCH --qos=inferno
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=384G
#SBATCH --time=5-00:00:00
#SBATCH --output=logs/flow_%j.out
#SBATCH --error=logs/flow_%j.err
set -euo pipefail

# Submit from the extracted reproduction folder, not from GitHub root.
PKG="${REPRO_DIR:-${SLURM_SUBMIT_DIR:?}}"
PY="${PYTHON_BIN:-/storage/scratch1/4/mli826/conda_envs/diverge-test/bin/python}"
BINARY="${DIVERGE_BINARY:-/storage/home/hcoda1/4/mli826/.local/lib/python3.10/site-packages/diverge/libdivERGe.so}"
OUT="${OUTPUT_ROOT:-/storage/scratch1/4/mli826/kagome_TUfRG_32x32_reproduction}"

[[ -f "$PKG/flow/run_sparse_two.py" && -f "$PKG/flow/TUfRG_model.py" ]] || { echo "Invalid package: $PKG" >&2; exit 2; }
[[ -x "$PY" && -f "$BINARY" ]] || { echo 'Missing audited Python/divERGe runtime' >&2; exit 2; }
export PYTHONPATH="$PKG/flow:$PKG/diagnosis${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

cd "$PKG"
printf 'BEGIN FRG job=%s at %s\n' "${SLURM_JOB_ID:-NA}" "$(date -Is)"
"$PY" -u "$PKG/flow/run_sparse_two.py" \
  --lambda-nn 0.5 --root "$OUT" --binary "$BINARY" \
  --niter 120 --maxvert 100 --precritical-threshold 35
printf 'END FRG at %s\n' "$(date -Is)"

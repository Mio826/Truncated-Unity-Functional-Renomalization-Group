#!/bin/bash
#SBATCH --job-name=KM32f32_LCO05
#SBATCH --account=gts-ikimchi3
#SBATCH --partition=cpu-large
#SBATCH --qos=inferno
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=384G
#SBATCH --time=5-00:00:00
#SBATCH --output=diagnosis/logs/KM32f32_LCO05_%j.out
#SBATCH --error=diagnosis/logs/KM32f32_LCO05_%j.err
set -euo pipefail

# Single-point adaptation of the validated three-SOC array.
# Requires the ORIGINAL matching versions of:
#   TUfRG_model.py, TUfRG_runner.py, TUfRG_archive.py,
#   nk32f32_soc3/run_sparse_two.py, and audited divERGe.
# Wrapper fixes U=3, V1=1.5, V2=V3=0, nk=nkf=32,
# lambda_nnn=0, target filling 5/12, TU distance 2.01,
# and the rest of the physical + flow conventions.

RUNS=/storage/home/hcoda1/4/mli826/scratch/divERGe_test_run/runs
PY=/storage/scratch1/4/mli826/conda_envs/diverge-test/bin/python
BINARY=/storage/home/hcoda1/4/mli826/.local/lib/python3.10/site-packages/diverge/libdivERGe.so
# New output root: the wrapper refuses to overwrite existing cases.
OUT="$RUNS/nk32_nkf32_SOC_convergence_reproduction"
cd "$RUNS"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$RUNS${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

for file in TUfRG_model.py TUfRG_runner.py TUfRG_archive.py nk32f32_soc3/run_sparse_two.py; do
    [[ -f "$RUNS/$file" ]] || { echo "MISSING $RUNS/$file" >&2; exit 2; }
done
[[ -f "$BINARY" && -x "$PY" ]] || { echo 'Missing Python or binary' >&2; exit 2; }

echo "START $(date -Is) job=${SLURM_JOB_ID:-unknown} U=3 V1=1.5 lambda_nn=0.5 nk=32 nkf=32"
"$PY" nk32f32_soc3/run_sparse_two.py \
  --lambda-nn 0.5 --root "$OUT" --binary "$BINARY" \
  --niter 120 --maxvert 100 --precritical-threshold 35

echo "END $(date -Is)"

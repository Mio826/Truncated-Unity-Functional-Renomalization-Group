# Standalone reproduction — Kagome NN-SOC LCO, 32 × 32

**Goal:** Reproduce the *FRG flow* **and** the verified *Stage-3 physical-source diagnosis* at

\[
(U,V_1,V_2,V_3)=(3,1.5,0,0)t,\qquad
(\lambda_{\rm NN},\lambda_{\rm NNN},\lambda_R)=(0.5,0,0)t,\qquad
n=5/12,\quad N_k=N_{kf}=32.
\]

This is a **self-contained project-Python/C source directory**; it does **not** import any Python or C file from the main GitHub repository. It still needs the external, audited **divERGe v0.10** installation (Python package, `libdivERGe.so`, and compatible C headers), NumPy, Python, and GCC/OpenMP. A new environment may need a fresh toolchain audit.

> **Status:** This package was reconstructed from the historical flow wrapper and archived text of the Stage-3 source modules. The Python scripts pass syntax/import/small-source checks, both archived Stage-3 reports pass the independent gate, and the C bridge passes syntax-only compilation against the saved divERGe headers. The reconstructed end-to-end workflow has **not** been rerun on PACE, so complete numerical reproduction remains to be confirmed. The original deleted PACE wrapper was not byte-for-byte attested.

## Minimal structure

```text
reproduce_LCO_nk32_nkf32_complete/
  README.md
  flow/
    TUfRG_model.py         # independent frozen Kagome model / interactions
    TUfRG_runner.py        # reusable tested Euler/postprocess helpers
    TUfRG_archive.py       # T/O format and audited-binary sanity checks
    run_sparse_two.py      # one-point FRG with precritical + final O.dvg
  diagnosis/
    TUfRG_restore.c        # **native divERGe** p/d/m full projection from O.dvg
    TUfRG_physics.py       # signed PH/Cooper kernels, physical source bases
    TUfRG_diagnose.py      # Stage-3 q-resolved eigenmodes and response
    stage3_final_gate.py   # independent eigenspace/report validation
  slurm/
    01_flow.sbatch
    02_stage3.sbatch
  reference_outputs/
    F.dat, T.dvg, metadata.json
    iter_0072/{diagnosis.json,leading_modes.npz,stage3_final_gate.json}
    final/{diagnosis.json,leading_modes.npz,stage3_final_gate.json}
  compare_results.py       # numeric reproduction regression
  verify_bundle.py         # SHA256 archive integrity
  manifest_sha256.json
  .gitignore
```

**Not included (deliberately):** historical sbatch drafts, the 0.1/0.3 scan scripts, duplicate second copies of model/runner/archive sources, `__pycache__`, or large raw `O.dvg` files (~26.50 GB each). They will be regenerated on PACE. The Stage-4B physical-current continuity/plaquette analysis is a separate workflow and is not claimed by this Stage-3 package.

## 1. Setup / preflight on PACE

Copy the entire **inner folder** `reproduce_LCO_nk32_nkf32_complete/` into your repository. On PACE, open that folder:

```bash
cd /path/to/your/repository/reproduce_LCO_nk32_nkf32_complete
mkdir -p logs
PY=/storage/scratch1/4/mli826/conda_envs/diverge-test/bin/python
"$PY" verify_bundle.py
"$PY" -m py_compile flow/*.py diagnosis/*.py compare_results.py verify_bundle.py
bash -n slurm/01_flow.sbatch
bash -n slurm/02_stage3.sbatch
```

This package uses environment variables; **no code from parent directories is needed**. If the historic PACE paths have changed, override these variables at submission:

- `PYTHON_BIN`: Python executable where divERGe is installed.
- `DIVERGE_BINARY`: path to audited `libdivERGe.so` (SHA256 must match below).
- `DIVERGE_SOURCE`: path to `src` directory with `diverge_model.h` and `tu/diverge_interface.h`.
- `OUTPUT_ROOT`: external scratch output folder. By default it is `/storage/scratch1/4/mli826/kagome_TUfRG_32x32_reproduction`, **outside the repository**.
- `REPRO_DIR`: optionally override the package directory (defaults to the directory where `sbatch` was submitted).

Keep the new `O.dvg` files **on scratch**, never push them to GitHub.

### External divERGe fingerprint

The flow wrapper and archive-checker require `libdivERGe.so` SHA256:

```text
cd300dd6ccc9b1f972ff8d93a3478db0695ba1465e3423951bdb9674d3e4e69b
```

The Stage-3 C bridge uses matching `diverge_model.h` and `tu/diverge_interface.h`; a different source checkout is **not** assumed ABI-compatible. Historical audited source checkout was `a9cbf9be0fe73b73621154e7c3c1d8959429dc0a` (verify locally). The exact historic package/environment dependencies are not fully frozen. Record `gcc --version`, `$PY --version`, the divERGe source commit and Slurm job IDs for any new reproduction.

## 2. FRG flow (one Slurm job)

From the reproduction folder:

```bash
sbatch slurm/01_flow.sbatch
squeue -u "$USER"
```

Flow parameters: `t=1`, `fixed_filling=5/12`, `filling_ngrid=120`, `tu_distance=2.01`, `nff=141`, `flow_mode=tu`, `channels=PCD`, official `s1=-1` D-channel density interaction convention, `tu_channel_calc_project=0`, 120 Euler steps at most, `maxvert=100`, `dLambda_fac=0.1`, `dLambda_fac_scale=1.0`, `tu_lingap_solver_mode=sss`, 16 decomposition/singular values. Slurm: `gts-ikimchi3`, `cpu-large`, `inferno`, 8 CPUs, 384 GB, five days.

The wrapper intentionally saves **at most two** postprocessed snapshots: the *first continuing* step with vertex maximum `>=35` (historically `iter_0072`), and `final` at the actual last Euler step (`iter_0075`). It refuses to overwrite an existing case directory, including failed partial results.

Outputs appear under:

```text
$OUTPUT_ROOT/lnn0p5_U3p0_V1p5_nk32_nkf32/
  F.dat, T.dvg, metadata.json
  snapshots/iter_XXXX/{O.dvg,T.dvg -> ../../T.dvg,metadata.json}
  snapshots/final/{O.dvg,T.dvg -> ../../T.dvg,metadata.json}
```

Do not manually relocate an individual `O.dvg` without preserving its `T.dvg` and metadata. `O.dvg` is a postprocessed snapshot, not a restart checkpoint.

## 3. Stage-3 diagnosis (two Slurm array tasks)

**After the flow is successful** (`metadata.json` status `success`):

```bash
sbatch slurm/02_stage3.sbatch
```

`--array=0-1` diagnoses the single precritical snapshot and the final snapshot. The precritical label is read from metadata; it is not hard-coded. Each task does the full chain:

```text
T.dvg + O.dvg
 -> TUfRG_archive.inspect_case (binary/header/geometry check)
 -> TUfRG_restore.c (native divERGe full p,d,m crossing projection)
 -> TUfRG_physics.py (signed integrated loop + physical source basis)
 -> TUfRG_diagnose.py (Gamma, M_a, M_b, M_c PH; Gamma Cooper)
 -> stage3_final_gate.py (independent degeneracy/projector/gate checks)
 -> diagnosis.json + leading_modes.npz + stage3_final_gate.json
```

The source-backed projection **does not** substitute raw P/C/D directly for full physical vertex matrices. The source basis is Hermitian only at self-inverse q (Γ and three M points), not generic Brillouin-zone momenta. This is not a global-q phase diagram proof. Each task uses 8 CPUs / 192 GB / three days; the original `O.dvg` stays read-only. Results are stored under `$OUTPUT_ROOT/diagnosis/{iter_XXXX,final}`. All output paths are exclusive; do not rerun the diagnosis job into an existing result folder.

## 4. Check reproduced numbers

```bash
PY=/storage/scratch1/4/mli826/conda_envs/diverge-test/bin/python
OUT=/storage/scratch1/4/mli826/kagome_TUfRG_32x32_reproduction
"$PY" compare_results.py --output-root "$OUT"
```

The archived reference reports:

| Quantity | Precritical (`iter_0072`) | Final (`iter_0075`) |
|---|---:|---:|
| M-point longitudinal TR-odd eigenvalue | 149.279677 | 37284.168759 |
| Stage-3 validation | PASS | PASS |
| Flow cutoff | see `metadata.json` | `0.010008449668664625` |

At the final M-point LCO-like leading mode, normalized **gap/source squared-norm weights** are approximately `78.1309%` imaginary charge bond and `21.8688%` real longitudinal spin bond (plus a tiny on-site contribution). These are **not** current-strength percentages or equilibrium expectation values. Normalized eigenmode/degenerate-subspace weights are the central physical benchmark. All three M points should be equivalent within numerical tolerance.

Additional historical checks: 76 flow steps; final vertex max `1161.697988500934`; `nff=141`; `O.dvg` size `26503301213` bytes per snapshot. Reported numerical eigenspace weights, rather than raw floating-point eigenvectors, are the robust comparison objects because eigenvectors can have arbitrary phase and degeneracy rotations.

## 5. Reproduction and science boundaries

- The original deleted PACE `run_sparse_two.py` was reconstructed from a historical code record; the original **cannot** now be byte-compared. The Stage-3 files here were likewise transcribed from archived indexed source text into a compatible self-contained implementation; these files are **not** claimed to be byte-for-byte identical to the historic PACE copies.
- The restored full native C projector passed syntax-only compilation against archived divERGe headers, but was not linked and executed against the production `.so` in this environment. Run the PACE stages to validate the full pipeline. Passing archived Stage-3 validation does not imply that the newly transcribed projection bridge has been end-to-end retested.
- This computation diagnoses the *leading signed branch in sampled Γ/M sectors*; it does **not** establish a self-consistent equilibrium current pattern, physical current continuity, a Ward identity, or a unique triple-M free-energy minimum.
- If you change core source files, save a **new versioned folder/manifest** instead of silently changing this reproduction target. If you move the folder, the Slurm submission can still work as long as you submit from its root and the external runtime paths are valid.

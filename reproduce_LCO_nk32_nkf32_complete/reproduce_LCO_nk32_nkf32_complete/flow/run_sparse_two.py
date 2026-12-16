#!/usr/bin/env python3
"""Sparse two-snapshot wrapper for the audited Kagome TUfRG model/runner.

Run only on PACE in the original runs/ directory. Reuses TUfRG_model.py,
TUfRG_runner.py and installed divERGe. No changes to physics, kernels,
flow integrator, postprocess configuration, or diagnosis.

Saves at most two postprocessed O.dvg files per case:
  - first precritical step with Bmax >= threshold AND euler_next=True
  - final RG step (including when niter cap is reached)
No intermediate rolling O history. This is NOT an exact final-two-ITERATIONS
checkpoint, and O.dvg cannot be used to resume an interrupted flow.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np

import TUfRG_model as km
import TUfRG_runner as runner
import TUfRG_archive as archive

VERIFIED_SHA256 = 'cd300dd6ccc9b1f972ff8d93a3478db0695ba1465e3423951bdb9674d3e4e69b'
FIELDNAMES = ['iter', 'Lambda', 'dLambda', 'loop_pp', 'loop_ph',
              'chan_P', 'chan_C', 'chan_D', 'vertex_max', 'euler_next']


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save_meta(path: Path, obj: dict) -> None:
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(runner._json_safe(obj), indent=2, sort_keys=True) + '\n')
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lambda-nn', type=float, required=True, choices=(0.1, 0.3, 0.5))
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--precritical-threshold', type=float, default=35.0)
    parser.add_argument('--niter', type=int, default=120)
    parser.add_argument('--maxvert', type=float, default=100.0)
    args0 = parser.parse_args()

    assert 0.0 < args0.precritical_threshold < args0.maxvert
    binary = args0.binary.resolve(strict=True)
    checksum = sha256(binary)
    if checksum != VERIFIED_SHA256:
        raise RuntimeError(f'Unaudited divERGe binary: {checksum}, expected {VERIFIED_SHA256}')

    tag = f'lnn{str(args0.lambda_nn).replace(".", "p")}_U3p0_V1p5_nk32_nkf32'
    root = args0.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    case_dir = root / tag
    # Do not overwrite completed OR partially failed historical work.
    case_dir.mkdir(parents=False, exist_ok=False)

    args = runner.parse_args([
        '--U', '3.0', '--V1', '1.5', '--V2', '0', '--V3', '0',
        '--t', '1', '--lambda-nn', str(args0.lambda_nn),
        '--lambda-nnn', '0', '--lambda-rashba', '0',
        '--filling-mode', 'fixed_filling', '--target-filling', str(5 / 12),
        '--filling-ngrid', '120', '--nk', '32', '--nkf', '32',
        '--tu-distance', '2.01', '--niter', str(args0.niter),
        '--maxvert', str(args0.maxvert), '--dLambda-fac', '0.1',
        '--dLambda-fac-scale', '1.0',
        '--flow-mode', 'tu', '--channels', 'PCD',
        '--tu-channel-calc-project', '0',
        '--vertex-convention', 'official_s1minus1',
        '--tu-n-decomp-values', '16', '--tu-n-singular-values', '16',
        '--tu-lingap-solver-mode', 'sss',
        '--outdir', str(root), '--tag', tag,
    ])

    params = runner.make_params(args, U=3.0, V1=1.5, V2=0.0, V3=0.0)
    mesh = runner.make_mesh(args)
    params.validate()
    mesh.validate()
    if (mesh.nk, mesh.nkf) != (32, 32):
        raise RuntimeError('Mesh preflight failed')

    tfile = case_dir / 'T.dvg'
    ffile = case_dir / 'F.dat'
    mfile = case_dir / 'metadata.json'
    meta = {
        'case': tag, 'input_params': asdict(params), 'mesh': asdict(mesh),
        'vertex_convention': args.vertex_convention,
        'output_dir': str(case_dir), 'status': 'initializing',
        'binary_sha256': checksum,
        'snapshot_policy': {
            'max_O_files': 2, 'precritical_threshold': args0.precritical_threshold,
            'precritical_requires_euler_continue': True,
            'final_saved_at_actual_last_step': True,
        },
        'files': {'T': str(tfile), 'F': str(ffile), 'metadata': str(mfile)},
        'snapshots': [],
    }
    save_meta(mfile, meta)

    import diverge
    runner.diverge = diverge  # reuse tested runner helpers
    model = step = None
    started = False
    try:
        diverge.init(None, None)
        started = True
        try:
            diverge.mpi_loglevel_set(1)
        except Exception:
            pass
        model = km.build_model(
            params=params, mesh=mesh, name=tag.encode(),
            model_outfile=str(tfile), call_tu=True,
            validate_sanity=True, vertex_convention='official_s1minus1',
        )
        meta['model_summary'] = km.model_summary(model)
        meta['status'] = 'running'
        save_meta(mfile, meta)

        step = diverge.flow_step_init(model, 'tu', 'PCD')
        eu = runner.configure_euler(args)
        max_vert = np.zeros(1, dtype=np.float64)
        max_loop = np.zeros(2, dtype=np.float64)
        max_chan = np.zeros(3, dtype=np.float64)
        precritical_saved = False
        stopped_by_backend = False
        lastrow = None
        lastit = -1

        def write_snapshot(label: str, row: dict) -> None:
            snapshot = case_dir / 'snapshots' / label
            snapshot.mkdir(parents=True, exist_ok=False)
            # Stage-3 diagnosis requires T.dvg, O.dvg and metadata.json
            # together. T is a tiny symlink; metadata is an independent small
            # snapshot-specific copy so precritical provenance stays correct
            # even after the flow advances or the job is interrupted.
            (snapshot / 'T.dvg').symlink_to('../../T.dvg')
            ofile = snapshot / 'O.dvg'
            print(f'SNAPSHOT_BEGIN {label} iter={row["iter"]} lambda={row["Lambda"]:.12g}', flush=True)
            post = runner.postprocess(step, args, ofile)
            if ofile.stat().st_size <= 2048:
                raise RuntimeError(f'Invalid/truncated O.dvg at {ofile}')
            meta['postprocess_report'] = post
            meta['snapshots'].append({
                'name': label, 'iter': row['iter'], 'Lambda': row['Lambda'],
                'vertex_max': row['vertex_max'],
                'O_size_bytes': ofile.stat().st_size,
                'O': str(ofile),
            })
            save_meta(mfile, meta)
            snapshot_meta = dict(meta)
            snapshot_meta['status'] = 'snapshot_available'
            snapshot_meta['snapshot'] = {'name': label, 'iter': row['iter'],
                                         'Lambda': row['Lambda'],
                                         'vertex_max': row['vertex_max']}
            snapshot_meta['files'] = {
                'T': str(snapshot / 'T.dvg'), 'O': str(ofile),
                'metadata': str(snapshot / 'metadata.json'), 'F': str(ffile),
            }
            snapshot_meta['flow_report'] = {
                'flow_file': str(ffile), 'n_steps_completed': row['iter'] + 1,
                'last_row': row, 'snapshot_partial_flow': label != 'final',
            }
            save_meta(snapshot / 'metadata.json', snapshot_meta)
            # Header/geometry/binary gate reads only a few KB of O.dvg.
            verified = archive.inspect_case(snapshot, binary=binary, require_soc=True)
            print(f'SNAPSHOT_VERIFIED {label} bytes={ofile.stat().st_size} '
                  f'nff={verified["O"]["nff"]} nq={verified["O"]["nq"]}', flush=True)

        with ffile.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            writer.writeheader()
            f.flush()
            for it in range(int(args.niter)):
                diverge.flow_step_euler(step, eu.Lambda, eu.dLambda)
                diverge.flow_step_vertmax(step, max_vert.ctypes.data)
                diverge.flow_step_loopmax(step, max_loop.ctypes.data)
                diverge.flow_step_chanmax(step, max_chan.ctypes.data)
                row = {
                    'iter': it, 'Lambda': float(eu.Lambda),
                    'dLambda': float(eu.dLambda),
                    'loop_pp': float(max_loop[0]), 'loop_ph': float(max_loop[1]),
                    'chan_P': float(max_chan[0]), 'chan_C': float(max_chan[1]),
                    'chan_D': float(max_chan[2]),
                    'vertex_max': float(max_vert[0]),
                }
                if not all(np.isfinite(float(row[k])) for k in FIELDNAMES[:-1] if k != 'iter'):
                    raise FloatingPointError(f'Nonfinite FRG row {row}')
                ok = bool(diverge.euler_next(diverge.byref(eu), max_vert[0]))
                row['euler_next'] = ok
                writer.writerow(row)
                f.flush()
                print(f'FLOW_ROW {it} Lambda {row["Lambda"]:.12g} '
                      f'vertex {row["vertex_max"]:.12g} euler_next {ok}', flush=True)
                lastrow = row
                lastit = it
                # Only one nonfinal snapshot, and do not save it on the stopping step.
                if (not precritical_saved and ok and
                        row['vertex_max'] >= args0.precritical_threshold):
                    write_snapshot(f'iter_{it:04d}', row)
                    precritical_saved = True
                if not ok:
                    stopped_by_backend = True
                    break

        if lastrow is None:
            raise RuntimeError('No Euler step completed')
        meta['flow_report'] = {
            'flow_file': str(ffile), 'n_steps_completed': lastit + 1,
            'last_row': lastrow,
            'stopped_by_euler_next': stopped_by_backend,
            'reached_iteration_cap': not stopped_by_backend,
        }
        save_meta(mfile, meta)
        write_snapshot('final', lastrow)
        meta['status'] = 'success' if stopped_by_backend else 'iteration_cap_reached'
        save_meta(mfile, meta)
        final_snapshot_meta = json.loads((case_dir / 'snapshots' / 'final' / 'metadata.json').read_text())
        final_snapshot_meta['status'] = meta['status']
        final_snapshot_meta['flow_report'] = meta['flow_report']
        save_meta(case_dir / 'snapshots' / 'final' / 'metadata.json', final_snapshot_meta)
        print(f'CASE_FINISHED {tag} status={meta["status"]} '
              f'snapshots={len(meta["snapshots"])}', flush=True)
        return 0 if stopped_by_backend else 3
    except BaseException as exc:
        meta['status'] = 'failed'
        meta['error'] = f'{type(exc).__name__}: {exc}'
        save_meta(mfile, meta)
        raise
    finally:
        if step is not None:
            try:
                diverge.flow_step_free(step)
            except Exception as exc:
                print('WARN flow_step_free:', repr(exc), flush=True)
        if model is not None:
            try:
                diverge.model_free(model)
            except Exception as exc:
                print('WARN model_free:', repr(exc), flush=True)
        if started:
            try:
                diverge.finalize()
            except Exception as exc:
                print('WARN diverge.finalize:', repr(exc), flush=True)


if __name__ == '__main__':
    raise SystemExit(main())

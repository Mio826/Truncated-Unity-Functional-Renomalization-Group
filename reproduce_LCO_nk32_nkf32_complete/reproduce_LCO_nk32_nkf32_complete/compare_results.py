#!/usr/bin/env python3
"""Compare a newly completed FRG + Stage-3 run to archived lambda_NN=0.5 outputs.

This comparison is a reproducibility regression, not a new phase classifier.
"""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
import numpy as np

CASE='lnn0p5_U3p0_V1p5_nk32_nkf32'

def rows(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))

def keyvalues(d):
    return d['q']['M_a']['longitudinal']['sectors']['TR_odd']

def check():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output-root',type=Path,required=True,
                    help='Root directory passed as --root to run_sparse_two.py')
    ap.add_argument('--rtol',type=float,default=1e-4,
                    help='Tolerance for flow and signed leading eigenvalues')
    args=ap.parse_args()
    root=Path(__file__).resolve().parent
    ref=root/'reference_outputs'
    case=args.output_root/CASE
    meta=json.loads((case/'metadata.json').read_text())
    assert meta['status']=='success',meta['status']
    assert meta['mesh']['nk']==32 and meta['mesh']['nkf']==32
    params=meta['input_params']
    for k,target in {'U':3.,'V1':1.5,'lambda_nn':.5,'lambda_nnn':0.,'V2':0.,'V3':0.}.items():
        assert abs(params[k]-target)<1e-10,(k,params[k])
    a,b=rows(ref/'F.dat'),rows(case/'F.dat')
    assert len(a)==len(b)==76,(len(a),len(b))
    for row in ('Lambda','dLambda','vertex_max'):
        v0=float(a[-1][row]);v1=float(b[-1][row]);ratio=abs(v1-v0)/max(1.,abs(v0))
        assert ratio<args.rtol,(row,v0,v1,ratio)
        print(f'FLOW {row}: reference={v0:.15g}, new={v1:.15g}, rel_scaled={ratio:.3e}')
    snaps=[x['name'] for x in meta['snapshots']]
    pre=[x for x in snaps if x!='final']
    assert len(pre)==1 and 'final' in snaps,snaps
    for s,rs in [(pre[0],'iter_0072'),('final','final')]:
        base=args.output_root/'diagnosis'/s
        report=json.loads((base/'diagnosis.json').read_text())
        gate=json.loads((base/'stage3_final_gate.json').read_text())
        reference=json.loads((ref/rs/'diagnosis.json').read_text())
        assert gate['status']=='STAGE3_FINAL_GATE_PASSED'
        assert report['status']=='PASSED'
        for M in ('M_a','M_b','M_c'):
            for sector in ('TR_odd','TR_even'):
                x=report['q'][M]['longitudinal']['sectors'][sector]['leading_real']
                y=reference['q'][M]['longitudinal']['sectors'][sector]['leading_real']
                assert abs(x-y)/max(1.,abs(y))<args.rtol,(s,M,sector,x,y)
        observed=keyvalues(report)['gap_coefficients']['by_source_type']
        expected=keyvalues(reference)['gap_coefficients']['by_source_type']
        assert set(observed)==set(expected),(s,observed,expected)
        for k,v in expected.items():
            assert abs(observed[k]-v)<args.rtol,(s,k,observed[k],v)
        print(f'{s}: PASS  M TR-odd={keyvalues(report)["leading_real"]:.9g}, '
              f'Im charge={observed.get("rho_imag_bond",0)*100:.5f}%, '
              f'Re spin={observed.get("Sz_real_bond",0)*100:.5f}%')
    print('REPRODUCTION_REFERENCE_COMPARISON_PASSED')
if __name__=='__main__':check()

#!/usr/bin/env python3
"""Independent Stage-3 report gate (diagnosis.json and leading_modes.npz only).

Verifies exact basis/projector-weight contracts and TRIM q coverage. Original
v1 gate semantics reconstructed from archived text; no diagnosis-module import.
"""
import argparse
import json
from pathlib import Path
import numpy as np

def source_type(label):
    parts=label.split(':');component=parts[0]
    if component in ('0','1','Sx','Sy'):
        name={'0':'rho','1':'Sz','Sx':'Sx','Sy':'Sy'}[component]
        kind={'on':'onsite','I':'imag_bond','R':'real_bond'}[parts[1]]
        return f'{name}_{kind}'
    return f'{component}_{"onsite" if parts[1]=="on" else "bond"}'

def check(path):
    data=json.loads((path/'diagnosis.json').read_text())
    assert data['status']=='PASSED' and not data['blockers'],data['blockers']
    cov=data['q_coverage']
    assert cov['PH']=='selected self-inverse q only'
    assert cov['PP']=='Gamma only'
    assert cov['is_full_BZ'] is False
    assert cov['q_minus_q_paired_generic'] is False
    assert cov['selected_count']==len(data['q_indices'])
    n_sectors=n_degenerate=0
    maxweight=maxortho=0.
    with np.load(path/'leading_modes.npz',allow_pickle=False) as stored:
        for q,datum in data['q'].items():
            for family in ('longitudinal','transverse','cooper'):
                if family not in datum:continue
                for sector,v in datum[family]['sectors'].items():
                    key=(f'{q}_{family}_{sector}' if family!='cooper' else
                         f'{q}_cooper_{sector.replace("+","plus").replace("-","minus")}')
                    n_sectors+=1
                    m=v['leading_multiplicity'];dim=v['dimension']
                    assert m>0 and v['dominant_real_branch'],key
                    n_degenerate+=(m>1)
                    labels=v['source_labels'];assert len(labels)==dim,key
                    for part,field in (('gap','gap_coefficients'),('response','induced_response_coefficients')):
                        B=stored[key+'_'+part+'_basis']
                        assert B.shape==(dim,m),(key,part,B.shape,dim,m)
                        ortho=np.linalg.norm(B.conj().T@B-np.eye(m))
                        maxortho=max(maxortho,float(ortho))
                        assert ortho<1e-8,(key,part,ortho)
                        weights=np.sum(np.abs(B)**2,axis=1)/m
                        assert np.isclose(weights.sum(),1.,atol=1e-9),(key,part)
                        typ={}
                        for lab,wt in zip(labels,weights):
                            k=source_type(lab)
                            typ[k]=typ.get(k,0.)+float(wt)
                        recorded=v[field]
                        assert recorded['rank']==m,(key,part)
                        assert recorded['definition']=='diag(orthogonal eigenspace projector) / rank'
                        assert set(typ)==set(recorded['by_source_type']),(key,part)
                        err=max(abs(x-recorded['by_source_type'][k]) for k,x in typ.items())
                        maxweight=max(maxweight,err)
                        assert err<1e-9,(key,part,err)
                        if m>1:
                            rng=np.random.default_rng(2718+m)
                            rand=rng.normal(size=(m,m))
                            if np.iscomplexobj(B) and family=='cooper':
                                rand=rand+1j*rng.normal(size=(m,m))
                            rot,_=np.linalg.qr(rand)
                            rotweights=np.sum(np.abs(B@rot)**2,axis=1)/m
                            assert np.max(np.abs(weights-rotweights))<1e-12,key
                    gap=stored[key+'_gap'];response=stored[key+'_response']
                    assert gap.shape==(dim,) and response.shape==(dim,)
                    assert np.linalg.norm(gap)>0 and np.linalg.norm(response)>0
                    Q=stored[key+'_gap_basis']
                    rel=np.linalg.norm(gap-Q@(Q.conj().T@gap))/np.linalg.norm(gap)
                    assert rel<1e-8,(key,'gap span',rel)
                    Qr=stored[key+'_response_basis']
                    rel=np.linalg.norm(response-Qr@(Qr.conj().T@response))/np.linalg.norm(response)
                    assert rel<1e-8,(key,'response span',rel)
                    assert v['subspace_eigenpair_relative_residual']<1e-8,key
        assert len(stored.files)==4*n_sectors,(len(stored.files),n_sectors)
    return {'status':'STAGE3_FINAL_GATE_PASSED','case':data.get('case_path'),
            'n_sectors':n_sectors,'n_degenerate_sectors':n_degenerate,
            'saved_eigenmode_arrays':4*n_sectors,
            'max_orthonormality_error':maxortho,
            'max_projector_type_weight_error':maxweight,
            'momentum_coverage':cov,'soc141_reference_checked':False}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out-dir',type=Path,required=True)
    args=p.parse_args()
    try:r=check(args.out_dir)
    except (AssertionError,ValueError,KeyError,OSError) as ex:
        p.exit(2,f'STAGE3_FINAL_GATE_FAILED: {ex}\n')
    (args.out_dir/'stage3_final_gate.json').write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps(r,indent=2))
if __name__=='__main__':main()

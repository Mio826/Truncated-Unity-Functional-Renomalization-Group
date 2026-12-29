"""Stochastic reconfiguration used for the zero-field and finite-field states."""
import numpy as np
from dataclasses import dataclass
from .sampling import sample, evaluate
from .estimators import grad_statistics, stat, reweights

def optimize_zero_field(m,q,a,seed,checkpoint=lambda q,history: None,active=None):
    """Trust-region SR. Final estimates ALWAYS from a new chain ensemble."""
    q=q.copy();active=np.arange(2,len(q)) if active is None else np.asarray(active)
    history=[];starts=None;stall=0
    for it in range(a.steps):
        X,sm=sample(m,q,a.samples,a.chains,a.burn if starts is None else a.reburn,
                    seed+it,a.workers,a.thin,starts)
        starts=X[:,-1,:].copy()
        r=evaluate(m,X,q,workers=a.workers)
        g,S,se=grad_statistics(r,a.chains)
        e=float(r['E'].real.mean())
        rec=dict(iteration=it,q=q.tolist(),energy_per_site=e/m.n,gradient=(g/m.n).tolist(),
                 gradient_SE=(se/m.n).tolist(),sampling_seconds=sm['seconds'],trials=[])
        Sa=S[np.ix_(active,active)]
        # Scale by each metric diagonal instead of damping weak NN directions using the largest Jastrow variance.
        scale=np.sqrt(np.maximum(np.diag(Sa),1e-5))
        metric=Sa/(scale[:,None]*scale[None,:])
        d=np.zeros(len(q))
        d[active]=-a.learning_rate*np.linalg.solve(metric+a.shift*np.eye(len(active)),g[active]/scale)/scale
        caps=np.full(len(q),.12);caps[:2]=min(.02,float(min(r['gaps']))*.5)
        d*=min(1.,1/max(1e-12,float(np.max(abs(d)/caps))))
        accepted=False
        for frac in (1.,.5,.25):
            cand=q+frac*d
            if np.max(abs(cand[2:]))>5 or np.max(abs(cand[:2]))>.2:continue
            try:
                rr=evaluate(m,X,cand,tangents=False,workers=a.workers)
                w,ess=reweights(r,rr)
            except (ValueError,FloatingPointError,np.linalg.LinAlgError):continue
            de=float(w@rr['E'].real-e)
            infl=len(w)*w*(rr['E'].real-w@rr['E'].real)-(r['E'].real-e)
            error=stat(infl,a.chains)['SE']
            rec['trials'].append(dict(fraction=frac,ESS_fraction=ess,delta_E_per_site=de/m.n,SE=error/m.n))
            if ess>=.55 and de<-max(.20*error,1e-10):
                q=cand;accepted=True;break
        rec['accepted']=accepted;history.append(rec);checkpoint(q,history)
        stall=0 if accepted else stall+1
        print('SR',it,'E/N',round(e/m.n,8),'accepted',accepted,'stall',stall,flush=True)
        if it+1>=a.min_steps and stall>=4:break
    X,sm=sample(m,q,a.final_samples,a.chains,a.final_burn,seed+100000,a.workers,a.thin)
    r=evaluate(m,X,q,workers=a.workers)
    return q,X,r,sm,history

def block_direction(g,S,active,rate,shift,caps,metric_radius):
    active=np.asarray(active); A=S[np.ix_(active,active)]
    scale=np.sqrt(np.maximum(np.diag(A),1e-5))
    metric=A/(scale[:,None]*scale[None,:])
    d=-rate*np.linalg.solve(metric+shift*np.eye(len(active)),g[active]/scale)/scale
    norm=np.sqrt(max(float(d@A@d),0.))
    d*=min(1.,metric_radius/max(norm,1e-15),min(caps/np.maximum(abs(d),1e-15)))
    out=np.zeros(len(g));out[active]=d
    return out

def optimize_finite_field(m,q,h,a,seed,checkpoint=lambda q,history: None):
    q=np.array(q,float,copy=True);history=[];starts=None;stall=0
    for it in range(a.steps):
        ns=a.samples if it<a.steps//3 else (a.polish_samples if it>=a.steps-6 else a.refine_samples)
        X,sm=sample(m,q,ns,a.chains,a.burn if starts is None else a.reburn,
                    seed+it,a.workers,a.thin,starts)
        starts=X[:,-1,:].copy()
        r=evaluate(m,X,q,h=h,workers=a.workers)
        g,S,se=grad_statistics(r,a.chains);e=float(r['E'].real.mean())
        # Both blocks separately downhill to first order. A noisy neural
        # direction cannot throttle the orbital update via its parameter cap.
        orbital=block_direction(g,S,np.arange(2),a.orbital_rate,a.shift,
            np.full(2,min(.004,float(min(r['gaps']))*.20)),.30)
        neural=block_direction(g,S,np.arange(2,len(q)),a.learning_rate,a.shift,
            np.full(len(q)-2,.12),.25)
        # Two joint steps followed by one orbital-focused step. All 52
        # parameters are optimized over the complete run.
        focus=(it%3==2)
        if focus:
            candidates=[('orbital',orbital,x) for x in (1.,.5,.25,.125)]
        else:
            candidates=[('joint',orbital+neural,1.),('joint',orbital+neural,.5),
                ('orbital',orbital,1.),('orbital',orbital,.5),
                ('neural',neural,.5),('joint',orbital+neural,.25)]
        rec=dict(iteration=it,q=q.tolist(),samples=ns,field=h,focus='orbital' if focus else 'joint',
                 energy_per_site=e/m.n,projected_mean=float(r['J'].real.mean()/m.n),
                 gradient=(g/m.n).tolist(),gradient_SE=(se/m.n).tolist(),
                 orbital_direction=orbital[:2].tolist(),neural_direction_norm=float(np.linalg.norm(neural)),
                 sampling_seconds=sm['seconds'],trials=[])
        accepted=False
        for block,d,frac in candidates:
            cand=q+frac*d
            if np.max(abs(cand[2:]))>5 or np.max(abs(cand[:2]))>.2:continue
            if np.max(abs(frac*d))<1e-12:continue
            try:
                rr=evaluate(m,X,cand,h=h,tangents=False,workers=a.workers);w,ess=reweights(r,rr)
            except (ValueError,FloatingPointError,np.linalg.LinAlgError):continue
            de=float(w@rr['E'].real-e)
            infl=len(w)*w*(rr['E'].real-w@rr['E'].real)-(r['E'].real-e)
            error=stat(infl,a.chains)['SE']
            rec['trials'].append(dict(block=block,fraction=frac,ESS_fraction=ess,delta_E_per_site=de/m.n,
                                     SE=error/m.n,delta_orbital=(frac*d[:2]).tolist()))
            if ess>=.60 and de<-max(.35*error,1e-10):
                q=cand;accepted=True;rec['accepted_block']=block;break
        rec['accepted']=accepted;history.append(rec);checkpoint(q,history)
        stall=0 if accepted else stall+1
        print('SR',it,'h',h,'E_h/N',round(e/m.n,8),'J/N',round(rec['projected_mean'],7),
              'delta',q[:2],'accepted',rec.get('accepted_block','none'),flush=True)
        # Use full scheduled steps by default; do not equate stalling with convergence.
        if it+1>=a.min_steps and it+1>=a.steps-3 and stall>=6:break
    X,sm=sample(m,q,a.final_samples,a.chains,a.final_burn,seed+100000,a.workers,a.thin)
    r=evaluate(m,X,q,h=h,workers=a.workers)
    return q,r,sm,history


@dataclass
class ZeroFieldSettings:
    """Original L=12/16 zero-field survey settings; serial by default."""
    samples: int = 512
    final_samples: int = 2048
    chains: int = 16
    burn: int = 24
    reburn: int = 6
    final_burn: int = 48
    steps: int = 32
    min_steps: int = 12
    workers: int = 1
    thin: int = 1
    learning_rate: float = .15
    shift: float = .05


@dataclass
class FiniteFieldSettings:
    """Original final direct-field scan settings; serial by default."""
    samples: int = 1024
    refine_samples: int = 2048
    polish_samples: int = 4096
    final_samples: int = 8192
    chains: int = 32
    burn: int = 24
    reburn: int = 6
    final_burn: int = 48
    steps: int = 36
    min_steps: int = 33
    workers: int = 1
    thin: int = 1
    learning_rate: float = .20
    orbital_rate: float = 2.
    shift: float = .05


def initialize_field(model, q_zero, h):
    """Copy the optimized normal state and seed the two orbital fields.

    The seed is not a constraint: the physical external field h remains
    fixed, but both orbital fields are optimized independently.
    """
    q = np.array(q_zero, dtype=float, copy=True)
    if q.shape != (model.npar,) or np.any(q[:2] != 0):
        raise ValueError('expected an optimized zero-field normal state')
    q[:2] = h * model.c
    for _ in range(8):
        try:
            model.setup(q, False)
            return q
        except ValueError:
            q[:2] *= .5
    raise RuntimeError('no valid initial orbital state')

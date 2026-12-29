"""Parallel chain sampling and local-estimator evaluation with CPU-only SR."""
import multiprocessing as mp
import time
import numpy as np
from .neural_jastrow import Chain

_CTX=None
def _draw(task):
    i,seed,start=task;t,count,burn,thin=_CTX
    c=Chain(t,seed,start)
    for _ in range(burn):c.sweep()
    X=np.empty((count,2*c.p.n),np.int8)
    for n in range(count):
        for _ in range(thin):c.sweep()
        X[n]=c.y.ravel()
    return i,X,c.finish()

def sample(m,q,samples,chains,burn,seed,workers,thin=1,starts=None):
    global _CTX
    if samples%chains or samples<chains*4 or chains<2 or burn<1 or thin<1:raise ValueError('invalid sample settings')
    _CTX=(m.setup(q,False),samples//chains,burn,thin)
    seeds=np.random.SeedSequence(seed).spawn(chains)
    tasks=[(i,seeds[i],None if starts is None else starts[i]) for i in range(chains)]
    begin=time.monotonic()
    try:
        if workers<=1:out=list(map(_draw,tasks))
        else:
            with mp.get_context('fork').Pool(min(workers,chains)) as pool:out=pool.map(_draw,tasks)
    finally:_CTX=None
    out.sort(key=lambda x:x[0])
    return np.stack([x[1] for x in out]),dict(seconds=time.monotonic()-begin,chains=chains,samples=samples,discard=burn,thin=thin,
               chain_details=[x[2] for x in out])

def _eval(X):
    t,h,tangents=_CTX
    return [t.local(x,h,tangents) for x in X]

def evaluate(m,X,q,h=0.,tangents=True,workers=1):
    global _CTX
    t=m.setup(q,tangents);_CTX=(t,h,tangents)
    Y=np.asarray(X).reshape(-1,2,m.p.n)
    try:
        if workers<=1:rows=_eval(Y)
        else:
            with mp.get_context('fork').Pool(min(workers,len(Y))) as pool:
                rows=[x for part in pool.map(_eval,np.array_split(Y,min(workers,len(Y)))) for x in part]
    finally:_CTX=None
    E,obs,logabs,D=map(np.asarray,zip(*rows))
    if not all(np.isfinite(a).all() for a in (E,obs,logabs,D)):raise FloatingPointError('nonfinite local estimators')
    return dict(E=E,m=obs,J=obs@m.p.c,logabs=logabs,D=D,gaps=t.gap)

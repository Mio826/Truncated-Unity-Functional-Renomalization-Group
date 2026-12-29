"""Local-energy gradient, quantum metric, chain uncertainty and response estimators."""
import numpy as np

def gradient_sr(result,weights=None):
    """Real energy gradient and quantum metric. E is extensive."""
    E=result['E']; D=result['D']
    w=np.full(len(E),1/len(E)) if weights is None else weights/np.sum(weights)
    dc=D-w@D;ec=E-w@E
    grad=2*np.real(dc.conj().T@(w*ec))
    S=np.real(dc.conj().T@(w[:,None]*dc))
    return grad,(S+S.T)/2

def reweights(old,new):
    u=2*(new['logabs']-old['logabs']); w=np.exp(u-max(u));w/=w.sum()
    return w,1/(len(w)*np.dot(w,w))

def stat(x,chains,scale=1.):
    x=np.asarray(x).reshape(chains,-1)/scale
    # Independent chain means preserve intra-chain correlation.
    y=x.mean(axis=1)
    return dict(mean=float(y.real.mean()),SE=float(y.real.std(ddof=1)/np.sqrt(chains)),
                imag_mean=float(y.imag.mean()),imag_SE=float(y.imag.std(ddof=1)/np.sqrt(chains)),
                variance=float(np.mean(abs(x-x.mean())**2)),n_chains=chains,n_samples=x.size)

def grad_statistics(r,chains):
    grad,S=gradient_sr(r)
    # Delete-one-chain jackknife: account for covariances and centering in gradient.
    inds=np.arange(len(r['E'])).reshape(chains,-1)
    jk=[]
    for k in range(chains):
        keep=np.delete(inds,k,axis=0).ravel()
        jk.append(gradient_sr(dict(E=r['E'][keep],D=r['D'][keep]))[0])
    jk=np.array(jk)
    se=np.sqrt((chains-1)/chains*np.sum((jk-jk.mean(0))**2,axis=0))
    return grad,S,se

def moments(x,chains,n):
    """First moment and true equal-time second moment of a Hermitian operator.
    The |O_loc|^2 estimator equals <O^2>, NOT |<O>|^2.
    """
    x=np.asarray(x)/n
    groups=x.reshape(chains,-1)
    def values(y):
        mu=y.mean()
        return np.array([mu.real,mu.imag,float(np.mean(abs(y)**2)),
                         float(np.mean(abs(y)**2)-abs(mu)**2)])
    full=values(groups.ravel())
    jk=np.stack([values(np.delete(groups,i,axis=0).ravel()) for i in range(chains)])
    err=np.sqrt((chains-1)/chains*((jk-jk.mean(0))**2).sum(0))
    names=('mean','imag_mean','second_moment_per_site_squared','connected_per_site_squared')
    return {name:dict(value=float(v),SE=float(s)) for name,v,s in zip(names,full,err)}

def equal_time_correlation(result, chains, n_sites):
    """Connected kappa_X(M,0) = Var(O_X)/N_s and chain-jackknife SE.

    result['J'] is the extensive complex local estimator of O_X, sampled
    from the zero-field variational state. No imaginary-time sampling.
    """
    v = moments(result['J'], chains, n_sites)['connected_per_site_squared']
    return {'value': n_sites * v['value'], 'SE': n_sites * v['SE']}


def finite_field_susceptibility(plus, minus, h, chains, n_sites):
    """Central finite-field estimate using independently sampled +h/-h states.

    Only Monte Carlo sampling error is propagated, not finite-field or
    incomplete variational optimization error. h is in units t=1.
    """
    if h <= 0:
        raise ValueError('h must be the positive field magnitude')
    a, b = (stat(r['J'], chains, n_sites) for r in (plus, minus))
    return {'value': (a['mean'] - b['mean']) / (2*h),
            'SE': float(np.hypot(a['SE'], b['SE']) / (2*h))}

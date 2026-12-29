"""Translation- and TR-symmetric Hartree-Fock and longitudinal TR-odd M response.
Exact within normal HF manifold. Finite T uses Fermi occupations at fixed filling.
"""
import numpy as np
from scipy.special import expit
from scipy.optimize import brentq
from dataclasses import dataclass
# in i<-j cell convention: j is in cell R+d if i is in R.
BONDS=[(0,1,0,0),(0,1,0,-1),(1,2,0,0),(1,2,-1,1),(2,0,0,0),(2,0,1,0)]
IA=np.array([b[0] for b in BONDS]); JA=np.array([b[1] for b in BONDS])
D=np.array([b[2:] for b in BONDS])
@dataclass
class Grid:
    L:int
    theta:tuple
    T:float
    enforce_c3:bool=False
    def __post_init__(self):
        assert self.L%2==0
        L=self.L
        self.k=2*np.pi*np.array([(x,y) for y in range(L) for x in range(L)])/L
        self.qmap=np.array([((y+L//2)%L)*L+x for y in range(L) for x in range(L)])
        self.phase={s:np.exp(1j*(self.k-s*np.array(self.theta)/L)@D.T) for s in (-1,1)}

def hamiltonian(grid,onsite,hop,s=1):
    # onsite same for both spins, hop is up, down conjugate.
    hs=np.broadcast_to(np.diag(onsite),(grid.L**2,3,3)).copy().astype(complex)
    T=hop if s==1 else hop.conj()
    for b,(i,j,_,_) in enumerate(BONDS):
        z=T[b]*grid.phase[s][:,b]
        hs[:,i,j]+=z;hs[:,j,i]+=z.conj()
    return hs

def occupations(ev,grid):
    n=5*grid.L**2//4
    if grid.T<=0:
        x=ev.flatten(); order=np.argsort(x)
        gap=x[order[n]]-x[order[n-1]]
        if gap<1e-10: raise ValueError(f'open shell {gap}')
        occ=np.zeros_like(x); occ[order[:n]]=1
        return occ.reshape(ev.shape),float((x[order[n]]+x[order[n-1]])/2),float(gap)
    mu=brentq(lambda mu:expit((mu-ev)/grid.T).sum()-n,ev.min()-50*grid.T-2,ev.max()+50*grid.T+2,xtol=1e-13)
    return expit((mu-ev)/grid.T),float(mu),None

def update(grid,onsite,hop):
    ev,v=np.linalg.eigh(hamiltonian(grid,onsite,hop))
    occ,mu,gap=occupations(ev,grid)
    p=(v*occ[:,None,:])@v.swapaxes(-1,-2).conj()
    n=p.diagonal(axis1=-2,axis2=-1).real.mean(axis=0)
    b=np.mean(p[:,IA,JA]*grid.phase[1].conj(),axis=0)
    assert abs(n.sum()-1.25)<1e-9
    return n,b,mu,gap

def fock(n,p,U,V,lam):
    # n per spin, site density=2*n. 2 neighbors of each other sublattice.
    h=U*n+4*V*(n.sum()-n)
    t=np.full(6,-1+1j*lam)-V*p
    return h,t

def scf(grid,lam,U,V,mix=.45,tol=2e-10,maxiter=600):
    n,p,_,_=update(grid,np.zeros(3),np.full(6,-1+1j*lam))
    if grid.enforce_c3:
        if np.max(abs(np.array(grid.theta)))>1e-12:raise ValueError("C3 projection only used at zero twist")
        n[:]=n.mean();p[:]=p.mean()
    for it in range(maxiter):
        h,t=fock(n,p,U,V,lam)
        nn,pp,mu,gap=update(grid,h,t)
        if grid.enforce_c3:
            rawerr=max(np.max(abs(nn-nn.mean())),np.max(abs(pp-pp.mean())))
            if rawerr>1e-8:raise RuntimeError(f"C3 mesh symmetry error {rawerr}")
            nn[:]=nn.mean();pp[:]=pp.mean()
        err=max(np.max(abs(nn-n)),np.max(abs(pp-p)))
        if err<tol: return {'n':n,'p':p,'onsite':h,'hop':t,'mu':mu,'gap':gap,'iterations':it+1,'residual':float(err)}
        n+=mix*(nn-n);p+=mix*(pp-p)
    raise RuntimeError(f'SCF not converged: {err}')

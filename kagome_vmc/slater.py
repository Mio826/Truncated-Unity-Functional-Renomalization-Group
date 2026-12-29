"""Physical interacting Hamiltonian and auxiliary HF Slater orbitals."""
import numpy as np
from .geometry import winding_numbers
from .operators import build_sources
from .hartree_fock import Grid, scf

def blocks(M):
    n=M.shape[-1]//2
    return np.stack([M[..., :n,:n],M[...,n:,n:]],axis=0)

class Problem:
    def __init__(self,audit,theta=(2.9,1.5),U=0.,V=0.):
        self.audit=audit; self.theta=tuple(theta);self.U=float(U);self.V=float(V)
        self.L=int(audit['L']);self.n=3*self.L**2
        self.k=5*self.n//12
        self.lam=float(audit['lambda_nn']);self.links=audit['oriented_links']
        H,O,*_=build_sources(audit,theta)
        self.H=blocks(H);self.O=blocks(O)
        self.c=np.array([-1.,self.lam])/np.hypot(1.,self.lam)
        self.J=np.einsum('a,saij->sij',self.c,self.O)
        self.F=self.H.copy();self.hf_error=0.;self.hf_iterations=0
        self.i,self.j=np.array([(b['i'],b['j']) for b in self.links]).T
        self.dest=np.r_[self.i,self.j];self.orig=np.r_[self.j,self.i]
        self.adj=np.zeros((self.n,self.n))
        self.adj[self.dest,self.orig]=1
        assert len(self.dest)==np.count_nonzero(self.adj)
        if U or V:
            ref=scf(Grid(self.L,self.theta,0.),self.lam,U,V)
            wind=winding_numbers(self.links,self.L)
            for s,sz in enumerate((-1,1)):
                T=ref['hop'] if sz==1 else ref['hop'].conj()
                z=np.tile(T,self.L**2)*np.exp(1j*sz*wind@np.asarray(theta))
                self.F[s,self.i,self.j]=z
                self.F[s,self.j,self.i]=z.conj()
                self.F[s]+=np.diag(np.tile(ref['onsite'],self.L**2))
            # Independent real-space SCF consistency check.
            C,_,_=self.orbitals(np.zeros(4))
            P=C@C.swapaxes(-1,-2).conj()
            den=P.diagonal(axis1=-2,axis2=-1).real
            check=self.H.copy()
            for s in (0,1):
                check[s]+=np.diag(U*den[1-s]+V*self.adj@den.sum(axis=0))
                check[s,self.dest,self.orig]-=V*P[s,self.dest,self.orig]
            self.hf_error=float(np.max(abs(check-self.F)))
            self.hf_iterations=int(ref['iterations'])
            if self.hf_error>1e-8:
                raise RuntimeError(f'Normal HF reference mismatch {self.hf_error}')

    def orbitals(self,q,tangents=True):
        q=np.asarray(q,float)
        assert q.shape==(4,) and np.isfinite(q).all()
        E,W=np.linalg.eigh(self.F-np.einsum('a,saij->sij',q[:2],self.O))
        gaps=E[:,self.k]-E[:,self.k-1]
        if min(gaps)<1e-7:raise ValueError(f'Closing Slater shell, gaps {gaps}')
        C=W[:,:,:self.k]; dv=[]
        if tangents:
            for s in (0,1):
                v=W[s,:,self.k:];o=C[s]
                matrix=v.conj().T@self.O[s]@o
                dc=v@(matrix/(E[s,self.k:,None]-E[s,None,:self.k]))
                dv.append(dc)
        # Derivatives in a smooth parallel-transport gauge.
        return C,np.array(dv) if tangents else None,gaps

    def exact(self,q,h):
        """Uncorrelated Wick result for g=0 (even if U,V nonzero)."""
        q=np.asarray(q,float)
        if np.any(q[2:]!=0):raise ValueError('Wick requires g=0')
        C,_,gap=self.orbitals(q,False)
        P=C@C.swapaxes(-1,-2).conj()
        den=P.diagonal(axis1=-2,axis2=-1).real;d=den.sum(0)
        m=np.einsum('saij,sji->a',self.O,P).real/self.n
        E=(np.einsum('sij,sji->',self.H,P).real +
           self.U*np.dot(den[0],den[1]) +
           self.V*(d[self.i]@d[self.j]-np.sum(abs(P[:,self.i,self.j])**2)))/self.n
        return dict(E=float(E-h*self.c@m),m=m,mJ=float(self.c@m),gaps=gap)

class ScaledProblem(Problem):
    def __init__(self,*args,**kw):
        self._cache={}
        super().__init__(*args,**kw)

    def orbitals(self,q,tangents=True):
        key=tuple(np.asarray(q)[:2])
        r=self._cache.get(key)
        if r is None or (tangents and r[1] is None):
            r=super().orbitals(q,tangents)
            if len(self._cache)>=3 and key not in self._cache: self._cache.pop(next(iter(self._cache)))
            self._cache[key]=r
        return r[0],r[1] if tangents else None,r[2]

def even_view(odd):
    """Identical H, F, geometry, filling and Jastrows; independent even O,c.
    Real charge OR=eta*(X+X^dag); imaginary longitudinal spin bond
    OIz=eta*nu*s*(-iX+iX^dag). c_even=(-1,-lambda)/sqrt(1+lambda^2).
    The copy shares read-only physical arrays, never modifies the odd view.
    """
    from copy import copy
    from .geometry import winding_numbers, SPIN_ORDER
    from .operators import anchored_breathing_eta, geometry_nu
    even=copy(odd)
    eta=anchored_breathing_eta(odd.links,odd.L); nu=geometry_nu(odd.links)
    wind=winding_numbers(odd.links,odd.L)
    O=np.zeros_like(odd.O)
    for s,sz in enumerate(SPIN_ORDER):
        phase=np.exp(1j*sz*(wind@np.asarray(odd.theta)))
        for a,z in enumerate((eta*phase,-1j*eta*nu*sz*phase)):
            O[s,a,odd.i,odd.j]=z;O[s,a,odd.j,odd.i]=z.conj()
    even.O=O;even.c=np.array([-1.,-odd.lam])/np.hypot(1.,odd.lam)
    even.J=np.einsum('a,saij->sij',even.c,O)
    even._cache={}
    return even

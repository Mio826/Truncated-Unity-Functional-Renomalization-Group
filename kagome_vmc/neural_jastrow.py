"""Shared local neural Jastrow ansatz, determinant ratios, and Metropolis chain.

Parameters: q=(delta_1,delta_2,g_U,g_V,W,b,a). With 8 hidden units,
there are 52 real parameters; the first two are auxiliary orbital fields.
"""
from __future__ import annotations
import numpy as np
from scipy.linalg import qr
from scipy.linalg.blas import zgeru
from .slater import ScaledProblem, even_view
from .geometry import make_audit

THETA=(2.9,1.5)
# Codes: center spin, center opposite spin, NN spin count, NN opposite count.
FJ=np.array([[2*a-1,2*b-1,(c-2)/2,(d-2)/2]
             for a in range(2) for b in range(2) for c in range(5) for d in range(5)],float)

def mlp_table(x,p,h):
    """One hidden tanh layer and trainable scalar readout; analytic Jacobian."""
    f=x.shape[1]; W=p[:f*h].reshape(f,h); b=p[f*h:(f+1)*h]; a=p[(f+1)*h:]
    z=np.tanh(x@W+b); y=z@a
    v=(1-z*z)*a
    jac=np.concatenate([(x[:,:,None]*v[:,None,:]).reshape(len(x),-1),v,z],axis=1)
    return y,jac

class Geometry:
    def __init__(self,p):
        self.n=p.n; self.edges=np.stack([p.i,p.j],axis=1);self.adj=p.adj.astype(np.int8)
        self.nbr=np.stack([np.flatnonzero(a) for a in self.adj])
        if self.nbr.shape!=(p.n,4):raise RuntimeError('Expected four NN per kagome site')
        self.orig=p.orig;self.dest=p.dest
        # Padded vector of touched sites in an NN hop, with occupancy/count deltas.
        v=[self.changes(int(i),int(j)) for i,j in zip(self.orig,self.dest)]
        maxk=max(len(a) for a,_,_ in v)
        self.aff=np.zeros((len(v),maxk),int)
        self.di=np.zeros_like(self.aff);self.dn=np.zeros_like(self.aff)
        for m,(a,di,dn) in enumerate(v):
            self.aff[m,:len(a)]=a;self.di[m,:len(a)]=di;self.dn[m,:len(a)]=dn
    def changes(self,i,j):
        a=np.unique(np.r_[i,j,self.nbr[i],self.nbr[j]])
        di=(a==j).astype(int)-(a==i)
        dn=self.adj[a,j].astype(int)-self.adj[a,i]
        return a,di,dn

class Model:
    def __init__(self,p,hidden=8,geo=None):
        self.p=p;self.h=hidden;self.nj=6*hidden
        self.npar=4+self.nj;self.geo=geo or Geometry(p)
    def initial(self,seed=123):
        r=np.random.default_rng(seed)
        q=np.zeros(self.npar)
        q[4:4+4*self.h]=r.normal(0,.65,4*self.h)
        q[4+4*self.h:4+5*self.h]=r.normal(0,.30,self.h)
        q[4+5*self.h:4+self.nj]=r.normal(0,.012,self.h)
        return q
    def sector(self,name):
        if name not in ('odd','even'):raise ValueError(name)
        return self if name=='odd' else Model(even_view(self.p),self.h,self.geo)
    def setup(self,q,tangents=True):
        return Setup(self,np.asarray(q,float),tangents)
    def evaluate(self,X,q,h=0.,need_tangents=True):
        setup=self.setup(q,need_tangents)
        rows=[setup.local(x,h,need_tangents) for x in np.asarray(X).reshape(-1,2,self.p.n)]
        E,m,la,D=map(np.asarray,zip(*rows))
        if not all(np.isfinite(v).all() for v in (E,m,la,D)):raise FloatingPointError('nonfinite neural estimator')
        return dict(E=E,m=m,J=m@self.p.c,logabs=la,D=D,gaps=setup.gap)
    def __getattr__(self,k):
        if k=='p':raise AttributeError(k)
        return getattr(self.p,k)

class Setup:
    def __init__(self,model,q,tangents):
        self.model=model;self.p=p=model.p;self.g=model.geo;self.q=q
        if q.shape!=(model.npar,) or not np.all(np.isfinite(q)):raise ValueError('invalid q')
        self.C,self.dc,self.gap=p.orbitals(np.r_[q[:2],0.,0.],tangents)
        self.j,self.dj=mlp_table(FJ,q[4:4+model.nj],model.h)
    def counts(self,y):
        return y[:,self.g.nbr].sum(-1).astype(int)
    def codes(self,y,nb):
        return 50*y+25*y[::-1]+5*nb+nb[::-1]
    def matrices(self,y,nb,rows=None):
        rows=np.stack([np.flatnonzero(y[s]) for s in (0,1)]) if rows is None else rows
        M=self.C
        A=np.stack([M[s,rows[s]] for s in (0,1)])
        return rows,M,A
    def jlog(self,y,nb,codes):
        D=np.dot(y[0].astype(int),y[1]);z=y.sum(0)-5/6
        W=z[self.p.i]@z[self.p.j]
        return self.j[codes].sum()-self.q[2]*D-self.q[3]*W,D,W
    def logpsi(self,y):
        y=np.asarray(y,dtype=int).reshape(2,self.p.n);nb=self.counts(y)
        _,_,A=self.matrices(y,nb)
        phase,la=np.linalg.slogdet(A)
        return np.prod(phase),float(la.sum()+self.jlog(y,nb,self.codes(y,nb))[0])
    def local(self,y,h=0.,tangents=True):
        p=self.p;g=self.g;y=np.asarray(y,int)
        if not np.all(y.sum(-1)==p.k):raise ValueError('particle number mismatch')
        nb=self.counts(y);codes=self.codes(y,nb)
        rows,M,A=self.matrices(y,nb)
        _,la=np.linalg.slogdet(A);inv=np.linalg.inv(A)
        if not np.isfinite(la).all():raise FloatingPointError('neural Slater node')
        pos=np.full((2,p.n),-1,int)
        for s in (0,1):pos[s,rows[s]]=np.arange(p.k)
        jlog,D,W=self.jlog(y,nb,codes)
        E=complex(p.U*D+p.V*(y.sum(0)[p.i]@y.sum(0)[p.j]))
        m=np.zeros(2,complex);der=np.zeros(self.model.npar,complex)
        der[2:4]=[-D,-W]
        if tangents:
            hist=np.bincount(codes.ravel(),minlength=100)
            der[4:4+self.model.nj]=hist@self.dj
        for s in (0,1):
            o=1-s; r=rows[s]
            if tangents:
                for a in range(2):
                    dv=self.dc[s,a,r]
                    der[a]+=np.einsum('ij,ji->',dv,inv[s])
            idx=np.flatnonzero(y[s,g.orig]*(1-y[s,g.dest]))
            i,j=g.orig[idx],g.dest[idx]
            a,di,dn=g.aff[idx],g.di[idx],g.dn[idx]
            dj=(self.j[codes[s,a]+50*di+5*dn]-self.j[codes[s,a]]+
                self.j[codes[o,a]+25*di+dn]-self.j[codes[o,a]]).sum(-1)
            dD=y[o,j]-y[o,i]; dW=nb[:,j].sum(0)-nb[:,i].sum(0)-1
            rat=(M[s,j]@inv[s])[np.arange(len(i)),pos[s,i]]
            rat*=np.exp(dj-self.q[2]*dD-self.q[3]*dW)
            E+=rat@(p.H[s,i,j]-h*p.J[s,i,j]);m+=rat@p.O[s,:,i,j]
        return E,m,float(la.sum()+jlog),der

class Chain:
    """Exact Metropolis ratios with rank-one inverse updates."""
    def __init__(self,setup,seed,start=None):
        self.t=setup;self.p=p=setup.p;self.g=setup.g;self.rng=np.random.default_rng(seed)
        self.proposed=self.valid=self.accepted=self.rebuilds=0;self.max_log_drift=0.
        for attempt in range(16):
            y=np.zeros((2,p.n),int)
            for s in (0,1):
                if start is not None and attempt==0:r=np.flatnonzero(np.asarray(start).reshape(2,p.n)[s])
                else:
                    w=np.exp(self.rng.uniform(-.7,.7,p.n))
                    _,_,piv=qr(setup.C[s].T*w[None,:],pivoting=True,mode='economic');r=piv[:p.k]
                y[s,r]=1
            nb=setup.counts(y)
            try:
                rows,M,A=setup.matrices(y,nb)
                inv=np.linalg.inv(A);_,la=np.linalg.slogdet(A)
                cond=[float(np.linalg.norm(A[s],np.inf)*np.linalg.norm(inv[s],np.inf)) for s in (0,1)]
                if max(cond)<1e7 and np.isfinite(la).all():break
            except (ValueError,np.linalg.LinAlgError):pass
        else:raise RuntimeError('cannot initialize neural determinant')
        self.y=y;self.nb=nb;self.rows=rows;self.inv=[np.asfortranarray(a) for a in inv]
        self.la=la.copy();self.pos=np.full((2,p.n),-1,int);self.codes=setup.codes(y,nb)
        self.last_rebuild=0
        for s in (0,1):self.pos[s,rows[s]]=np.arange(p.k)
        self.initial_condition=cond;self.initial_restarts=attempt
    def proposal(self,s,i,j,aff=None):
        t=self.t;o=1-s;r=self.pos[s,i];a,di,dn=self.g.changes(i,j) if aff is None else aff
        cs,co=self.codes[s,a],self.codes[o,a]
        js=cs+50*di+5*dn;jo=co+25*di+dn
        dj=(t.j[js]-t.j[cs]+t.j[jo]-t.j[co]).sum()
        dD=self.y[o,j]-self.y[o,i];dW=self.nb[:,j].sum()-self.nb[:,i].sum()-int(self.g.adj[i,j])
        row=t.C[s,j].copy()
        rv=row@self.inv[s];rat=rv[r]
        lj=float(dj-t.q[2]*dD-t.q[3]*dW)
        return rat,lj,rv,(a,di,dn,js,jo)
    def attempt(self,s,i,j,logu):
        self.proposed+=1
        if self.y[s,i]==self.y[s,j]:return False
        if not self.y[s,i]:i,j=j,i
        self.valid+=1;o=1-s;r=self.pos[s,i]
        rat,lj,rv,a0=self.proposal(s,i,j)
        if not np.isfinite(rat):raise FloatingPointError('nonfinite proposal ratio')
        if abs(rat)==0:return False
        if logu>=min(0.,2*(np.log(abs(rat))+lj)):return False
        col=self.inv[s][:,r].copy();rv[r]-=1.
        self.inv[s]=zgeru(-1./rat,col,rv,a=self.inv[s],overwrite_a=1)
        self.la[s]+=np.log(abs(rat))
        a,di,dn,js,jo=a0
        self.rows[s,r]=j;self.pos[s,i]=-1;self.pos[s,j]=r
        self.y[s,i]=0;self.y[s,j]=1;self.nb[s,a]+=dn
        self.codes[s,a]=js;self.codes[o,a]=jo
        self.accepted+=1
        if self.accepted-self.last_rebuild>=64:self.rebuild()
        return True
    def rebuild(self):
        _,_,A=self.t.matrices(self.y,self.nb,self.rows)
        _,la=np.linalg.slogdet(A)
        d=float(np.max(abs(la-self.la)));self.max_log_drift=max(self.max_log_drift,d)
        if not np.isfinite(d) or d>2e-5:raise FloatingPointError(f'neural determinant drift {d}')
        self.inv=[np.asfortranarray(a) for a in np.linalg.inv(A)]
        self.la=la;self.rebuilds+=1;self.last_rebuild=self.accepted
    def sweep(self):
        n=2*self.p.n;r=self.rng
        ss=r.integers(2,size=n);edges=self.g.edges[r.integers(len(self.g.edges),size=n)].copy()
        glob=r.random(n)<.15;edges[glob]=r.integers(self.p.n,size=(int(glob.sum()),2))
        u=np.log(np.maximum(r.random(n),np.finfo(float).tiny))
        for s,(i,j),v in zip(ss,edges,u):self.attempt(int(s),int(i),int(j),float(v))
    def finish(self):
        self.rebuild()
        return dict(acceptance=self.accepted/max(1,self.proposed),
                    conditional_acceptance=self.accepted/max(1,self.valid),
                    max_log_drift=self.max_log_drift,rebuilds=self.rebuilds,
                    initial_condition=self.initial_condition,initial_restarts=self.initial_restarts)

def make_model(L,U,V,lam,hidden=8,theta=THETA):
    p=ScaledProblem(make_audit(L,lam),theta=theta,U=U,V=V)
    return Model(p,hidden)

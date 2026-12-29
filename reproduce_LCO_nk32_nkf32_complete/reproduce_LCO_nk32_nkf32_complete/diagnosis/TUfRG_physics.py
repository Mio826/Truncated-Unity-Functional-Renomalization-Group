#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Spinful Kagome TUfRG Stage-3 physical-source signed-kernel diagnosis.

Recovered compatible v1 source semantics from archived text. No FRG flow runs
here. Requires the full p,d,m matrices reconstructed by TUfRG_restore.c.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import numpy as np

_COMPLEX = np.dtype('<c16')
_INTEGER = np.dtype('<i8')
class PhysicsInputError(ValueError): pass

def _ratio(a, denominator=None):
    return float(np.linalg.norm(a)/max(np.linalg.norm(a if denominator is None else denominator),1e-30))
def _hermiticity(a): return _ratio(a-a.conj().T,a)
def _cross(a,rows,cols): return _ratio(a[np.ix_(rows,cols)],a)

@dataclass(frozen=True)
class Geometry:
    ff_R: np.ndarray
    from_orb: np.ndarray
    to_orb: np.ndarray
    reverse: np.ndarray
    nk: int
    nff: int
    nq: int

    @classmethod
    def from_O(cls,path):
        path=Path(path)
        h=np.fromfile(path,dtype=_INTEGER,count=256)
        if len(h)!=256 or int(h[0])!=84:raise PhysicsInputError('Unsupported O.dvg header')
        norb,nspin,nq,nff=(int(h[k]) for k in (1,2,3,7))
        nk=int(round(nq**.5))
        if norb!=3 or nspin!=2 or int(h[6])!=0 or nk*nk!=nq or nk%2:
            raise PhysicsInputError('Expected explicit-spin 3-orbital even square q mesh')
        if int(h[5])!=nq or int(h[9])!=0: raise PhysicsInputError('Compressed q mesh unsupported')
        size=path.stat().st_size
        for idx in (84,86,88,90,92):
            off,num=map(int,h[idx:idx+2])
            if num!=16*nff*nff*nq or off<0 or off+num*16>size:
                raise PhysicsInputError(f'Truncated raw block {idx}')
        for offset,length,number in ((10,11,nff),(12,13,nff),(14,15,3*nff)):
            if int(h[length])!=number or int(h[offset])<0 or int(h[offset])+8*number>size:
                raise PhysicsInputError('Invalid form factor metadata')
        a=np.fromfile(path,dtype=_INTEGER,count=nff,offset=int(h[10]))
        b=np.fromfile(path,dtype=_INTEGER,count=nff,offset=int(h[12]))
        R=np.fromfile(path,dtype=_INTEGER,count=3*nff,offset=int(h[14])).reshape(nff,3)
        if not ((a>=0).all() and (a<norb).all() and (b>=0).all() and (b<norb).all()):
            raise PhysicsInputError('Bad FF orbital index')
        if (R[:,2]!=0).any():raise PhysicsInputError('Non-2D FF')
        keys=[(tuple(map(int,R[i])),int(a[i]),int(b[i])) for i in range(nff)]
        lookup={k:i for i,k in enumerate(keys)}
        if len(lookup)!=nff:raise PhysicsInputError('Duplicated FF')
        reverse=[]
        for vec,src,dst in keys:
            rev=(tuple(-v for v in vec),dst,src)
            if rev not in lookup:raise PhysicsInputError('Missing reverse FF')
            reverse.append(lookup[rev])
        reverse=np.asarray(reverse,dtype=int)
        if not np.array_equal(reverse[reverse],np.arange(nff)):
            raise PhysicsInputError('Non-involutive FF reverse')
        return cls(R,a,b,reverse,nk,nff,nq)

    def high_symmetry_q(self):
        n=self.nk;h=n//2
        return {'Gamma':0,'M_a':h,'M_b':h*n,'M_c':h*n+h}
    def is_ph_trim(self,iq):
        if not 0<=iq<self.nq:return False
        x,y=divmod(int(iq),self.nk)
        return (2*x)%self.nk==0 and (2*y)%self.nk==0
    def reduced_q(self,iq):
        if not 0<=iq<self.nq:raise PhysicsInputError('q out of mesh')
        return np.asarray([iq//self.nk,iq%self.nk],float)/self.nk

@dataclass(frozen=True)
class SourceBasis:
    transform: np.ndarray
    parity: np.ndarray | None
    labels: tuple[str,...]
    sector: np.ndarray | None

def _orthonormal(T,name):
    if np.linalg.norm(T.conj().T@T-np.eye(T.shape[1]))>1e-9:
        raise PhysicsInputError(f'{name} not orthonormal')

def longitudinal_basis(geometry,iq):
    if not geometry.is_ph_trim(iq):
        raise PhysicsInputError('Hermitian source basis only supports Gamma/M self-inverse q')
    R,rev=geometry.ff_R,geometry.reverse;q=geometry.reduced_q(iq);n=geometry.nff
    spin=np.array([[1,0,0,1],[1,0,0,-1]],complex)/np.sqrt(2)
    cols=[];tr=[];labels=[]
    for ic in range(2):
        for i,j in enumerate(rev):
            if j<i:continue
            phase=np.exp(-2j*np.pi*np.dot(q,R[i,:2]))
            if i==j:
                if abs(phase-1)>1e-9:raise PhysicsInputError('Bad self-reverse phase')
                f=np.zeros(n,complex);f[i]=1
                cols.append(np.kron(spin[ic],f));labels.append(f'{ic}:on:{i}')
                tr.append(1 if ic==0 else -1)
            else:
                for imaginary in (False,True):
                    f=np.zeros(n,complex);f[i]=(1j if imaginary else 1)/np.sqrt(2)
                    f[j]=phase*f[i].conjugate()
                    cols.append(np.kron(spin[ic],f))
                    labels.append(f'{ic}:{"I" if imaginary else "R"}:{i},{j}')
                    tr.append((1 if ic==0 else -1)*(-1 if imaginary else 1))
    T=np.column_stack(cols);_orthonormal(T,'longitudinal')
    if T.shape[1]!=2*n:raise PhysicsInputError('Unexpected longitudinal dimension')
    return SourceBasis(T,np.asarray(tr,int),tuple(labels),None)

def transverse_basis(longitudinal,nff):
    if longitudinal.parity is None or len(longitudinal.labels)!=2*nff:
        raise PhysicsInputError('Missing longitudinal reference')
    oldsp=np.array([[1,0,0,1],[1,0,0,-1]],complex)/np.sqrt(2)
    newsp=np.array([[0,1,1,0],[0,-1j,1j,0]],complex)/np.sqrt(2)
    T=np.empty_like(longitudinal.transform)
    parity=np.empty(len(longitudinal.labels),int);labels=[]
    for i,label in enumerate(longitudinal.labels):
        ic=int(label[0])
        f=oldsp[ic].conj()@longitudinal.transform[:,i].reshape(4,nff)
        T[:,i]=np.kron(newsp[ic],f)
        parity[i]=int(longitudinal.parity[i])*(-1 if ic==0 else 1)
        labels.append(('Sx' if ic==0 else 'Sy')+label[1:])
    _orthonormal(T,'transverse')
    return SourceBasis(T,parity,tuple(labels),None)

def cooper_basis(geometry):
    n=geometry.nff;rev=geometry.reverse
    sing=np.array([0,1,-1,0],complex)/np.sqrt(2)
    trip={'0':np.array([0,1,1,0],complex)/np.sqrt(2),
          '+1':np.array([1,0,0,0],complex),'-1':np.array([0,0,0,1],complex)}
    cols=[];sectors=[];labels=[]
    for i,j in enumerate(rev):
        if j<i:continue
        f=np.zeros(n,complex)
        if i==j:
            f[i]=1;cols.append(np.kron(sing,f))
            sectors.append('Sz0');labels.append(f'singlet:on:{i}')
        else:
            f[i]=f[j]=1/np.sqrt(2)
            cols.append(np.kron(sing,f));sectors.append('Sz0')
            labels.append(f'singlet:bond:{i},{j}')
            g=np.zeros(n,complex);g[i]=1/np.sqrt(2);g[j]=-1/np.sqrt(2)
            for s in ('0','+1','-1'):
                cols.append(np.kron(trip[s],g))
                sectors.append('Sz0' if s=='0' else s)
                labels.append(f'triplet{s}:bond:{i},{j}')
    T=np.column_stack(cols);_orthonormal(T,'Cooper')
    return SourceBasis(T,None,tuple(labels),np.asarray(sectors))

def native_full_matrix(projected_prefix,kind,iq,nff):
    if kind not in ('p','d','m'):raise PhysicsInputError('Expected native full projection')
    path=Path(f'{projected_prefix}_{kind}_q{iq}.bin')
    expected=16*(4*nff)**2
    if not path.is_file() or path.stat().st_size!=expected:raise PhysicsInputError(f'Bad full projection: {path}')
    return np.fromfile(path,dtype=_COMPLEX).reshape(4*nff,4*nff)

def native_loop(O_path,kind,iq,geom):
    if kind not in ('PH','PP'):raise PhysicsInputError('Invalid loop channel')
    O_path=Path(O_path);h=np.fromfile(O_path,dtype=_INTEGER,count=256)
    if len(h)!=256 or int(h[7])!=geom.nff or int(h[3])!=geom.nq:
        raise PhysicsInputError('O header mismatch')
    off_index=92 if kind=='PH' else 90
    off,count=map(int,h[off_index:off_index+2]);n=geom.nff
    if count!=16*n*n*geom.nq or off+16*count>O_path.stat().st_size:
        raise PhysicsInputError('Corrupted loop')
    raw=np.memmap(O_path,dtype=_COMPLEX,mode='r',offset=off,
                  shape=(2,2,n,2,2,n,geom.nq))
    sample=np.asarray(raw[...,iq])
    if kind=='PH':sample=sample.transpose(3,1,2,0,4,5)
    out=np.ascontiguousarray(sample).reshape(4*n,4*n)
    del raw
    return out

@dataclass(frozen=True)
class SectorMatrices:
    K:np.ndarray
    L:np.ndarray
    spin_or_tr_sector:str
    source_labels:tuple[str,...]
    source_indices:np.ndarray
    equation_sign:int
    def gap_matrix(self):return self.equation_sign*(self.K@self.L)

def physical_matrices(full,loop,basis,channel):
    if channel not in ('PH','PP'):raise PhysicsInputError('Unknown channel')
    T=basis.transform;expected=T.shape[0]
    if full.shape!=(expected,expected) or loop.shape!=(expected,expected):
        raise PhysicsInputError('Physical matrix shape mismatch')
    if not (np.isfinite(full).all() and np.isfinite(loop).all()):
        raise PhysicsInputError('Nonfinite matrices')
    K=T.conj().T@full@T
    if channel=='PP':K*=0.5
    return K,T.conj().T@loop@T

def split_ph(K,L,basis):
    if basis.parity is None:raise PhysicsInputError('Missing parity')
    sectors={}
    for name,p in [('TR_even',1),('TR_odd',-1)]:
        idx=np.flatnonzero(basis.parity==p)
        sectors[name]=SectorMatrices(K[np.ix_(idx,idx)],L[np.ix_(idx,idx)],name,
                                     tuple(basis.labels[i] for i in idx),idx,+1)
    return sectors

def split_pp(K,L,basis):
    if basis.sector is None:raise PhysicsInputError('Missing Cooper sector')
    sectors={}
    for name in ('Sz0','+1','-1'):
        idx=np.flatnonzero(basis.sector==name)
        sectors[name]=SectorMatrices(K[np.ix_(idx,idx)],L[np.ix_(idx,idx)],name,
                                     tuple(basis.labels[i] for i in idx),idx,-1)
    return sectors

@dataclass
class Spectrum:
    eigenvalues:np.ndarray
    leading_real:float|None
    leading_vector:np.ndarray|None
    leading_response:np.ndarray|None
    second_real:float|None
    nonreal_count:int
    nonreal_max_real:float|None
    leading_residual:float|None
    physical_real_residual:float|None
    dominant_real_branch:bool
    leading_basis:np.ndarray|None=None
    response_basis:np.ndarray|None=None
    leading_multiplicity:int=0
    subspace_eigenpair_relative_residual:float|None=None
    subspace_orthonormality:float|None=None
    response_subspace_rank:int=0
    next_distinct_real:float|None=None
    def summary(self):
        return {'dimension':int(self.eigenvalues.size),'leading_real':self.leading_real,
                'second_real':self.second_real,'nonreal_count':self.nonreal_count,
                'nonreal_max_real_part':self.nonreal_max_real,
                'leading_eigenpair_relative_residual':self.leading_residual,
                'physical_real_source_relative_residual':self.physical_real_residual,
                'dominant_real_branch':self.dominant_real_branch,
                'leading_multiplicity':self.leading_multiplicity,
                'next_distinct_real':self.next_distinct_real,
                'subspace_eigenpair_relative_residual':self.subspace_eigenpair_relative_residual,
                'subspace_orthonormality':self.subspace_orthonormality,
                'response_subspace_rank':self.response_subspace_rank,
                'subspace_weights':'orthogonal projector diagonal / rank (basis invariant)'}

def _span_svd(vectors,*,real,expected_rank,rank_tolerance=1e-9):
    A=np.column_stack((vectors.real,vectors.imag)) if real else vectors
    U,sv,_=np.linalg.svd(A,full_matrices=False)
    if not len(sv) or sv[0]<=0:raise PhysicsInputError('Empty leading eigenspace')
    rank=int(np.count_nonzero(sv>sv[0]*rank_tolerance))
    if rank!=expected_rank:
        raise PhysicsInputError(f'Leading eigenspace rank={rank}, multiplicity={expected_rank}')
    Q=U[:,:rank].copy()
    return Q.real if real else Q

def projector_diagonal(basis):
    B=np.asarray(basis)
    if B.ndim!=2 or not 0<B.shape[1]<=B.shape[0]:raise PhysicsInputError('Bad subspace basis')
    if np.linalg.norm(B.conj().T@B-np.eye(B.shape[1]))>1e-7:
        raise PhysicsInputError('Nonorthonormal projector basis')
    return np.sum(np.abs(B)**2,axis=1)/B.shape[1]

def signed_spectrum(sector,*,hermitian_source,spectral_tolerance=1e-7,
                    residual_tolerance=1e-8,degeneracy_tolerance=1e-9):
    H=sector.gap_matrix()
    if not np.isfinite(H).all():raise PhysicsInputError('Nonfinite gap matrix')
    evals,vr=np.linalg.eig(H)
    is_real=np.abs(evals.imag)<=spectral_tolerance*np.maximum(1.0,np.abs(evals.real))
    real_indices=np.flatnonzero(is_real)
    nonreal=evals[~is_real]
    nonreal_max=float(np.max(nonreal.real)) if len(nonreal) else None
    if not len(real_indices):
        return Spectrum(evals,None,None,None,None,len(nonreal),nonreal_max,None,None,False)
    order=real_indices[np.argsort(evals.real[real_indices])[::-1]]
    lam=float(evals[order[0]].real)
    radius=float(np.max(np.abs(evals)))
    tol=max(1e-12,degeneracy_tolerance*max(abs(lam),radius))
    selected=order[np.abs(evals.real[order]-lam)<=tol]
    m=len(selected)
    Q=_span_svd(vr[:,selected],real=hermitian_source,expected_rank=m)
    hnorm=max(float(np.linalg.norm(H)),1e-30)
    subspace_res=float(np.linalg.norm(H@Q-lam*Q)/(hnorm*np.linalg.norm(Q)))
    ortho_res=float(np.linalg.norm(Q.conj().T@Q-np.eye(m)))
    vec=Q[:,0].copy()
    if not hermitian_source:
        i=int(np.argmax(np.abs(vec)))
        if abs(vec[i])>0:vec*=np.exp(-1j*np.angle(vec[i]))
    single_res=float(np.linalg.norm(H@vec-lam*vec)/hnorm)
    realres=single_res if hermitian_source else None
    responses=sector.L@Q
    try:
        RQ=_span_svd(responses,real=hermitian_source,expected_rank=m)
        rrank=m
    except PhysicsInputError:
        RQ=None;rrank=0
    dominant=(subspace_res<residual_tolerance and single_res<residual_tolerance and
              ortho_res<residual_tolerance and rrank==m and
              (nonreal_max is None or nonreal_max<lam-tol))
    next_distinct=float(evals[order[m]].real) if len(order)>m else None
    second=float(evals[order[1]].real) if len(order)>1 else None
    return Spectrum(evals,lam,vec,sector.L@vec,second,len(nonreal),nonreal_max,
                    single_res,realres,dominant,Q,RQ,m,subspace_res,ortho_res,rrank,next_distinct)

def kernel_sanity(K,L,basis,transverse=False):
    checks={'K_hermiticity':_hermiticity(K),'L_hermiticity':_hermiticity(L)}
    if basis.parity is not None:
        even=np.flatnonzero(basis.parity==+1);odd=np.flatnonzero(basis.parity==-1)
        checks['K_TR_cross']=_cross(K,even,odd);checks['L_TR_cross']=_cross(L,even,odd)
    if transverse:
        n=K.shape[0]//2
        for name,A in [('K',K),('L',L)]:
            checks[name+'_xx_minus_yy']=_ratio(A[:n,:n]-A[n:,n:],A)
            checks[name+'_xy_plus_yx']=_ratio(A[:n,n:]+A[n:,:n],A)
    if basis.sector is not None:
        for name,A in [('K',K),('L',L)]:
            for s,t in (('Sz0','+1'),('Sz0','-1'),('+1','-1')):
                checks[f'{name}_cross_{s}_{t}']=_cross(A,np.flatnonzero(basis.sector==s),
                                                       np.flatnonzero(basis.sector==t))
    return checks

def compare_d_m(d,m,basis):
    T=basis.transform
    a=T.conj().T@d@T;b=T.conj().T@m@T
    return _ratio(a-b,a)

def no_soc_su2_regression(d,loop,nff):
    spin=np.array([[1,0,0,1],[0,1,1,0],[0,-1j,1j,0],[1,0,0,-1]],complex)/np.sqrt(2)
    out={}
    for name,A in [('K',d),('L',loop)]:
        tensor=A.reshape(4,nff,4,nff)
        spinm=[np.einsum('a,ambn,b->mn',v.conj(),tensor,v) for v in spin]
        for index,axis in ((1,'x'),(2,'y')):
            out[f'{name}_spin_{axis}_vs_z']=_ratio(spinm[index]-spinm[3],spinm[3])
    return out

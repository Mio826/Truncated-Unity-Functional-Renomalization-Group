"""Periodic kagome geometry and fixed-filling bond indexing."""
import numpy as np

SPIN_ORDER = (-1, +1)

def frac_site(i,L):
    cell,s=divmod(int(i),3);x=cell%L;y=cell//L
    return np.array([x+(.5 if s==2 else 0.),y+(.5 if s==1 else 0.)])

def nearest_step(a,b,L):
    possibilities=[b-a+L*np.array([dx,dy],float)
                   for dx in (-1,0,1) for dy in (-1,0,1)]
    # squared Euclidean length using 60-degree Bravais axes
    dist=lambda v: v[0]**2+v[0]*v[1]+v[1]**2
    return min(possibilities,key=dist)

def winding_numbers(bonds,L):
    """Determine torus boundary crossings for each audited i<-j hopping."""
    wraps=[]
    for b in bonds:
        ri=frac_site(b['i'],L);rj=frac_site(b['j'],L)
        step=nearest_step(rj,ri,L)
        wrap=np.rint((step-(ri-rj))/L).astype(int)
        if not np.allclose(step,ri-rj+L*wrap,atol=1e-10):
            raise AssertionError('Torus hopping winding is inconsistent')
        wraps.append(wrap)
    return np.asarray(wraps,dtype=int)

def make_audit(L,lam):
    # Directly reproduce B7A lattice orientations from L4: A<-B in R and
    # R-a2, B<-C in R and R-a1+a2, C<-A in R and R+a1.
    def site(x,y,s):return 3*((y%L)*L+x%L)+s
    links=[]
    for y in range(L):
        for x in range(L):
            for i,j,dx,dy in [(0,1,0,0),(0,1,0,-1),(1,2,0,0),(1,2,-1,1),(2,0,0,0),(2,0,1,0)]:
                links.append({'i':site(x,y,i),'j':site(x+dx,y+dy,j),'T_up':[-1,lam],'T_dn':[-1,-lam],'nu':1})
    return {'L':L,'n_sites':3*L*L,'lambda_nn':lam,'oriented_links':links}

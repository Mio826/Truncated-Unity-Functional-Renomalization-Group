"""Normalized TR-odd and TR-even NN bond operators at M=(0,1/2)."""
import numpy as np
from .geometry import winding_numbers, SPIN_ORDER

CYCLIC_NU_PLUS = {(0, 1), (1, 2), (2, 0)}

def require(condition, message):
    if not condition:
        raise ValueError(message)

def geometry_nu(links):
    """A<-B, B<-C, C<-A have nu=+1 (manuscript A1).
    Fixed for ALL lambda, including B7A lambda=0 with null nu metadata.
    """
    nu = []
    for link in links:
        a, b = int(link["i"]) % 3, int(link["j"]) % 3
        require(a != b, "NN link connects identical sublattices")
        v = 1 if (a, b) in CYCLIC_NU_PLUS else -1
        recorded = link.get("nu")
        require(recorded is None or recorded == v, "SOC orientation mismatch")
        nu.append(v)
    return np.asarray(nu, dtype=float)

def anchored_breathing_eta(links, L):
    """Independent real-space Eq. (6) construction in D1 A,B,C geometry.

    Directed C<-A component: C in cell (x,y) gets A in (x,y) with
    +(-1)^y and A in (x+1,y) with -(-1)^y. The M phase lies on A
    (anchor); M_x=0 so shifting along a1 does not change it.
    Reverse stored links have opposite imaginary-source weights.
    """
    require(L >= 4 and L % 2 == 0, "M source needs even L>=4")
    out = np.zeros(len(links))
    for k, b in enumerate(links):
        i, j = int(b["i"]), int(b["j"])
        si, sj = i % 3, j % 3
        if {si, sj} != {0, 2}:
            continue
        c, a = (i, j) if si == 2 else (j, i)
        orient = 1 if si == 2 else -1
        xc, yc = (c // 3) % L, (c // 3) // L
        xa, ya = (a // 3) % L, (a // 3) // L
        require(yc == ya, "Unexpected A-C NN y-displacement")
        dx = (xa - xc) % L
        require(dx in (0, 1), "Unexpected A-C NN x-displacement")
        out[k] = orient * (-1.)**ya * (1 if dx == 0 else -1)
    require(np.count_nonzero(out) == 2*L*L, "Wrong A-C bond count")
    return out / np.sqrt(np.mean(out**2))

def build_sources(audit, theta=(2.9, 1.5)):
    """Return H0, (OI,OS), eta, nu; same seam phase in all matrices."""
    L = int(audit["L"])
    n = 3*L*L
    links = audit["oriented_links"]
    H0, OI, eta = make_matrices(audit, tuple(theta))
    require(np.allclose(eta, anchored_breathing_eta(links, L), atol=1e-12),
            "Source differs from anchor-defined breathing mode")
    nu = geometry_nu(links)
    lam = float(audit["lambda_nn"])
    for b, v in zip(links, nu):
        require(np.allclose(complex(*b["T_up"]), -1+1j*lam*v),
                "Unexpected B7A spin-up hopping convention")
        require(np.allclose(complex(*b["T_dn"]), -1-1j*lam*v),
                "Unexpected B7A spin-down hopping convention")
    winds = winding_numbers(links, L)
    OS = np.zeros_like(H0)
    for k, b in enumerate(links):
        i, j = int(b["i"]), int(b["j"])
        for block, s in enumerate(SPIN_ORDER):
            phase = np.exp(1j*s*np.dot(theta, winds[k]))
            z = s*eta[k]*nu[k]*phase
            a, c = block*n+i, block*n+j
            OS[a,c] += z
            OS[c,a] += z.conjugate()
    return H0, np.stack([OI, OS]), eta, nu

def make_matrices(audit,theta=(0.,0.)):
    """Return Hphysical, OchargeLCO, eta. theta=(spin UP twist), spin DOWN=-theta. Matrices follow NetKet's
    [spin DOWN, spin UP] block order, rather than B7A's [UP, DOWN] key order.

    At theta!=0 the physical Hamiltonian describes a TR-invariant spin twist.
    The charge-current source is coupled through the same boundary phases.
    For complex phase f on j->i, the charge-current-like I = -i(f c_i^dag c_j-h.c.).
    """
    L=int(audit['L']);n=3*L*L;links=audit['oriented_links']
    eta=anchored_breathing_eta(links,L)
    wraps=winding_numbers(links,L)
    theta=np.asarray(theta,dtype=float)
    if theta.shape!=(2,):raise ValueError('theta must have 2 components')
    h=np.zeros((2*n,2*n),complex);src=np.zeros_like(h)
    for k,b in enumerate(links):
        i,j=b['i'],b['j']
        for spin,(sz,key) in enumerate(((-1,'T_dn'),(+1,'T_up'))):
            # NetKet stores sz=-1 FIRST, sz=+1 SECOND.
            # Spin-dependent twists preserve TR at Delta=0.
            phase=np.exp(1j*sz*np.dot(theta,wraps[k]))
            hop=complex(*b[key])*phase
            a=spin*n+i;c=spin*n+j
            h[a,c]+=hop;h[c,a]+=np.conj(hop)
            d=-1j*eta[k]*phase
            src[a,c]+=d;src[c,a]+=np.conj(d)
    if not np.allclose(h,h.conj().T,atol=1e-12):raise AssertionError('H not Hermitian')
    if not np.allclose(src,src.conj().T,atol=1e-12):raise AssertionError('Source not Hermitian')
    # Ordered [sz=-1,sz=+1]: H_plus = H_minus^*, O_plus=-O_minus^*.
    assert np.allclose(h[n:,n:],h[:n,:n].conj(),atol=1e-11)
    assert np.allclose(src[n:,n:],-src[:n,:n].conj(),atol=1e-11)
    assert np.allclose(h[:n,n:],0) and np.allclose(src[:n,n:],0)
    return h,src,eta

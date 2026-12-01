"""
Explicit-spin Hartree-Fock solver for the 2x2 kagome supercell.

Model
-----
H0 = -t sum_NN c_i^† c_j
     + i lambda_NN  sum_NN  nu_ij c_i^† sigma_z c_j
     + i lambda_NNN sum_NNN nu_ij c_i^† sigma_z c_j + h.c.

Hint = U  sum_i n_{i up} n_{i down}
     + V1 sum_NN  n_i n_j
     + V2 sum_NNN n_i n_j.

The normal-state Hartree-Fock ansatz conserves S^z (appropriate for Kane-Mele
SOC without Rashba).  It therefore keeps two explicit spin sectors but no
spin-flip expectation values.  The mean fields are

    n_{i,s} = <c^†_{i,s} c_{i,s}>
    chi_{b,s} = <c^†_{i,s} c_{j,s}>   for every directed bond b=(i->j).

Unlike the older PRB-style restricted solver, the bond fields are kept bond by
bond (24 NN + 24 NNN per spin), so a 2x2 current/CDW pattern does not have to
be imposed beforehand.

Conventions
-----------
* 12 spatial orbitals in a 2x2 kagome supercell.
* 24 spin-orbitals (up block followed by down block).
* filling=5/12 means 10 electrons per 12-site supercell.
* The Kane--Mele sign follows the production TUFRG convention:
  eta_AB=+1, eta_AC=-1, eta_BC=+1, multiplied by the directed
  sublattice-pair orientation sign. Reversing a bond gives nu_ji=-nu_ij.
  Spin up/down then see opposite imaginary hoppings.
* Standard Hartree-Fock is the default.  Hartree terms from U and V1/V2 can
  be switched off independently for controlled comparisons.

This module is intended as the spinful extension used for current-sector
cross-checks.  It is not a BdG solver and does not include pairing mean fields.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple
import numpy as np


@dataclass(frozen=True)
class Bond:
    shell: str          # "nn" or "nnn"
    family: str         # nn1, nn2, ...
    local_index: int
    i: int              # creation-site index in canonical operator c_i^† c_j
    j: int              # annihilation-site index
    r: np.ndarray       # Bloch displacement used in exp(+i k.r)
    nu: int             # +1 on canonical SOC arrow; reverse has -1


class SpinfulKagomeMF:
    """Explicit-spin, S^z-conserving Hartree-Fock solver."""

    # Directed bond convention inherited from the verified 2x2 PRB geometry.
    C6_BOND = {
        "nn1": [(3,7),(7,8),(8,9),(9,10),(10,5),(5,3)],
        "nn2": [(11,4),(0,2),(4,6),(2,1),(6,11),(1,0)],
        "nn3": [(10,0),(0,5),(5,4),(4,3),(3,2),(2,7),
                (7,6),(6,8),(8,1),(1,9),(9,11),(11,10)],
        "nnn1": [(9,5),(10,3),(5,7),(3,8),(7,9),(8,10)],
        "nnn2": [(11,0),(0,4),(4,2),(2,6),(6,1),(1,11)],
        "nnn3": [(11,7),(7,0),(0,8),(8,4),(4,9),(9,2),
                 (2,10),(10,6),(6,5),(5,1),(1,3),(3,11)],
    }

    SPIN_UP = 0
    SPIN_DN = 1
    SPIN_SIGN = np.array([+1.0, -1.0])

    # Production TUFRG Kane--Mele convention in sublattice labels A=0,B=1,C=2.
    # nu_ij = eta_pair * orientation_sign, with canonical directions
    # A->B, A->C, B->C.
    KM_PAIR_ETA = {
        frozenset((0,1)): +1,  # AB
        frozenset((0,2)): -1,  # AC
        frozenset((1,2)): +1,  # BC
    }
    KM_CANONICAL_DIR = {(0,1), (0,2), (1,2)}

    def __init__(
        self,
        U: float = 0.0,
        V1: float = 0.0,
        V2: float = 0.0,
        lambda_nn: float = 0.0,
        lambda_nnn: float = 0.0,
        t: float = 1.0,
        filling: float = 5/12,
        N: int = 20,
        mix: float = 0.35,
        tol: float = 1e-8,
        max_iter: int = 400,
        include_U_hartree: bool = True,
        include_V_hartree: bool = True,
        seed: int = 0,
        symmetry_breaking_seed: float = 1e-4,
        init: Optional[Dict[str, np.ndarray]] = None,
    ):
        self.U = float(U)
        self.V1 = float(V1)
        self.V2 = float(V2)
        self.lambda_nn = float(lambda_nn)
        self.lambda_nnn = float(lambda_nnn)
        self.t = float(t)
        self.filling = float(filling)
        self.N = int(N)
        self.mix = float(mix)
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.include_U_hartree = bool(include_U_hartree)
        self.include_V_hartree = bool(include_V_hartree)
        self.seed = int(seed)
        self.symmetry_breaking_seed = float(symmetry_breaking_seed)

        self._build_geometry()
        self._build_kmesh()
        self._build_bonds_and_operators()

        self.mu = np.nan
        self.history: List[float] = []
        self.converged = False
        self._last = None

        if init is None:
            self._initialize_from_bare_state()
        else:
            self._set_initial_state(init)

    # ------------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------------
    def _build_geometry(self):
        s3 = np.sqrt(3.0)
        a1 = np.array([1.0, 0.0])
        a2 = np.array([0.5, s3/2])
        offsets = np.array([a1/2, a2/2, (a1+a2)/2])

        positions = []
        for r0 in range(2):
            for r1 in range(2):
                for q in range(3):
                    positions.append(r0*a1 + r1*a2 + offsets[q])
        positions = np.asarray(positions, dtype=float)

        # Same embedding/rearrangement as the verified PRB reproduction.
        Lx = np.array([0.5, 0.0])
        Ly = np.array([0.25, s3/4])
        positions[1] += 4*Lx
        positions[0] += 4*Ly

        self.positions = positions
        self.Lx = Lx
        self.Ly = Ly

        self.trans_vecs_nn = [
            Lx, Ly, -Lx+Ly, -Lx, -Ly, Lx-Ly
        ]
        self.trans_vecs_nnn = [
            2*Ly-Lx, -Lx-Ly,
            -2*Lx+Ly, Lx-2*Ly,
            -Lx-Ly, -Ly+2*Lx,
            Lx-2*Ly, Lx+Ly,
            2*Lx-Ly, 2*Ly-Lx,
            Lx+Ly, Ly-2*Lx,
        ]

        # Correct reciprocal vectors of the 2x2 reduced BZ.
        self.b1 = np.array([0.0, 2*np.pi/s3])
        self.b2 = np.array([np.pi, np.pi/s3])

    def _build_kmesh(self):
        x = (np.arange(self.N) + 0.5) / self.N
        aa, bb = np.meshgrid(x, x, indexing="ij")
        self.kpts = (
            aa[...,None]*self.b1 + bb[...,None]*self.b2
        ).reshape(-1,2)
        self.Nk = len(self.kpts)

    def _bond_displacement(self, family: str, ib: int, i: int, j: int):
        if family == "nn2":
            return np.asarray(self.trans_vecs_nn[ib], dtype=float)
        if family == "nnn3":
            return np.asarray(self.trans_vecs_nnn[ib], dtype=float)
        return np.asarray(self.positions[j] - self.positions[i], dtype=float)

    @classmethod
    def km_nu_from_sites(cls, i: int, j: int) -> int:
        """Kane--Mele sign nu_ij used by the production TUFRG model.

        The 12-site supercell preserves the primitive kagome sublattice label
        through site_index % 3: A=0, B=1, C=2.
        """
        a, b = int(i % 3), int(j % 3)
        if a == b:
            raise ValueError(f"KM bond must connect different sublattices, got {i}->{j} ({a}->{b})")
        pair = frozenset((a,b))
        eta = cls.KM_PAIR_ETA[pair]
        if (a,b) in cls.KM_CANONICAL_DIR:
            orient = +1
        elif (b,a) in cls.KM_CANONICAL_DIR:
            orient = -1
        else:
            raise ValueError(f"Unknown kagome sublattice pair {a}->{b}")
        return int(eta * orient)

    def _build_bonds_and_operators(self):
        nn_bonds: List[Bond] = []
        nnn_bonds: List[Bond] = []

        # Assign nu_ij bond by bond using the SAME sublattice-pair convention
        # as the production TUFRG model. The reverse direction is generated
        # by Hermitian conjugation and therefore carries -nu_ij.
        for family, pairs in self.C6_BOND.items():
            shell = "nn" if family.startswith("nn") and not family.startswith("nnn") else "nnn"
            for ib, (i,j) in enumerate(pairs):
                r = self._bond_displacement(family, ib, i, j)
                nu = self.km_nu_from_sites(i, j)
                b = Bond(shell, family, ib, i, j, r, nu)
                (nn_bonds if shell == "nn" else nnn_bonds).append(b)

        self.nn_bonds = nn_bonds
        self.nnn_bonds = nnn_bonds
        self.n_nn = len(nn_bonds)
        self.n_nnn = len(nnn_bonds)

        assert self.n_nn == 24
        assert self.n_nnn == 24

        self.nu_nn = np.array([b.nu for b in self.nn_bonds], dtype=float)
        self.nu_nnn = np.array([b.nu for b in self.nnn_bonds], dtype=float)

        self.F_nn = self._operators_for_bonds(self.nn_bonds, self.kpts)
        self.F_nnn = self._operators_for_bonds(self.nnn_bonds, self.kpts)
        self.Fd_nn = np.swapaxes(self.F_nn.conj(), 2, 3)
        self.Fd_nnn = np.swapaxes(self.F_nnn.conj(), 2, 3)

        # Site connectivity used by the Hartree terms.
        self.nn_neighbors = [[] for _ in range(12)]
        self.nnn_neighbors = [[] for _ in range(12)]
        for b in self.nn_bonds:
            self.nn_neighbors[b.i].append(b.j)
            self.nn_neighbors[b.j].append(b.i)
        for b in self.nnn_bonds:
            self.nnn_neighbors[b.i].append(b.j)
            self.nnn_neighbors[b.j].append(b.i)

    @staticmethod
    def _operators_for_bonds(bonds: List[Bond], kpts: np.ndarray):
        nk = len(kpts)
        out = np.zeros((len(bonds), nk, 12, 12), dtype=np.complex128)
        for ib, b in enumerate(bonds):
            out[ib, :, b.i, b.j] = np.exp(1j * (kpts @ b.r))
        return out

    def bond_table(self, shell="nn"):
        bonds = self.nn_bonds if shell == "nn" else self.nnn_bonds
        rows = []
        for ib, b in enumerate(bonds):
            rows.append({
                "index": ib,
                "family": b.family,
                "i": b.i,
                "j": b.j,
                "ri_x": self.positions[b.i,0],
                "ri_y": self.positions[b.i,1],
                "rj_x": self.positions[b.j,0],
                "rj_y": self.positions[b.j,1],
                "dx": b.r[0],
                "dy": b.r[1],
                "nu_up": b.nu,
                "nu_down": -b.nu,
            })
        return rows

    # ------------------------------------------------------------------
    # Bare Hamiltonian and arbitrary-k evaluator
    # ------------------------------------------------------------------
    def _bare_spin_block_from_ops(self, spin: int, Fnn, Fnnn):
        s = self.SPIN_SIGN[spin]
        Fd_nn = np.swapaxes(Fnn.conj(), -2, -1)
        Fd_nnn = np.swapaxes(Fnnn.conj(), -2, -1)

        H = -self.t * np.sum(Fnn + Fd_nn, axis=0)

        if self.lambda_nn != 0.0:
            w_nn = self.nu_nn.reshape((self.n_nn,) + (1,)*(Fnn.ndim-1))
            H += 1j * s * self.lambda_nn * np.sum(
                w_nn * (Fnn - Fd_nn), axis=0
            )
        if self.lambda_nnn != 0.0:
            w_nnn = self.nu_nnn.reshape((self.n_nnn,) + (1,)*(Fnnn.ndim-1))
            H += 1j * s * self.lambda_nnn * np.sum(
                w_nnn * (Fnnn - Fd_nnn), axis=0
            )
        return H

    def bare_hamiltonian(self):
        H = np.zeros((self.Nk, 24, 24), dtype=np.complex128)
        for spin in (0,1):
            block = self._bare_spin_block_from_ops(spin, self.F_nn, self.F_nnn)
            sl = slice(12*spin, 12*(spin+1))
            H[:, sl, sl] = block
        return H

    def bare_hamiltonian_at(self, k):
        k = np.asarray(k, dtype=float).reshape(1,2)
        Fnn = self._operators_for_bonds(self.nn_bonds, k)[:,0]
        Fnnn = self._operators_for_bonds(self.nnn_bonds, k)[:,0]
        H = np.zeros((24,24), dtype=np.complex128)
        for spin in (0,1):
            block = self._bare_spin_block_from_ops(spin, Fnn, Fnnn)
            sl = slice(12*spin, 12*(spin+1))
            H[sl,sl] = block
        return H

    # ------------------------------------------------------------------
    # Occupations and one-body density matrix
    # ------------------------------------------------------------------
    def _occupations_zeroT(self, evals, degeneracy_tol=1e-10):
        target = 24 * self.filling * self.Nk
        if abs(target - round(target)) > 1e-8:
            raise ValueError(
                "N/filling must give an integer number of occupied states on the discrete mesh."
            )
        nocc = int(round(target))
        flat = evals.ravel()
        order = np.argsort(flat)
        sorted_e = flat[order]
        ecut = sorted_e[nocc-1]

        below = flat < ecut - degeneracy_tol
        equal = np.abs(flat - ecut) <= degeneracy_tol
        occ = np.zeros_like(flat, dtype=float)
        occ[below] = 1.0
        nb = int(np.sum(below))
        ne = int(np.sum(equal))
        occ[equal] = (nocc - nb) / ne

        if nocc < len(sorted_e) and sorted_e[nocc] > ecut + degeneracy_tol:
            mu = 0.5*(ecut + sorted_e[nocc])
        else:
            mu = ecut
        return occ.reshape(evals.shape), float(mu)

    @staticmethod
    def _rho_from_states(evecs, occ):
        # rho_ab(k) = < c_b^† c_a > = sum_n f_n u_a,n u_b,n^*
        return np.einsum("kan,kn,kbn->kab", evecs, occ, evecs.conj(), optimize=True)

    def _extract_mean_fields(self, rho):
        n = np.zeros((2,12), dtype=float)
        chi_nn = np.zeros((2,self.n_nn), dtype=np.complex128)
        chi_nnn = np.zeros((2,self.n_nnn), dtype=np.complex128)

        for spin in (0,1):
            sl = slice(12*spin,12*(spin+1))
            rb = rho[:,sl,sl]
            n[spin] = np.mean(np.real(np.diagonal(rb, axis1=1, axis2=2)), axis=0)

            for ib in range(self.n_nn):
                chi_nn[spin,ib] = np.einsum(
                    "kab,kba->", rb, self.F_nn[ib], optimize=True
                ) / self.Nk
            for ib in range(self.n_nnn):
                chi_nnn[spin,ib] = np.einsum(
                    "kab,kba->", rb, self.F_nnn[ib], optimize=True
                ) / self.Nk
        return n, chi_nn, chi_nnn

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------
    def _initialize_from_bare_state(self):
        H = self.bare_hamiltonian()
        evals, evecs = np.linalg.eigh(H)
        occ, mu = self._occupations_zeroT(evals)
        rho = self._rho_from_states(evecs, occ)
        n, chi_nn, chi_nnn = self._extract_mean_fields(rho)

        # Tiny generic noise only breaks accidental fixed-point trapping.
        amp = self.symmetry_breaking_seed
        if amp > 0:
            rng = np.random.default_rng(self.seed)
            # opposite real onsite perturbations conserve total density initially
            dn = amp * rng.normal(size=(2,12))
            dn -= np.mean(dn)
            n = np.clip(n + dn, 0.0, 1.0)

            z1 = amp*(rng.normal(size=chi_nn.shape) + 1j*rng.normal(size=chi_nn.shape))
            z2 = amp*(rng.normal(size=chi_nnn.shape) + 1j*rng.normal(size=chi_nnn.shape))
            chi_nn = chi_nn + z1
            chi_nnn = chi_nnn + z2

        self.n = n
        self.chi_nn = chi_nn
        self.chi_nnn = chi_nnn
        self.mu = mu

    def _set_initial_state(self, init):
        self.n = np.asarray(init["n"], dtype=float).copy()
        self.chi_nn = np.asarray(init["chi_nn"], dtype=np.complex128).copy()
        self.chi_nnn = np.asarray(init["chi_nnn"], dtype=np.complex128).copy()
        if self.n.shape != (2,12):
            raise ValueError("init['n'] must have shape (2,12)")
        if self.chi_nn.shape != (2,self.n_nn):
            raise ValueError(f"init['chi_nn'] must have shape (2,{self.n_nn})")
        if self.chi_nnn.shape != (2,self.n_nnn):
            raise ValueError(f"init['chi_nnn'] must have shape (2,{self.n_nnn})")

    def state_dict(self):
        return {
            "n": self.n.copy(),
            "chi_nn": self.chi_nn.copy(),
            "chi_nnn": self.chi_nnn.copy(),
        }

    def seeded_state(self, charge_lco=0.0, spin_lco=0.0, shell="nn"):
        """Return a copy of the present state with a simple canonical current seed.

        charge_lco adds the SAME imaginary coherence to up/down.
        spin_lco adds OPPOSITE imaginary coherence to up/down.
        The signs follow the canonical nu arrows.
        """
        st = self.state_dict()
        arr = st["chi_nn"] if shell == "nn" else st["chi_nnn"]
        bonds = self.nn_bonds if shell == "nn" else self.nnn_bonds
        nu = np.array([b.nu for b in bonds], dtype=float)
        arr[0] += 1j*(charge_lco + spin_lco)*nu
        arr[1] += 1j*(charge_lco - spin_lco)*nu
        return st

    # ------------------------------------------------------------------
    # Interacting Hamiltonian
    # ------------------------------------------------------------------
    def hamiltonian(self):
        H = self.bare_hamiltonian()

        for spin in (0,1):
            sl = slice(12*spin,12*(spin+1))
            block = H[:,sl,sl]

            # Onsite Hubbard Hartree, collinear/Sz conserving.
            if self.include_U_hartree and self.U != 0.0:
                opp = 1-spin
                for i in range(12):
                    block[:,i,i] += self.U * self.n[opp,i]

            # Extended-interaction Hartree potentials.
            if self.include_V_hartree:
                ntot = self.n[0] + self.n[1]
                if self.V1 != 0.0:
                    for i in range(12):
                        block[:,i,i] += self.V1 * sum(ntot[j] for j in self.nn_neighbors[i])
                if self.V2 != 0.0:
                    for i in range(12):
                        block[:,i,i] += self.V2 * sum(ntot[j] for j in self.nnn_neighbors[i])

            # Standard exchange/Fock hopping: each spin is renormalized by its
            # own same-spin bond coherence.  No spin-flip Fock field is kept.
            if self.V1 != 0.0:
                z = self.chi_nn[spin]
                block += -self.V1 * np.sum(
                    z.conj()[:,None,None,None]*self.F_nn
                    + z[:,None,None,None]*self.Fd_nn,
                    axis=0,
                )
            if self.V2 != 0.0:
                z = self.chi_nnn[spin]
                block += -self.V2 * np.sum(
                    z.conj()[:,None,None,None]*self.F_nnn
                    + z[:,None,None,None]*self.Fd_nnn,
                    axis=0,
                )

            H[:,sl,sl] = block
        return H

    def diagonalize(self):
        H = self.hamiltonian()
        evals, evecs = np.linalg.eigh(H)
        occ, mu = self._occupations_zeroT(evals)
        return evals, evecs, occ, mu

    # ------------------------------------------------------------------
    # Self consistency
    # ------------------------------------------------------------------
    def step(self):
        evals, evecs, occ, mu = self.diagonalize()
        rho = self._rho_from_states(evecs, occ)
        n_new, chi_nn_new, chi_nnn_new = self._extract_mean_fields(rho)

        err = max(
            np.max(np.abs(n_new-self.n)),
            np.max(np.abs(chi_nn_new-self.chi_nn)),
            np.max(np.abs(chi_nnn_new-self.chi_nnn)),
        )

        a = self.mix
        self.n = (1-a)*self.n + a*n_new
        self.chi_nn = (1-a)*self.chi_nn + a*chi_nn_new
        self.chi_nnn = (1-a)*self.chi_nnn + a*chi_nnn_new
        self.mu = mu
        self.history.append(float(err))
        return float(err)

    def solve(self, verbose=False):
        self.converged = False
        for it in range(1,self.max_iter+1):
            err = self.step()
            if verbose and (it == 1 or it % 25 == 0 or err < self.tol):
                print(f"iter={it:4d}  residual={err:.3e}")
            if err < self.tol:
                self.converged = True
                break

        evals, evecs, occ, mu = self.diagonalize()
        rho = self._rho_from_states(evecs, occ)
        n_new, chi_nn_new, chi_nnn_new = self._extract_mean_fields(rho)
        self.mu = mu
        self._last = (evals,evecs,occ,rho,n_new,chi_nn_new,chi_nnn_new)
        return self

    # ------------------------------------------------------------------
    # Energy
    # ------------------------------------------------------------------
    def energy_per_site(self):
        if self._last is None:
            evals,evecs,occ,mu = self.diagonalize()
        else:
            evals,evecs,occ = self._last[:3]

        E_sp = np.sum(evals*occ)/self.Nk
        E_dc = 0.0

        # U Hartree double-counting correction.
        if self.include_U_hartree and self.U != 0.0:
            E_dc -= self.U * np.sum(self.n[0]*self.n[1])

        ntot = self.n[0] + self.n[1]

        # Each canonical bond is counted once.
        if self.V1 != 0.0:
            if self.include_V_hartree:
                E_dc -= self.V1 * sum(ntot[b.i]*ntot[b.j] for b in self.nn_bonds)
            E_dc += self.V1 * np.sum(np.abs(self.chi_nn)**2)

        if self.V2 != 0.0:
            if self.include_V_hartree:
                E_dc -= self.V2 * sum(ntot[b.i]*ntot[b.j] for b in self.nnn_bonds)
            E_dc += self.V2 * np.sum(np.abs(self.chi_nnn)**2)

        return float(np.real(E_sp + E_dc)/12.0)

    # ------------------------------------------------------------------
    # Charge/spin resolved observables
    # ------------------------------------------------------------------
    def bond_coherence(self, shell="nn"):
        arr = self.chi_nn if shell == "nn" else self.chi_nnn
        return {
            "up": arr[0].copy(),
            "down": arr[1].copy(),
            "charge": arr[0] + arr[1],
            "spin_z": arr[0] - arr[1],
        }

    def current_proxies(self, shell="nn"):
        """VMC-compatible imaginary-bond diagnostics.

        charge = mean_b | Im(chi_up + chi_down) |
        spin_z = mean_b | Im(chi_up - chi_down) |

        The charge definition sums spin BEFORE taking Im/abs, so a pure
        Kane-Mele spin-current background cancels in the charge channel.
        """
        c = self.bond_coherence(shell)
        return {
            "charge": float(np.mean(np.abs(np.imag(c["charge"])))),
            "spin_z": float(np.mean(np.abs(np.imag(c["spin_z"])))),
        }

    def magnetization(self):
        m = self.n[0]-self.n[1]
        return {
            "site": m.copy(),
            "uniform": float(np.mean(m)),
            "max_abs": float(np.max(np.abs(m))),
        }

    def density(self):
        return {
            "up": self.n[0].copy(),
            "down": self.n[1].copy(),
            "total": (self.n[0]+self.n[1]).copy(),
            "mean_total": float(np.mean(self.n[0]+self.n[1])),
        }

    # ------------------------------------------------------------------
    # Sanity checks
    # ------------------------------------------------------------------
    def sanity_report(self, k=None):
        if k is None:
            k = np.array([0.173, -0.291])
        k = np.asarray(k,float)

        Hp = self.bare_hamiltonian_at(k)
        Hm = self.bare_hamiltonian_at(-k)
        herm = np.max(np.abs(Hp-Hp.conj().T))

        # In the spin-major basis, TR maps up at k to complex conjugate down at -k.
        up_k = Hp[:12,:12]
        dn_mk = Hm[12:,12:]
        trerr = np.max(np.abs(up_k - dn_mk.conj()))

        # spin-flip block must vanish for pure Kane-Mele SOC.
        flip = max(
            np.max(np.abs(Hp[:12,12:])),
            np.max(np.abs(Hp[12:,:12])),
        )

        evals = np.linalg.eigvalsh(self.bare_hamiltonian())
        occ, mu = self._occupations_zeroT(evals)
        ne = np.sum(occ)/self.Nk

        return {
            "n_nn_bonds": self.n_nn,
            "n_nnn_bonds": self.n_nnn,
            "hermiticity_error": float(herm),
            "TR_block_error": float(trerr),
            "spin_flip_block_max": float(flip),
            "electrons_per_supercell": float(ne),
            "target_electrons_per_supercell": float(24*self.filling),
            "bare_mu": float(mu),
        }

    def summary(self):
        jc_nn = self.current_proxies("nn")
        jc_nnn = self.current_proxies("nnn")
        mag = self.magnetization()
        den = self.density()
        return {
            "converged": self.converged,
            "iterations": len(self.history),
            "residual": self.history[-1] if self.history else np.nan,
            "mu": self.mu,
            "energy_per_site": self.energy_per_site(),
            "mean_density": den["mean_total"],
            "m_uniform": mag["uniform"],
            "m_max_abs": mag["max_abs"],
            "Jc_NN": jc_nn["charge"],
            "Js_NN": jc_nn["spin_z"],
            "Jc_NNN": jc_nnn["charge"],
            "Js_NNN": jc_nnn["spin_z"],
        }


__all__ = ["Bond", "SpinfulKagomeMF"]

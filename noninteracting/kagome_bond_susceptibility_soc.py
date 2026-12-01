"""
Bare NN/NNN bond susceptibilities for the spinful kagome model with
Kane--Mele SOC.

Purpose
-------
This is the *pre-mean-field* calculation discussed in connection with
Dong, Wang, Zhou, Phys. Rev. B 107, 045127 (2023):

    1. reproduce the zero-SOC bare bond susceptibilities at 5/12 filling;
    2. add NN or NNN Kane--Mele SOC;
    3. track how the real/imaginary and symmetric/breathing bond
       susceptibilities change.

No interaction U, V1, or V2 enters this file.  This is intentional:
the object computed here is the noninteracting ("bare") susceptibility.
V1/V2 enter only in the later weak-coupling/mean-field step.

Geometry and SOC convention
---------------------------
We use the primitive-cell gauge of Dong et al.:

    a1 = (1, 0)
    a2 = (-1/2, sqrt(3)/2)
    a3 = -a1-a2

with sublattice cyclic triples
    (alpha,beta,gamma) = (1,2,3), (2,3,1), (3,1,2).

The SOC sign convention is the same one used in the supplied
spinful_kagome_meanfield_corrected.py:
    eta_AB = +1, eta_AC = -1, eta_BC = +1,
with canonical directions A->B, A->C, B->C.

In the Dong cyclic beta->gamma directions this gives nu=+1 for all
three alpha families, so the Kane--Mele terms are proportional to the
symmetric (+) NN/NNN bond operators in this primitive-cell gauge.

Normalization
-------------
By default susceptibilities are returned in "per_spin" normalization:
the two explicit spin contributions are averaged.  At lambda=0 this
reproduces the spin-implicit values plotted by Dong et al.:
approximately
    NN  real breathing : 1.47
    NN  imag breathing : 0.96
    NNN real breathing : 0.77
    NNN imag breathing : 0.99
at T=0.005 t and 5/12 filling.

Use normalization="spin_sum" for the total response summed over both
spin species (twice the above at zero SOC).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Tuple, Optional
import numpy as np


Array = np.ndarray


@dataclass(frozen=True)
class SusceptibilityResult:
    shell: str
    parity: str
    component: str
    alpha: int
    q: Array
    value: float


class KagomeBareBondResponse:
    """Primitive-cell bare bond-response calculator with explicit spin."""

    # Dong primitive lattice.
    SQRT3 = np.sqrt(3.0)
    A = np.array([
        [1.0, 0.0],
        [-0.5, SQRT3 / 2.0],
        [-0.5, -SQRT3 / 2.0],
    ], dtype=float)

    # Primitive reciprocal basis used for Brillouin-zone integration.
    B1 = np.array([2.0*np.pi, 2.0*np.pi/SQRT3], dtype=float)
    B2 = np.array([0.0, 4.0*np.pi/SQRT3], dtype=float)

    # Dong's three nesting M vectors Q_alpha = G_alpha/2.
    M = np.array([
        [0.0, 2.0*np.pi/SQRT3],
        [-np.pi, -np.pi/SQRT3],
        [np.pi, -np.pi/SQRT3],
    ], dtype=float)

    # zero-based cyclic triples (alpha,beta,gamma)
    CYCLIC = (
        (0, 1, 2),
        (1, 2, 0),
        (2, 0, 1),
    )

    # Same pair convention as the supplied spinful 2x2 MF code.
    KM_PAIR_ETA = {
        frozenset((0, 1)): +1,
        frozenset((0, 2)): -1,
        frozenset((1, 2)): +1,
    }
    KM_CANONICAL_DIR = {(0, 1), (0, 2), (1, 2)}

    def __init__(
        self,
        N: int = 220,
        T: float = 0.005,
        filling: float = 5/12,
        t: float = 1.0,
        lambda_nn: float = 0.0,
        lambda_nnn: float = 0.0,
        normalization: str = "per_spin",
    ):
        self.N = int(N)
        self.T = float(T)
        self.filling = float(filling)
        self.t = float(t)
        self.lambda_nn = float(lambda_nn)
        self.lambda_nnn = float(lambda_nnn)

        if self.N < 8:
            raise ValueError("Use N >= 8.")
        if self.T <= 0:
            raise ValueError("This implementation assumes finite T > 0.")
        if normalization not in {"per_spin", "spin_sum"}:
            raise ValueError("normalization must be 'per_spin' or 'spin_sum'.")
        self.normalization = normalization

        self.kpts = self._build_kmesh(self.N)
        self.Nk = len(self.kpts)

        self._band_cache: Dict[Tuple[int, Tuple[float, float]], Tuple[Array, Array]] = {}
        self._base_bands: Dict[int, Tuple[Array, Array]] = {}

        for spin in (+1, -1):
            H = self.hamiltonian(self.kpts, spin)
            self._base_bands[spin] = np.linalg.eigh(H)

        self.mu = self._solve_mu()

    # ------------------------------------------------------------------
    # Geometry / SOC convention
    # ------------------------------------------------------------------
    @classmethod
    def km_nu(cls, i: int, j: int) -> int:
        """Return the supplied mean-field code's sublattice-pair KM sign."""
        if i == j:
            raise ValueError("Kane--Mele bond must connect different sublattices.")
        pair = frozenset((i, j))
        eta = cls.KM_PAIR_ETA[pair]
        if (i, j) in cls.KM_CANONICAL_DIR:
            orient = +1
        elif (j, i) in cls.KM_CANONICAL_DIR:
            orient = -1
        else:
            raise ValueError(f"Unknown sublattice pair {i}->{j}")
        return int(eta * orient)

    @classmethod
    def cyclic_nu_report(cls) -> Dict[int, int]:
        """nu for each Dong beta->gamma cyclic bond family."""
        return {
            alpha + 1: cls.km_nu(beta, gamma)
            for alpha, beta, gamma in cls.CYCLIC
        }

    @classmethod
    def _build_kmesh(cls, N: int) -> Array:
        # Midpoint mesh avoids special treatment of BZ edges while converging
        # smoothly to Dong's finite-T result.
        x = (np.arange(N) + 0.5) / N
        u, v = np.meshgrid(x, x, indexing="ij")
        return (
            u[..., None] * cls.B1
            + v[..., None] * cls.B2
        ).reshape(-1, 2)

    # ------------------------------------------------------------------
    # Noninteracting Hamiltonian
    # ------------------------------------------------------------------
    def hamiltonian(self, kpts: Array, spin: int) -> Array:
        """
        3x3 primitive-cell Hamiltonian for one Sz sector.

        spin = +1 (up), -1 (down).

        H_t = -t sum_alpha [chi_nn(alpha,+) + h.c.]
        H_KM^NN  = i s lambda_nn  sum_alpha [chi_nn(alpha,+) + h.c. in
                                             directed-hopping convention]
        H_KM^NNN = i s lambda_nnn sum_alpha [chi_nnn(alpha,+) + h.c.]
        """
        if spin not in (+1, -1):
            raise ValueError("spin must be +1 or -1.")

        kpts = np.asarray(kpts, dtype=float).reshape(-1, 2)
        nk = len(kpts)
        H = np.zeros((nk, 3, 3), dtype=np.complex128)

        for alpha, beta, gamma in self.CYCLIC:
            # Dong Eq. (1), symmetric NN bond at q=0:
            f_nn = 1.0 + np.exp(1j * (kpts @ self.A[alpha]))

            # In the cyclic beta->gamma directions, the supplied KM
            # convention gives nu=+1 for all alpha.
            nu = self.km_nu(beta, gamma)
            z_nn = (-self.t + 1j * spin * self.lambda_nn * nu) * f_nn

            H[:, beta, gamma] += z_nn
            H[:, gamma, beta] += np.conj(z_nn)

            # Dong Eq. (5), symmetric NNN bond at q=0.
            f_nnn = (
                np.exp(-1j * (kpts @ self.A[beta]))
                + np.exp(-1j * (kpts @ self.A[gamma]))
            )
            z_nnn = 1j * spin * self.lambda_nnn * nu * f_nnn

            H[:, beta, gamma] += z_nnn
            H[:, gamma, beta] += np.conj(z_nnn)

        return H

    def hamiltonian_at(self, k: Array, spin: int) -> Array:
        return self.hamiltonian(np.asarray(k, float).reshape(1, 2), spin)[0]

    # ------------------------------------------------------------------
    # Filling / chemical potential
    # ------------------------------------------------------------------
    def _fermi(self, E: Array, mu: float) -> Array:
        x = np.clip((E - mu) / self.T, -60.0, 60.0)
        return 1.0 / (np.exp(x) + 1.0)

    def _solve_mu(self) -> float:
        # 3 orbitals x 2 spins = 6 one-particle states per primitive cell.
        target = 6.0 * self.filling

        all_E = np.concatenate(
            [self._base_bands[+1][0], self._base_bands[-1][0]],
            axis=1,
        )

        lo = float(np.min(all_E) - 2.0)
        hi = float(np.max(all_E) + 2.0)

        for _ in range(100):
            mid = 0.5 * (lo + hi)
            n = np.mean(np.sum(self._fermi(all_E, mid), axis=1))
            if n > target:
                hi = mid
            else:
                lo = mid

        return 0.5 * (lo + hi)

    def electrons_per_cell(self) -> float:
        total = 0.0
        for spin in (+1, -1):
            E = self._base_bands[spin][0]
            total += np.mean(np.sum(self._fermi(E, self.mu), axis=1))
        return float(total)

    # ------------------------------------------------------------------
    # Dong bond source vertices
    # ------------------------------------------------------------------
    def _nonhermitian_formfactor(
        self,
        kpts: Array,
        q: Array,
        shell: str,
        parity: str,
        alpha: int,
    ) -> Array:
        """
        f(k,q) in chi(q) = sum_k f(k,q) c_beta,k^dag c_gamma,k+q.

        Dong:
          NN:  f = 1 +/- exp[i (k+q).a_alpha]        (Eq. 15)
          NNN: f = exp[-i(k+q).a_beta]
                   +/- exp[-i(k+q).a_gamma]          (Eq. 16)
        """
        if shell not in {"nn", "nnn"}:
            raise ValueError("shell must be 'nn' or 'nnn'.")
        if parity not in {"+", "-"}:
            raise ValueError("parity must be '+' or '-'.")
        if alpha not in (0, 1, 2):
            raise ValueError("alpha must be 0,1,2.")

        sign = +1.0 if parity == "+" else -1.0
        _, beta, gamma = self.CYCLIC[alpha]
        kpq = np.asarray(kpts) + np.asarray(q)

        if shell == "nn":
            return 1.0 + sign * np.exp(1j * (kpq @ self.A[alpha]))

        return (
            np.exp(-1j * (kpq @ self.A[beta]))
            + sign * np.exp(-1j * (kpq @ self.A[gamma]))
        )

    def source_vertex(
        self,
        kpts: Array,
        q: Array,
        shell: str,
        parity: str,
        component: str,
        alpha: int,
    ) -> Array:
        """
        Vertex Gamma_O(k,q) for the Hermitian real/imaginary component

            O_R = (chi + chi^dag)/2
            O_I = (chi - chi^dag)/(2i).

        It is defined by
            O(q) = sum_k c_k^dag Gamma_O(k,q) c_{k+q}.
        """
        if component not in {"real", "imag"}:
            raise ValueError("component must be 'real' or 'imag'.")

        kpts = np.asarray(kpts, dtype=float).reshape(-1, 2)
        q = np.asarray(q, dtype=float).reshape(2)
        _, beta, gamma = self.CYCLIC[alpha]

        f_forward = self._nonhermitian_formfactor(
            kpts, q, shell, parity, alpha
        )

        # The reverse contribution in chi^dag(-q), rewritten in the same
        # c_k^dag ... c_{k+q} routing, is f^*(k+q,-q).
        f_reverse = np.conj(
            self._nonhermitian_formfactor(
                kpts + q, -q, shell, parity, alpha
            )
        )

        V = np.zeros((len(kpts), 3, 3), dtype=np.complex128)

        if component == "real":
            V[:, beta, gamma] = 0.5 * f_forward
            V[:, gamma, beta] = 0.5 * f_reverse
        else:
            V[:, beta, gamma] = f_forward / (2j)
            V[:, gamma, beta] = -f_reverse / (2j)

        return V

    # ------------------------------------------------------------------
    # Static bare susceptibility
    # ------------------------------------------------------------------
    @staticmethod
    def _qkey(q: Array) -> Tuple[float, float]:
        q = np.asarray(q, float).reshape(2)
        return (round(float(q[0]), 12), round(float(q[1]), 12))

    def _bands_at_shifted_q(
        self,
        q: Array,
        spin: int,
    ) -> Tuple[Array, Array]:
        key = (spin, self._qkey(q))
        if key not in self._band_cache:
            Hq = self.hamiltonian(self.kpts + np.asarray(q), spin)
            self._band_cache[key] = np.linalg.eigh(Hq)
        return self._band_cache[key]

    def susceptibility(
        self,
        q: Optional[Array] = None,
        shell: str = "nn",
        parity: str = "-",
        component: str = "real",
        alpha: int = 0,
    ) -> float:
        """
        Static noninteracting susceptibility

          Pi_O(q) = (1/Nk) sum_{k,n,m,s}
                    [f(E_nk)-f(E_m,k+q)]/[E_m,k+q-E_nk]
                    |<u_nk|Gamma_O(k,q)|u_m,k+q>|^2.

        Default q is M_alpha.
        """
        if q is None:
            q = self.M[alpha]
        q = np.asarray(q, dtype=float).reshape(2)

        V = self.source_vertex(
            self.kpts, q, shell, parity, component, alpha
        )

        total = 0.0

        for spin in (+1, -1):
            Ek, Uk = self._base_bands[spin]
            Eq, Uq = self._bands_at_shifted_q(q, spin)

            mat = np.einsum(
                "kai,kab,kbj->kij",
                Uk.conj(), V, Uq,
                optimize=True,
            )

            fk = self._fermi(Ek, self.mu)
            fq = self._fermi(Eq, self.mu)

            dE = Eq[:, None, :] - Ek[:, :, None]
            num = fk[:, :, None] - fq[:, None, :]

            ratio = np.empty_like(dE, dtype=float)
            close = np.abs(dE) < 1e-10

            ratio[~close] = num[~close] / dE[~close]

            # Smooth divided-difference limit:
            # [f(E)-f(E+dE)]/dE -> -f'(E) = f(1-f)/T.
            Eavg = 0.5 * (Ek[:, :, None] + Eq[:, None, :])
            favg = self._fermi(Eavg, self.mu)
            ratio[close] = (favg * (1.0 - favg) / self.T)[close]

            total += np.sum(ratio * np.abs(mat)**2) / self.Nk

        if self.normalization == "per_spin":
            total *= 0.5

        return float(np.real(total))

    def four_breathing_susceptibilities(self, alpha: int = 0) -> Dict[str, float]:
        """The four antisymmetric (-) susceptibilities used most directly here."""
        return {
            "NN real (-)": self.susceptibility(
                shell="nn", parity="-", component="real", alpha=alpha
            ),
            "NN imag (-)": self.susceptibility(
                shell="nn", parity="-", component="imag", alpha=alpha
            ),
            "NNN real (-)": self.susceptibility(
                shell="nnn", parity="-", component="real", alpha=alpha
            ),
            "NNN imag (-)": self.susceptibility(
                shell="nnn", parity="-", component="imag", alpha=alpha
            ),
        }

    def all_eight_at_M(self, alpha: int = 0) -> Dict[str, float]:
        out = {}
        for shell in ("nn", "nnn"):
            for parity in ("+", "-"):
                for comp in ("real", "imag"):
                    out[f"{shell.upper()} {comp} ({parity})"] = self.susceptibility(
                        shell=shell,
                        parity=parity,
                        component=comp,
                        alpha=alpha,
                    )
        return out

    # ------------------------------------------------------------------
    # Sanity / benchmark helpers
    # ------------------------------------------------------------------
    def sanity_report(self) -> Dict[str, float]:
        k = np.array([0.173, -0.291])

        Hup = self.hamiltonian_at(k, +1)
        Hdn_mk = self.hamiltonian_at(-k, -1)

        herm = np.max(np.abs(Hup - Hup.conj().T))
        trerr = np.max(np.abs(Hup - Hdn_mk.conj()))

        # M saddle energy: middle band at each M, averaged over spin.
        m_middle = []
        for spin in (+1, -1):
            for q in self.M:
                ev = np.linalg.eigvalsh(self.hamiltonian_at(q, spin))
                m_middle.append(ev[1])

        return {
            "hermiticity_error": float(herm),
            "TR_error_Hup(k)-Hdn*(-k)": float(trerr),
            "electrons_per_cell": self.electrons_per_cell(),
            "target_electrons_per_cell": 6.0*self.filling,
            "mu": float(self.mu),
            "mean_M_middle_energy": float(np.mean(m_middle)),
            "max_abs_M_middle_energy": float(np.max(np.abs(m_middle))),
            "nu_alpha1": float(self.cyclic_nu_report()[1]),
            "nu_alpha2": float(self.cyclic_nu_report()[2]),
            "nu_alpha3": float(self.cyclic_nu_report()[3]),
        }

    def c3_breathing_check(
        self,
        shell: str = "nn",
        component: str = "real",
    ) -> Dict[str, float]:
        vals = np.array([
            self.susceptibility(
                shell=shell,
                parity="-",
                component=component,
                alpha=a,
            )
            for a in range(3)
        ])
        return {
            "M1": float(vals[0]),
            "M2": float(vals[1]),
            "M3": float(vals[2]),
            "spread": float(np.max(vals)-np.min(vals)),
            "relative_spread": float(
                (np.max(vals)-np.min(vals)) / max(np.mean(np.abs(vals)), 1e-15)
            ),
        }

    def soc_evenness_check(
        self,
        shell: str = "nn",
        component: str = "real",
        parity: str = "-",
        alpha: int = 0,
    ) -> Dict[str, float]:
        """
        Rebuild +/-lambda models and test the spin-averaged spatial response.
        Time reversal implies an even response in the KM coupling.
        """
        plus = KagomeBareBondResponse(
            N=self.N, T=self.T, filling=self.filling, t=self.t,
            lambda_nn=self.lambda_nn,
            lambda_nnn=self.lambda_nnn,
            normalization=self.normalization,
        )
        minus = KagomeBareBondResponse(
            N=self.N, T=self.T, filling=self.filling, t=self.t,
            lambda_nn=-self.lambda_nn,
            lambda_nnn=-self.lambda_nnn,
            normalization=self.normalization,
        )
        vp = plus.susceptibility(
            shell=shell, parity=parity, component=component, alpha=alpha
        )
        vm = minus.susceptibility(
            shell=shell, parity=parity, component=component, alpha=alpha
        )
        return {
            "chi(+lambda)": vp,
            "chi(-lambda)": vm,
            "abs_difference": abs(vp-vm),
        }

    @classmethod
    def folded_gamma_spectrum(
        cls,
        t: float = 1.0,
        lambda_nn: float = 0.0,
        lambda_nnn: float = 0.0,
        spin: int = +1,
    ) -> Array:
        """
        Primitive-cell spectrum folded to the 2x2-supercell Gamma point:
        union of primitive Gamma and M1,M2,M3 spectra.

        This is useful for comparing directly against the supplied 12-site
        supercell mean-field geometry at k=0.
        """
        tmp = cls(
            N=8, T=0.005, filling=5/12, t=t,
            lambda_nn=lambda_nn, lambda_nnn=lambda_nnn,
        )
        ks = [np.zeros(2), *list(cls.M)]
        vals = [
            np.linalg.eigvalsh(tmp.hamiltonian_at(k, spin))
            for k in ks
        ]
        return np.sort(np.concatenate(vals))


# Dong Fig. 1(c,d) approximate M-point values quoted in the paper.
DONG_M_REFERENCE = {
    "NN real (-)": 1.47,
    "NN imag (-)": 0.96,
    "NNN real (-)": 0.77,
    "NNN imag (-)": 0.99,
}


def benchmark_against_dong(
    N: int = 220,
    T: float = 0.005,
    tolerance: float = 0.04,
) -> Dict[str, object]:
    """
    Reproduce the zero-SOC M1 breathing susceptibilities.

    N=220 is normally enough for all four values to lie within ~0.02 of
    the quoted paper values.  N=300 gives even closer agreement.
    """
    calc = KagomeBareBondResponse(
        N=N, T=T, filling=5/12,
        lambda_nn=0.0, lambda_nnn=0.0,
        normalization="per_spin",
    )
    got = calc.four_breathing_susceptibilities(alpha=0)
    errors = {k: got[k] - DONG_M_REFERENCE[k] for k in got}
    passed = all(abs(errors[k]) < tolerance for k in errors)

    return {
        "passed": passed,
        "N": N,
        "T": T,
        "mu": calc.mu,
        "calculated": got,
        "reference": dict(DONG_M_REFERENCE),
        "errors": errors,
        "sanity": calc.sanity_report(),
        "c3_NN_real": calc.c3_breathing_check("nn", "real"),
        "c3_NNN_imag": calc.c3_breathing_check("nnn", "imag"),
    }


def compare_soc_cases(
    N: int = 180,
    T: float = 0.005,
) -> Dict[str, Dict[str, float]]:
    """
    The immediate calculation of interest:
      no SOC,
      lambda_NN = 0.1,
      lambda_NNN = 0.1,
    all at fixed filling 5/12.
    """
    cases = {
        "no SOC": (0.0, 0.0),
        "NN KM 0.1": (0.1, 0.0),
        "NNN KM 0.1": (0.0, 0.1),
    }

    out: Dict[str, Dict[str, float]] = {}
    for name, (lnn, lnnn) in cases.items():
        calc = KagomeBareBondResponse(
            N=N, T=T, filling=5/12,
            lambda_nn=lnn,
            lambda_nnn=lnnn,
            normalization="per_spin",
        )
        row = {"mu": float(calc.mu)}
        row.update(calc.four_breathing_susceptibilities(alpha=0))
        out[name] = row
    return out


__all__ = [
    "KagomeBareBondResponse",
    "SusceptibilityResult",
    "DONG_M_REFERENCE",
    "benchmark_against_dong",
    "compare_soc_cases",
]

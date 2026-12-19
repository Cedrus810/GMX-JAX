"""Smooth short-range analytic pair potential for A1/D1/E1 verification.

Provides exact analytical energy, forces, and strain derivative dE/d(epsilon)
under periodic boundary conditions (including triclinic boxes) with zero
external ML framework dependencies. Used as the first-day reference fixture
to validate units, signs, edge directions, periodic images, and virial wiring.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class AnalyticPairParams:
    """Smooth shifted repulsive-attractive pair potential:
    u(r) = 0.5 * eps * ((rc - r) / rc)^4  for r < rc, else 0.
    Directed-edge energy sums 0.5 * u(r_ij) over all valid directed edges (i <- j).
    """

    epsilon_kj_mol: float = 10.0
    cutoff_nm: float = 0.6


def evaluate_analytic_pair(
    positions_nm: np.ndarray,
    box_nm: np.ndarray,
    src_indices: np.ndarray,
    dst_indices: np.ndarray,
    edge_shifts: np.ndarray,
    edge_mask: np.ndarray,
    params: AnalyticPairParams = AnalyticPairParams(),
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute (energy_kj_mol, forces_kj_mol_nm, strain_deriv_kj_mol).

    Conventions:
    - receiver i = dst_indices[e], sender j = src_indices[e]
    - d_ij = x[j] - x[i] + edge_shifts[e] @ box_nm
    - Energy E = sum_{e, valid} 0.5 * u(|d_ij|)
    - Force F_k = -dE / dx_k
    - Strain derivative S_ab = dE / d(eps_ab) where x -> x (I + eps), box -> box (I + eps),
      so d_ij -> d_ij (I + eps), giving S = sum_{e, valid} 0.5 * (u'(r)/r) * outer(d_ij, d_ij).
    """
    x = np.asarray(positions_nm, dtype=np.float64)
    box = np.asarray(box_nm, dtype=np.float64)
    src = np.asarray(src_indices, dtype=np.int64)
    dst = np.asarray(dst_indices, dtype=np.int64)
    shifts = np.asarray(edge_shifts, dtype=np.float64)
    mask = np.asarray(edge_mask, dtype=np.float64)

    n_atoms = x.shape[0]
    disp = x[src] - x[dst] + shifts @ box  # d_ij = x_j - x_i + shift @ box
    r2 = np.sum(disp * disp, axis=-1)
    safe_r = np.sqrt(np.where(mask > 0.0, np.maximum(r2, 1e-30), 1.0))

    rc = float(params.cutoff_nm)
    eps = float(params.epsilon_kj_mol)
    active = (mask > 0.0) & (safe_r < rc)
    q = np.where(active, (rc - safe_r) / rc, 0.0)

    # Half-energy per directed edge (each undirected pair appears twice: i<-j and j<-i)
    e_edge = 0.5 * (0.5 * eps * (q ** 4))
    energy = float(np.sum(e_edge))

    # du/dr = -2 * eps / rc * q^3; half-edge factor 0.5 => d(0.5*u)/dr = -(eps / rc) * q^3
    du_dr_half = np.where(active, -(eps / rc) * (q ** 3), 0.0)
    coeff = np.where(active, du_dr_half / safe_r, 0.0)  # d(0.5*u)/d(d_ij) = coeff * d_ij
    g_edge = coeff[:, None] * disp  # d(0.5*u)/d(d_ij)

    # Since d_ij = x_j - x_i + shift @ box:
    # dE/dx_j += g_edge  => F_j -= g_edge
    # dE/dx_i -= g_edge  => F_i += g_edge
    forces = np.zeros((n_atoms, 3), dtype=np.float64)
    np.add.at(forces, dst, g_edge)
    np.add.at(forces, src, -g_edge)

    # S_ab = sum_e (dE/dd_e)_b * d_{e,a} (symmetric for central pair potential)
    strain_deriv = np.einsum("ea,eb->ab", disp, g_edge)
    return energy, forces, strain_deriv

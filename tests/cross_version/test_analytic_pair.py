"""Finite-difference verification for the analytic pair reference fixture.

Validates energy, forces (-dE/dx), and triclinic strain derivative (dE/d_eps)
including periodic image crossings and padded invalid edges.
"""

from __future__ import annotations

import numpy as np

from nnpot_aot.analytic_pair import AnalyticPairParams, evaluate_analytic_pair


def _build_triclinic_fixture():
    # Triclinic box (nm) with 4 atoms, including a pair crossing periodic boundary
    box = np.array(
        [
            [1.00, 0.00, 0.00],
            [0.20, 0.95, 0.00],
            [0.10, 0.15, 0.90],
        ],
        dtype=np.float64,
    )
    positions = np.array(
        [
            [0.05, 0.08, 0.04],
            [0.92, 0.10, 0.06],  # close to atom 0 across -a image
            [0.35, 0.25, 0.18],
            [0.50, 0.45, 0.30],
        ],
        dtype=np.float64,
    )

    # Enumerate directed edges within cutoff using brute-force images in {-1, 0, 1}^3
    params = AnalyticPairParams(epsilon_kj_mol=12.5, cutoff_nm=0.6)
    src_list, dst_list, shift_list = [], [], []
    n = positions.shape[0]
    for i in range(n):
        for j in range(n):
            for sx in (-1, 0, 1):
                for sy in (-1, 0, 1):
                    for sz in (-1, 0, 1):
                        if i == j and sx == 0 and sy == 0 and sz == 0:
                            continue
                        shift = np.array([sx, sy, sz], dtype=np.int32)
                        disp = positions[j] - positions[i] + shift @ box
                        if np.linalg.norm(disp) < params.cutoff_nm:
                            src_list.append(j)
                            dst_list.append(i)
                            shift_list.append(shift)

    # Append 2 padded invalid edges (valid indices, safe mask=0)
    src_list.extend([0, 1])
    dst_list.extend([0, 1])
    shift_list.extend([np.zeros(3, dtype=np.int32), np.zeros(3, dtype=np.int32)])
    mask = np.array([1.0] * (len(src_list) - 2) + [0.0, 0.0], dtype=np.float64)

    return (
        positions,
        box,
        np.array(src_list, dtype=np.int32),
        np.array(dst_list, dtype=np.int32),
        np.array(shift_list, dtype=np.int32),
        mask,
        params,
    )


def test_analytic_pair_forces_and_strain_finite_difference():
    x, box, src, dst, shifts, mask, params = _build_triclinic_fixture()
    e0, forces, strain = evaluate_analytic_pair(x, box, src, dst, shifts, mask, params)
    assert np.isfinite(e0) and e0 > 0.0
    assert np.allclose(np.sum(forces, axis=0), 0.0, atol=1e-12)

    # Force central finite difference
    h = 1e-6
    fd_forces = np.zeros_like(forces)
    for atom in range(x.shape[0]):
        for axis in range(3):
            xp = x.copy()
            xm = x.copy()
            xp[atom, axis] += h
            xm[atom, axis] -= h
            ep, _, _ = evaluate_analytic_pair(xp, box, src, dst, shifts, mask, params)
            em, _, _ = evaluate_analytic_pair(xm, box, src, dst, shifts, mask, params)
            fd_forces[atom, axis] = -(ep - em) / (2.0 * h)

    rel_err_f = np.linalg.norm(forces - fd_forces) / np.linalg.norm(fd_forces)
    assert rel_err_f < 1e-8

    # Strain derivative central finite difference (volume, uniaxial, and shear)
    eps_h = 1e-6
    fd_strain = np.zeros((3, 3), dtype=np.float64)
    for a in range(3):
        for b in range(3):
            d = np.zeros((3, 3), dtype=np.float64)
            d[a, b] = eps_h
            eye = np.eye(3, dtype=np.float64)
            ep, _, _ = evaluate_analytic_pair(
                x @ (eye + d), box @ (eye + d), src, dst, shifts, mask, params
            )
            em, _, _ = evaluate_analytic_pair(
                x @ (eye - d), box @ (eye - d), src, dst, shifts, mask, params
            )
            fd_strain[a, b] = (ep - em) / (2.0 * eps_h)

    rel_err_s = np.linalg.norm(strain - fd_strain) / np.linalg.norm(fd_strain)
    assert rel_err_s < 1e-8

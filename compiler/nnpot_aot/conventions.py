"""Physical unit and graph conventions shared across compiler and tests.

All values align with docs/GMX-NNPot-JAX_Construction_Plan.md (Section D1):
- Positions & box: nm (row vectors: x[N, 3], box[3, 3])
- Energy: kJ/mol
- Forces: kJ/mol/nm
- Strain derivative dE/d(epsilon): kJ/mol ([3, 3])
- Directed edge convention: receiver i <- sender j,
  d_ij = x[j] - x[i] + image_ij @ box
"""

NM_PER_ANGSTROM = 0.1
ANGSTROM_PER_NM = 10.0

# CODATA exact eV -> kJ/mol conversion factor
EV_TO_KJ_MOL = 96.4853321233100184
EV_PER_ANGSTROM_TO_KJ_MOL_NM = EV_TO_KJ_MOL * ANGSTROM_PER_NM

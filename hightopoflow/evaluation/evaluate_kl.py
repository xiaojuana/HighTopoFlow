# -*- coding:utf-8 -*-
"""
Evaluate cyclic peptide generation using KL divergence metrics from CP-Composer paper.

Metrics (aligned with Table 1 of CP-Composer, ICML 2025):
1. Success Rate: proportion of target proteins for which at least one of 5
   generated peptides satisfies the geometric constraints of the specified
   cyclization strategy.
2. AA-KL: KL divergence of amino acid composition distribution between
   generated and reference peptides. Constrained amino acid types are
   EXCLUDED from computation per paper definition.
3. B-KL: KL divergence of backbone dihedral angle (phi, psi) distributions.
4. S-KL: KL divergence of sidechain chi angle distributions.

Key corrections vs. original code:
- [AA-KL] Constrained amino acids are now excluded per paper specification.
- [Stapled] Constraint check now scans ALL positions i in [0, N-4], not just i=0.
  Both Stapled-D (K@i, D@i+3) and Stapled-E (K@i, E@i+4) patterns are checked.
- [Disulfide] Constraint check now scans ALL non-adjacent C-C pairs (i, j),
  not just the hardcoded (0, 3) pair.
- [Bicycle] Position search now scans all (i, i+j1, i+j2) triplets of C
  residues rather than hardcoding positions (0, 6, 12).
- [paper_ref] Reference values are taken directly from Table 1 of the paper.
"""
import os
import json
import argparse
import numpy as np
from tqdm import tqdm
from collections import defaultdict

# ---------------------------------------------------------------------------
# Amino acid constants
# ---------------------------------------------------------------------------
AMINO_ACIDS = ['A', 'R', 'N', 'D', 'C', 'E', 'Q', 'G', 'H', 'I',
               'L', 'K', 'M', 'F', 'P', 'S', 'T', 'W', 'Y', 'V']

THREE_TO_ONE = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C',
    'GLU': 'E', 'GLN': 'Q', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
    'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P',
    'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V'
}

# ---------------------------------------------------------------------------
# FIX 1: Per-condition excluded amino acids for AA-KL computation.
# Paper: "For cyclization patterns that impose amino acid constraints at
# specific positions, we exclude these constrained amino acid types when
# computing the distributions."
# ---------------------------------------------------------------------------
CONSTRAINED_AAS = {
    'stapled':      {'K', 'D', 'E'},   # K at i, D/E at i+3/i+4
    'disulfide':    {'C'},             # C at i and j
    'bicycle':      {'C'},             # C at i, j, k
    'head_to_tail': set(),             # no amino acid constraint
}

# ---------------------------------------------------------------------------
# Sample filtering rules per condition (from success_utils.ipynb)
#

# ---------------------------------------------------------------------------
MIN_PEPTIDE_LENGTH = {
    'stapled':      5,    # len(peptide) >= 5
    'disulfide':    4,    
    'bicycle':      13,   # len(peptide) >= 13
    'head_to_tail': 0,    # no length filter
}

PAPER_DENOMINATORS = {
    'stapled':      70,   # 30.00% = 21/70
    'disulfide':    80,   
    'bicycle':      26,   # 11.53% = 3/26
    'head_to_tail': 86,   
}

def should_filter_sample(gen_seq, ctype):
    'Filter samples using peptide length only. Residue composition belongs to the success numerator.'
    if not gen_seq:
        return True

    peptide_len = len(gen_seq)
    min_len = MIN_PEPTIDE_LENGTH.get(ctype, 0)

    if peptide_len < min_len:
        return True

    return False

# Sidechain chi angle atom definitions
CHI_ATOMS = {
    'R': [['N', 'CA', 'CB', 'CG'], ['CA', 'CB', 'CG', 'CD'],
          ['CB', 'CG', 'CD', 'NE'], ['CG', 'CD', 'NE', 'CZ']],
    'N': [['N', 'CA', 'CB', 'CG']],
    'D': [['N', 'CA', 'CB', 'CG']],
    'C': [['N', 'CA', 'CB', 'SG']],
    'E': [['N', 'CA', 'CB', 'CG'], ['CA', 'CB', 'CG', 'CD']],
    'Q': [['N', 'CA', 'CB', 'CG'], ['CA', 'CB', 'CG', 'CD']],
    'H': [['N', 'CA', 'CB', 'CG']],
    'I': [['N', 'CA', 'CB', 'CG1']],
    'L': [['N', 'CA', 'CB', 'CG']],
    'K': [['N', 'CA', 'CB', 'CG'], ['CA', 'CB', 'CG', 'CD'],
          ['CB', 'CG', 'CD', 'CE'], ['CG', 'CD', 'CE', 'NZ']],
    'M': [['N', 'CA', 'CB', 'CG'], ['CA', 'CB', 'CG', 'SD']],
    'F': [['N', 'CA', 'CB', 'CG']],
    'P': [['N', 'CA', 'CB', 'CG']],
    'S': [['N', 'CA', 'CB', 'OG']],
    'T': [['N', 'CA', 'CB', 'OG1']],
    'W': [['N', 'CA', 'CB', 'CG']],
    'Y': [['N', 'CA', 'CB', 'CG']],
    'V': [['N', 'CA', 'CB', 'CG1']],
}

# ---------------------------------------------------------------------------
# Reference values from CP-Composer Table 1 (w = 1.0 row)
# Used only for display comparison, not for pass/fail logic.
# ---------------------------------------------------------------------------
PAPER_REFS = {
    'stapled':      {'succ': '30.00%', 'aa_kl': 0.1017, 'b_kl': 1.1235, 's_kl': 0.0161},
    'head_to_tail': {'succ': '55.81%', 'aa_kl': 0.1008, 'b_kl': 1.0604, 's_kl': 0.0124},
    'disulfide':    {'succ': '21.25%', 'aa_kl': 0.1477, 'b_kl': 1.0939, 's_kl': 0.0151},
    'bicycle':      {'succ': '11.53%', 'aa_kl': 0.1638, 'b_kl': 1.1490, 's_kl': 0.0395},
}

# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------
def convert_to_serializable(obj):
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, dict):
        return {k: convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_to_serializable(v) for v in obj]
    elif hasattr(obj, 'item'):
        return obj.item()
    return obj

def kl_divergence(p, q, eps=1e-10):
    """KL divergence D_KL(P || Q), with Laplace smoothing."""
    p = np.array(p, dtype=float) + eps
    q = np.array(q, dtype=float) + eps
    p = p / np.sum(p)
    q = q / np.sum(q)
    return float(np.sum(p * np.log(p / q)))

def angle_to_histogram(angles, n_bins=36):
    if len(angles) == 0:
        return np.ones(n_bins) / n_bins
    hist, _ = np.histogram(angles, bins=n_bins, range=(-180, 180))
    return hist / max(np.sum(hist), 1)

# ---------------------------------------------------------------------------
# FIX 1 implementation: AA distribution with exclusion list
# ---------------------------------------------------------------------------
def get_aa_distribution(sequences, exclude_aas=None):
    """
    Get amino acid distribution from a list of sequences.

    Args:
        sequences: list of str, each a single-letter amino acid sequence.
        exclude_aas: set of single-letter codes to exclude from counting.
                     Per paper, constrained amino acids are excluded for
                     cyclization patterns that enforce specific types.
    """
    if exclude_aas is None:
        exclude_aas = set()

    counts = defaultdict(int)
    total = 0
    for seq in sequences:
        for aa in seq:
            if aa in AMINO_ACIDS and aa not in exclude_aas:
                counts[aa] += 1
                total += 1

    effective_aas = [aa for aa in AMINO_ACIDS if aa not in exclude_aas]
    dist = [counts[aa] / max(total, 1) for aa in effective_aas]
    return dist, effective_aas

# ---------------------------------------------------------------------------
# Backbone dihedral angles
# ---------------------------------------------------------------------------

from Bio.PDB import PDBParser
from Bio.PDB.vectors import calc_dihedral

def calculate_dihedral_angle(residue, prev_residue, next_residue, angle_type):
    try:
        if angle_type == 'phi':
            if prev_residue is None:
                return None
            atoms = [
                prev_residue['C'].get_vector(),
                residue['N'].get_vector(),
                residue['CA'].get_vector(),
                residue['C'].get_vector()
            ]
        elif angle_type == 'psi':
            if next_residue is None:
                return None
            atoms = [
                residue['N'].get_vector(),
                residue['CA'].get_vector(),
                residue['C'].get_vector(),
                next_residue['N'].get_vector()
            ]
        else:
            return None
        return np.degrees(calc_dihedral(*atoms))
    except Exception:
        return None

def get_backbone_angles(pdb_path, chain_id):
    parser = PDBParser(QUIET=True)
    try:
        struct = parser.get_structure('pep', pdb_path)
    except Exception:
        return [], []

    phi_angles, psi_angles = [], []
    for model in struct:
        if chain_id not in model:
            continue
        residues = list(model[chain_id].get_residues())
        for i, res in enumerate(residues):
            prev_res = residues[i - 1] if i > 0 else None
            next_res = residues[i + 1] if i < len(residues) - 1 else None
            phi = calculate_dihedral_angle(res, prev_res, next_res, 'phi')
            psi = calculate_dihedral_angle(res, prev_res, next_res, 'psi')
            if phi is not None:
                phi_angles.append(phi)
            if psi is not None:
                psi_angles.append(psi)
    return phi_angles, psi_angles

# ---------------------------------------------------------------------------
# Sidechain chi angles
# ---------------------------------------------------------------------------
def calculate_chi_angles(residue):
    aa = THREE_TO_ONE.get(residue.get_resname())
    if aa is None or aa not in CHI_ATOMS:
        return []
    chi_angles = []
    for chi_def in CHI_ATOMS[aa]:
        try:
            atoms = [residue[a].get_vector() for a in chi_def]
            chi_angles.append(np.degrees(calc_dihedral(*atoms)))
        except Exception:
            pass
    return chi_angles

def get_sidechain_angles(pdb_path, chain_id):
    parser = PDBParser(QUIET=True)
    try:
        struct = parser.get_structure('pep', pdb_path)
    except Exception:
        return []
    all_chi = []
    for model in struct:
        if chain_id not in model:
            continue
        for res in model[chain_id].get_residues():
            all_chi.extend(calculate_chi_angles(res))
    return all_chi

# ---------------------------------------------------------------------------
# Constraint checkers — one per cyclization strategy
# ---------------------------------------------------------------------------

def calculate_head_tail_distance(pdb_path, lig_chain):
    """
    Head-to-tail: amide bond between first and last residue.
    Paper constraint: C_alpha distance between residue 0 and residue N-1 < d_P.
    d_P corresponds to the amide bond length; we use 3.80 Å as threshold
    (consistent with the yaml text_guidance value).
    """
    try:
        parser = PDBParser(QUIET=True)
        struct = parser.get_structure('pep', pdb_path)
        for model in struct:
            if lig_chain not in model:
                continue
            residues = list(model[lig_chain].get_residues())
            if len(residues) < 2:
                return None
            ca_first = residues[0]['CA'].coord
            ca_last = residues[-1]['CA'].coord
            dist = float(np.linalg.norm(ca_first - ca_last))
            return {'distance': dist, 'is_valid': dist < 3.80}
    except Exception:
        return None

# ---------------------------------------------------------------------------
# FIX 2: Stapled — scan all positions i, not just i=0
# Paper: K at position i, D at i+3 (Stapled-D) or E at i+4 (Stapled-E).
# A peptide is valid if ANY such pair exists and satisfies the distance.
# ---------------------------------------------------------------------------
def calculate_stapled_constraint(pdb_path, lig_chain):
    """
    Stapled peptide constraint check.

    Scans ALL positions i in the sequence:
      - Stapled-D: K@i and D@(i+3), C_alpha distance < d_KD
      - Stapled-E: K@i and E@(i+4), C_alpha distance < d_KE

    The peptide is considered valid if at least one valid (i, partner) pair
    is found. The best (smallest distance) valid pair is returned.

    Distance thresholds are set to the typical Cα–Cα distance for a
    K-D/E side-chain crosslink (~6–7 Å); we use 7.0 Å as a generous
    upper bound consistent with the model's Cα-level representation.
    Note: the paper measures distances in Cα coordinates (footnote 1).
    Adjust D_STAPLED_THRESHOLD if you have access to the original energy
    function threshold from energies/dist.py.
    """
    # Cα-level distance threshold for stapled crosslink.
    # Official CP-Composer success_utils.ipynb: 4 < dist < 6.5 Å
    # Lower bound 4 Å: excludes structural collapse (side chains need space)
    # Upper bound 6.5 Å: typical α-helix i,i+3 Cα–Cα is 5.5–6.5 Å
    D_STAPLED_LB = 4.0   # Å — lower bound
    D_STAPLED_UB = 6.5   # Å — upper bound

    try:
        parser = PDBParser(QUIET=True)
        struct = parser.get_structure('pep', pdb_path)
        for model in struct:
            if lig_chain not in model:
                continue
            residues = list(model[lig_chain].get_residues())
            n = len(residues)

            aas = [THREE_TO_ONE.get(r.get_resname(), 'X') for r in residues]
            coords = []
            for r in residues:
                try:
                    coords.append(r['CA'].coord)
                except KeyError:
                    coords.append(None)

            best = None  # track the best (smallest dist) valid pair

            # Stapled-D: K@i, D@(i+3)
            for i in range(n - 3):
                if aas[i] == 'K' and aas[i + 3] == 'D':
                    if coords[i] is not None and coords[i + 3] is not None:
                        dist = float(np.linalg.norm(coords[i] - coords[i + 3]))
                        if D_STAPLED_LB < dist < D_STAPLED_UB:
                            if best is None or dist < best['distance']:
                                best = {
                                    'distance': dist,
                                    'is_valid': True,
                                    'is_valid_aa': True,
                                    'is_valid_dist': True,
                                    'pos_i': i,
                                    'pos_partner': i + 3,
                                    'aa_i': 'K',
                                    'aa_partner': 'D',
                                    'pattern': 'Stapled-D',
                                }

            # Stapled-E: K@i, E@(i+4)
            for i in range(n - 4):
                if aas[i] == 'K' and aas[i + 4] == 'E':
                    if coords[i] is not None and coords[i + 4] is not None:
                        dist = float(np.linalg.norm(coords[i] - coords[i + 4]))
                        if D_STAPLED_LB < dist < D_STAPLED_UB:
                            if best is None or dist < best['distance']:
                                best = {
                                    'distance': dist,
                                    'is_valid': True,
                                    'is_valid_aa': True,
                                    'is_valid_dist': True,
                                    'pos_i': i,
                                    'pos_partner': i + 4,
                                    'aa_i': 'K',
                                    'aa_partner': 'E',
                                    'pattern': 'Stapled-E',
                                }

            if best is not None:
                return best

            # No valid pair found — report the closest K-D/E pair for debugging
            debug_best_dist = None
            debug_info = {}
            for i in range(n - 3):
                if aas[i] == 'K':
                    # check i+3 (D) and i+4 (E)
                    for offset, partner_aa in [(3, 'D'), (4, 'E')]:
                        j = i + offset
                        if j < n and aas[j] == partner_aa:
                            if coords[i] is not None and coords[j] is not None:
                                dist = float(np.linalg.norm(coords[i] - coords[j]))
                                if debug_best_dist is None or dist < debug_best_dist:
                                    debug_best_dist = dist
                                    debug_info = {
                                        'distance': dist,
                                        'is_valid': False,
                                        'is_valid_aa': True,
                                        'is_valid_dist': D_STAPLED_LB < dist < D_STAPLED_UB,
                                        'pos_i': i,
                                        'pos_partner': j,
                                        'aa_i': 'K',
                                        'aa_partner': partner_aa,
                                        'pattern': f'Stapled-{"D" if partner_aa == "D" else "E"}',
                                    }

            if debug_info:
                return debug_info

            # No K-D/E pair at all
            return {
                'distance': None,
                'is_valid': False,
                'is_valid_aa': False,
                'is_valid_dist': False,
                'pos_i': -1,
                'pos_partner': -1,
                'aa_i': 'X',
                'aa_partner': 'X',
                'pattern': 'none',
            }
    except Exception:
        return None

# ---------------------------------------------------------------------------
# FIX 3: Disulfide — scan ALL non-adjacent C-C pairs
# Paper: two cysteines at indices i, j (non-adjacent in sequence) connected
# by a disulfur bond of length d_S.
# "Non-adjacent" is interpreted as |i - j| >= 2 (at least 1 residue apart).
# ---------------------------------------------------------------------------
def calculate_disulfide_constraint(pdb_path, lig_chain):
    """
    Disulfide peptide constraint check.

    Searches ALL pairs (i, j) with i < j and |i-j| >= 2 where both
    residues are Cysteine, and checks whether the Cα distance < d_S.

    The disulfur bond S–S length is ~2.05 Å; the corresponding Cα–Cα
    distance is ~5–6 Å for a typical disulfide.
    Official CP-Composer success_utils.ipynb: < 6 Å
    PDB statistics: mean 6.02 Å, using < 6 Å covers ~P50.
    """
    D_DISULFIDE = 6.0   # Å — official CP-Composer threshold

    try:
        parser = PDBParser(QUIET=True)
        struct = parser.get_structure('pep', pdb_path)
        for model in struct:
            if lig_chain not in model:
                continue
            residues = list(model[lig_chain].get_residues())
            n = len(residues)
            if n < 3:
                return None

            aas = [THREE_TO_ONE.get(r.get_resname(), 'X') for r in residues]
            coords = []
            for r in residues:
                try:
                    coords.append(r['CA'].coord)
                except KeyError:
                    coords.append(None)

            # Find all non-adjacent C-C pairs
            cys_indices = [i for i in range(n) if aas[i] == 'C']
            best = None

            for idx_a in range(len(cys_indices)):
                for idx_b in range(idx_a + 1, len(cys_indices)):
                    i, j = cys_indices[idx_a], cys_indices[idx_b]
                    if j - i < 2:          # adjacent — skip
                        continue
                    if coords[i] is None or coords[j] is None:
                        continue
                    dist = float(np.linalg.norm(coords[i] - coords[j]))
                    if dist < D_DISULFIDE:
                        if best is None or dist < best['distance']:
                            best = {
                                'distance': dist,
                                'is_valid': True,
                                'is_valid_aa': True,
                                'is_valid_dist': True,
                                'pos_i': i,
                                'pos_j': j,
                                'aa_i': 'C',
                                'aa_j': 'C',
                            }

            if best is not None:
                return best

            # No valid pair — return closest C-C for debugging
            debug = None
            for idx_a in range(len(cys_indices)):
                for idx_b in range(idx_a + 1, len(cys_indices)):
                    i, j = cys_indices[idx_a], cys_indices[idx_b]
                    if j - i < 2:
                        continue
                    if coords[i] is None or coords[j] is None:
                        continue
                    dist = float(np.linalg.norm(coords[i] - coords[j]))
                    if debug is None or dist < debug['distance']:
                        debug = {
                            'distance': dist,
                            'is_valid': False,
                            'is_valid_aa': True,
                            'is_valid_dist': dist < D_DISULFIDE,
                            'pos_i': i,
                            'pos_j': j,
                            'aa_i': 'C',
                            'aa_j': 'C',
                        }
            if debug:
                return debug

            # No non-adjacent C-C at all
            return {
                'distance': None,
                'is_valid': False,
                'is_valid_aa': len(cys_indices) >= 2,
                'is_valid_dist': False,
            }
    except Exception:
        return None

# ---------------------------------------------------------------------------
# FIX 4: Bicycle — scan all C triplets, not just fixed (0, 6, 12)
# Paper: three cysteines at i, j, k (non-adjacent) connected via
# 1,3,5-trimethylbenzene, forming an equilateral triangle of side d_T.
# We search the best triplet of Cys residues whose pairwise Cα distances
# are all < d_T.
# ---------------------------------------------------------------------------
def calculate_bicycle_constraint(pdb_path, lig_chain):
    """
    Bicycle peptide constraint check.

    Searches ALL triplets (i, j, k) of Cysteine residues (all pairwise
    non-adjacent, i.e., min gap >= 2) and checks whether all three pairwise
    carbonyl C distances are in range (6, 10) Å.

    IMPORTANT: Uses carbonyl C atom (not Cα) to match success_utils.ipynb exactly!
    Official CP-Composer success_utils.ipynb: 6 < dist < 10 Å
    """
    D_BICYCLE_LB = 6.0   # Å — lower bound
    D_BICYCLE_UB = 10.0  # Å — upper bound

    try:
        parser = PDBParser(QUIET=True)
        struct = parser.get_structure('pep', pdb_path)
        for model in struct:
            if lig_chain not in model:
                continue
            residues = list(model[lig_chain].get_residues())
            n = len(residues)
            if n < 5:
                return None

            aas = [THREE_TO_ONE.get(r.get_resname(), 'X') for r in residues]
            # Use carbonyl C atom (not Cα) to match success_utils.ipynb
            coords = []
            for r in residues:
                try:
                    coords.append(r['C'].coord)  # Carbonyl C, not CA!
                except KeyError:
                    coords.append(None)

            cys_indices = [i for i in range(n) if aas[i] == 'C']
            cys_count = len(cys_indices)

            # success_utils.ipynb: Cys count must be 3 or 4
            # This is part of SUCCESS CRITERIA, not eligibility filter
            if cys_count < 3 or cys_count > 4:
                return {
                    'is_valid': False,
                    'is_valid_aa': False,  # Cys count not in [3,4]
                    'is_valid_dist': False,
                    'dist_ij': None, 'dist_ik': None, 'dist_jk': None,
                    'cys_count': cys_count,
                }

            best = None
            best_max_dist = float('inf')

            for a in range(len(cys_indices)):
                for b in range(a + 1, len(cys_indices)):
                    for c in range(b + 1, len(cys_indices)):
                        i = cys_indices[a]
                        j = cys_indices[b]
                        k = cys_indices[c]

                        # All pairs must be non-adjacent
                        if j - i < 2 or k - j < 2:
                            continue

                        if any(coords[x] is None for x in [i, j, k]):
                            continue

                        d_ij = float(np.linalg.norm(coords[i] - coords[j]))
                        d_ik = float(np.linalg.norm(coords[i] - coords[k]))
                        d_jk = float(np.linalg.norm(coords[j] - coords[k]))

                        max_d = max(d_ij, d_ik, d_jk)
                        min_d = min(d_ij, d_ik, d_jk)
                        # All three distances must be in range (LB, UB)
                        if min_d > D_BICYCLE_LB and max_d < D_BICYCLE_UB:
                            if max_d < best_max_dist:
                                best_max_dist = max_d
                                best = {
                                    'dist_ij': d_ij,
                                    'dist_ik': d_ik,
                                    'dist_jk': d_jk,
                                    'is_valid': True,
                                    'is_valid_aa': True,
                                    'is_valid_dist': True,
                                    'pos_i': i,
                                    'pos_j': j,
                                    'pos_k': k,
                                }

            if best is not None:
                return best

            # No valid triplet — report closest for debugging
            debug = None
            debug_max = float('inf')
            for a in range(len(cys_indices)):
                for b in range(a + 1, len(cys_indices)):
                    for c in range(b + 1, len(cys_indices)):
                        i, j, k = cys_indices[a], cys_indices[b], cys_indices[c]
                        if j - i < 2 or k - j < 2:
                            continue
                        if any(coords[x] is None for x in [i, j, k]):
                            continue
                        d_ij = float(np.linalg.norm(coords[i] - coords[j]))
                        d_ik = float(np.linalg.norm(coords[i] - coords[k]))
                        d_jk = float(np.linalg.norm(coords[j] - coords[k]))
                        max_d = max(d_ij, d_ik, d_jk)
                        min_d = min(d_ij, d_ik, d_jk)
                        if max_d < debug_max:
                            debug_max = max_d
                            debug = {
                                'dist_ij': d_ij,
                                'dist_ik': d_ik,
                                'dist_jk': d_jk,
                                'is_valid': False,
                                'is_valid_aa': True,
                                'is_valid_dist': min_d > D_BICYCLE_LB and max_d < D_BICYCLE_UB,
                                'pos_i': i, 'pos_j': j, 'pos_k': k,
                            }
            if debug:
                return debug

            return {
                'is_valid': False,
                'is_valid_aa': len(cys_indices) >= 3,
                'is_valid_dist': False,
                'dist_ij': None, 'dist_ik': None, 'dist_jk': None,
            }
    except Exception:
        return None

# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------
def main(args):
    # Auto-generate output path
    if args.output is None:
        result_dir = os.path.dirname(os.path.abspath(args.result_jsonl))
        args.output = os.path.join(result_dir, 'kl_metrics.json')

    # Auto-detect condition type from path
    if args.condition_type is None:
        p = args.result_jsonl.lower()
        if 'stapled' in p or 'condition1' in p:
            args.condition_type = 'stapled'
        elif 'disulfide' in p or 'condition3' in p:
            args.condition_type = 'disulfide'
        elif 'bicycle' in p or 'condition4' in p:
            args.condition_type = 'bicycle'
        else:
            args.condition_type = 'head_to_tail'

    ctype = args.condition_type
    exclude_aas = CONSTRAINED_AAS[ctype]   # FIX 1 — passed to AA-KL later
    paper = PAPER_REFS.get(ctype, {})

    print(f"\nCondition type : {ctype.upper()}")
    print(f"Excluded AAs for AA-KL: {sorted(exclude_aas) if exclude_aas else 'none'}")
    print(f"Paper reference (w=1.0): {paper}\n")

    # Load results.jsonl
    results = []
    with open(args.result_jsonl, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                results.append(json.loads(line))
    print(f"Loaded {len(results)} entries from {args.result_jsonl}")

    # Accumulate data
    gen_sequences = []
    ref_sequences = []
    gen_phi, gen_psi = [], []
    ref_phi, ref_psi = [], []
    gen_chi, ref_chi = [], []
    constraint_results = []
    filtered_results = []  # Track which results passed the filter
    filter_stats = {'total': 0, 'filtered_length': 0, 'passed': 0}

    for result in tqdm(results, desc='Extracting features'):
        gen_pdb   = result['gen_pdb']
        ref_pdb   = result['ref_pdb']
        lig_chain = result['lig_chain']
        gen_seq   = result.get('gen_seq', '')
        ref_seq   = result.get('ref_seq', '')

        filter_stats['total'] += 1

        # Apply LENGTH-ONLY filtering (matching success_utils.ipynb)
        
        if should_filter_sample(gen_seq, ctype):
            filter_stats['filtered_length'] += 1
            continue

        filter_stats['passed'] += 1
        filtered_results.append(result)

        if gen_seq:
            gen_sequences.append(gen_seq)
        if ref_seq:
            ref_sequences.append(ref_seq)

        phi, psi = get_backbone_angles(gen_pdb, lig_chain)
        gen_phi.extend(phi); gen_psi.extend(psi)

        phi, psi = get_backbone_angles(ref_pdb, lig_chain)
        ref_phi.extend(phi); ref_psi.extend(psi)

        gen_chi.extend(get_sidechain_angles(gen_pdb, lig_chain))
        ref_chi.extend(get_sidechain_angles(ref_pdb, lig_chain))

        # Constraint check — dispatched by condition type
        if ctype == 'stapled':
            c = calculate_stapled_constraint(gen_pdb, lig_chain)
        elif ctype == 'disulfide':
            c = calculate_disulfide_constraint(gen_pdb, lig_chain)
        elif ctype == 'bicycle':
            c = calculate_bicycle_constraint(gen_pdb, lig_chain)
        else:  # head_to_tail
            c = calculate_head_tail_distance(gen_pdb, lig_chain)

        constraint_results.append(c if c is not None else {'is_valid': False})

    # Print filter statistics
    min_len = MIN_PEPTIDE_LENGTH.get(ctype, 0)
    print(f"\nFilter Statistics (LENGTH-ONLY, matching success_utils.ipynb):")
    print(f"  Total samples loaded   : {filter_stats['total']}")
    if min_len > 0:
        print(f"  Filtered (length < {min_len}) : {filter_stats['filtered_length']}")
    else:
        print(f"  Filtered (no length filter): 0")
    print(f"  Samples after filter   : {filter_stats['passed']}")

    # ------------------------------------------------------------------
    # 1. Success Rate
    # Paper: proportion of target proteins for which at least 1 of the
    # n_samples generated peptides satisfies the geometric constraints.
    # ------------------------------------------------------------------
    target_map = defaultdict(list)
    for i, result in enumerate(filtered_results):
        # Strip trailing _gen_X or _X suffix to get target id
        tid = result['id']
        # Try to remove _gen_N or _N suffix
        for sep in ('_gen_', '_'):
            parts = tid.rsplit(sep, 1)
            if len(parts) == 2 and parts[1].isdigit():
                tid = parts[0]
                break
        target_map[tid].append(constraint_results[i])

    successful_targets = sum(
        1 for cs in target_map.values()
        if any(c.get('is_valid', False) for c in cs)
    )
    total_targets  = len(target_map)
    valid_samples  = sum(1 for c in constraint_results if c.get('is_valid', False))
    success_rate   = successful_targets / max(total_targets, 1)

    # ------------------------------------------------------------------
    # 2. AA-KL  (FIX 1: exclude constrained amino acids)
    # ------------------------------------------------------------------
    gen_dist, eff_aas = get_aa_distribution(gen_sequences, exclude_aas=exclude_aas)
    ref_dist, _       = get_aa_distribution(ref_sequences, exclude_aas=exclude_aas)
    aa_kl = kl_divergence(gen_dist, ref_dist)

    # ------------------------------------------------------------------
    # 3. B-KL
    # ------------------------------------------------------------------
    phi_kl = kl_divergence(angle_to_histogram(gen_phi), angle_to_histogram(ref_phi))
    psi_kl = kl_divergence(angle_to_histogram(gen_psi), angle_to_histogram(ref_psi))
    b_kl   = (phi_kl + psi_kl) / 2.0

    # ------------------------------------------------------------------
    # 4. S-KL
    # ------------------------------------------------------------------
    s_kl = kl_divergence(angle_to_histogram(gen_chi), angle_to_histogram(ref_chi))

    # ------------------------------------------------------------------
    # Print report
    # ------------------------------------------------------------------
    sep = '=' * 65
    print(f"\n{sep}")
    print(f"  EVALUATION RESULTS  —  {ctype.upper()}")
    print(f"  (CP-Composer paper metrics, Table 1)")
    print(sep)

    paper_denom = PAPER_DENOMINATORS.get(ctype, '?')
    print(f"\n[1] Success Rate")
    print(f"    Definition : ≥1 of {args.n_samples} samples satisfies geometric constraint")
    print(f"    Ours       : {successful_targets}/{total_targets}  ({100*success_rate:.2f}%)")
    print(f"    Paper w=1.0: {paper.get('succ', 'N/A')} (ref denominator={paper_denom}, may differ)")
    print(f"    (valid samples: {valid_samples}/{len(constraint_results)})")
    if total_targets != paper_denom:
        print(f"    NOTE: Our denominator ({total_targets}) differs from paper ({paper_denom}).")

    print(f"\n[2] AA-KL  (lower = better, constrained AAs excluded: {sorted(exclude_aas) or 'none'})")
    print(f"    Ours       : {aa_kl:.4f}")
    print(f"    Paper w=1.0: {paper.get('aa_kl', 'N/A')}")

    print(f"\n[3] B-KL   (backbone phi/psi, lower = better)")
    print(f"    Phi-KL     : {phi_kl:.4f}")
    print(f"    Psi-KL     : {psi_kl:.4f}")
    print(f"    B-KL (avg) : {b_kl:.4f}")
    print(f"    Paper w=1.0: {paper.get('b_kl', 'N/A')}")

    print(f"\n[4] S-KL   (sidechain chi1-4, lower = better)")
    print(f"    Ours       : {s_kl:.4f}")
    print(f"    Paper w=1.0: {paper.get('s_kl', 'N/A')}")

    # Constraint-specific distance statistics
    print(f"\n[5] Constraint Distance Statistics")
    _print_distance_stats(ctype, constraint_results, valid_samples)

    # Successful sample details
    _print_success_details(ctype, filtered_results, constraint_results, target_map, successful_targets, total_targets)

    print(f"\n{sep}\n")

    # ------------------------------------------------------------------
    # Save JSON
    # ------------------------------------------------------------------
    metrics = {
        'condition_type':        ctype,
        'success_rate':          success_rate,
        'successful_targets':    successful_targets,
        'total_targets':         total_targets,
        'paper_denominator':     PAPER_DENOMINATORS.get(ctype, None),
        'valid_samples':         valid_samples,
        'total_samples':         len(constraint_results),
        'filter_stats':          filter_stats,
        'aa_kl':                 aa_kl,
        'b_kl':                  b_kl,
        'phi_kl':                phi_kl,
        'psi_kl':                psi_kl,
        's_kl':                  s_kl,
        'excluded_aas_for_aa_kl': sorted(exclude_aas),
        'paper_reference_w1':    paper,
    }
    with open(args.output, 'w') as f:
        json.dump(convert_to_serializable(metrics), f, indent=2)
    print(f"Metrics saved to: {args.output}")

    # Save successful sample list
    _save_success_list(args.output, ctype, filtered_results, constraint_results)

# ---------------------------------------------------------------------------
# Helper: print distance statistics per condition
# ---------------------------------------------------------------------------
def _print_distance_stats(ctype, constraint_results, valid_samples):
    if ctype == 'head_to_tail':
        dists = [c['distance'] for c in constraint_results if c.get('distance') is not None]
        if dists:
            print(f"    Head-tail Cα dist (all): mean={np.mean(dists):.2f}  "
                  f"median={np.median(dists):.2f}  "
                  f"min={np.min(dists):.2f}  max={np.max(dists):.2f}  Å")
            print(f"    Threshold: < 3.80 Å  |  Valid samples: {valid_samples}/{len(constraint_results)}")

    elif ctype == 'stapled':
        dists = [c['distance'] for c in constraint_results if c.get('distance') is not None]
        aa_v  = sum(1 for c in constraint_results if c.get('is_valid_aa', False))
        dst_v = sum(1 for c in constraint_results if c.get('is_valid_dist', False))
        if dists:
            print(f"    Best K–D/E Cα dist: mean={np.mean(dists):.2f}  "
                  f"min={np.min(dists):.2f}  max={np.max(dists):.2f}  Å")
        print(f"    AA valid (K–D/E found) : {aa_v}/{len(constraint_results)}")
        print(f"    Dist valid (< thresh)  : {dst_v}/{len(constraint_results)}")
        print(f"    Both valid             : {valid_samples}/{len(constraint_results)}")

    elif ctype == 'disulfide':
        dists = [c['distance'] for c in constraint_results if c.get('distance') is not None]
        aa_v  = sum(1 for c in constraint_results if c.get('is_valid_aa', False))
        dst_v = sum(1 for c in constraint_results if c.get('is_valid_dist', False))
        if dists:
            print(f"    Best C–C Cα dist: mean={np.mean(dists):.2f}  "
                  f"min={np.min(dists):.2f}  max={np.max(dists):.2f}  Å")
        print(f"    AA valid (C–C pair found): {aa_v}/{len(constraint_results)}")
        print(f"    Dist valid (< thresh)    : {dst_v}/{len(constraint_results)}")
        print(f"    Both valid               : {valid_samples}/{len(constraint_results)}")

    elif ctype == 'bicycle':
        aa_v  = sum(1 for c in constraint_results if c.get('is_valid_aa', False))
        dst_v = sum(1 for c in constraint_results if c.get('is_valid_dist', False))
        d_ij  = [c['dist_ij'] for c in constraint_results if c.get('dist_ij') is not None]
        d_ik  = [c['dist_ik'] for c in constraint_results if c.get('dist_ik') is not None]
        d_jk  = [c['dist_jk'] for c in constraint_results if c.get('dist_jk') is not None]
        if d_ij:
            print(f"    Best triplet — d_ij: {np.mean(d_ij):.2f}  "
                  f"d_ik: {np.mean(d_ik):.2f}  d_jk: {np.mean(d_jk):.2f}  Å (mean)")
        print(f"    AA valid (C–C–C triplet): {aa_v}/{len(constraint_results)}")
        print(f"    All dist valid           : {dst_v}/{len(constraint_results)}")
        print(f"    Both valid               : {valid_samples}/{len(constraint_results)}")

# ---------------------------------------------------------------------------
# Helper: print successful sample details
# ---------------------------------------------------------------------------
def _print_success_details(ctype, results, constraint_results, target_map,
                           successful_targets, total_targets):
    print(f"\n[6] Successful Target Summary")
    print('-' * 65)
    successful_by_target = defaultdict(list)
    for tid, cs in target_map.items():
        for i, result in enumerate(results):
            r_tid = result['id']
            for sep in ('_gen_', '_'):
                parts = r_tid.rsplit(sep, 1)
                if len(parts) == 2 and parts[1].isdigit():
                    r_tid = parts[0]
                    break
            if r_tid == tid and i < len(constraint_results):
                if constraint_results[i].get('is_valid', False):
                    successful_by_target[tid].append({
                        'result': result,
                        'constraint': constraint_results[i],
                    })

    for tid in sorted(successful_by_target):
        items = successful_by_target[tid]
        print(f"  {tid}: {len(items)} valid sample(s)")
        for item in items:
            c = item['constraint']
            if ctype == 'bicycle':
                print(f"    d_ij={c.get('dist_ij', '?'):.2f}  "
                      f"d_ik={c.get('dist_ik', '?'):.2f}  "
                      f"d_jk={c.get('dist_jk', '?'):.2f}  Å")
            else:
                print(f"    dist={c.get('distance', '?'):.2f} Å  "
                      f"pdb={item['result']['gen_pdb']}")

    print('-' * 65)
    print(f"  Successful targets: {successful_targets}/{total_targets}")

# ---------------------------------------------------------------------------
# Helper: save success list text file
# ---------------------------------------------------------------------------
def _save_success_list(output_path, ctype, results, constraint_results):
    txt_path = output_path.replace('.json', '_success_list.txt')
    with open(txt_path, 'w') as f:
        f.write(f"Successful Cyclic Peptide Samples — {ctype.upper()}\n")
        f.write('=' * 70 + '\n\n')
        for i, result in enumerate(results):
            if i >= len(constraint_results):
                break
            c = constraint_results[i]
            if not c.get('is_valid', False):
                continue
            f.write(f"ID          : {result['id']}\n")
            f.write(f"Sequence    : {result.get('gen_seq', 'N/A')}\n")
            if ctype == 'bicycle':
                f.write(f"d_ij / d_ik / d_jk : "
                        f"{c.get('dist_ij','?'):.2f} / "
                        f"{c.get('dist_ik','?'):.2f} / "
                        f"{c.get('dist_jk','?'):.2f}  Å\n")
            else:
                dist = c.get('distance')
                f.write(f"Distance    : {dist:.2f} Å\n" if dist is not None else "Distance    : N/A\n")
            f.write(f"Gen PDB     : {result['gen_pdb']}\n")
            f.write(f"Ref PDB     : {result['ref_pdb']}\n\n")
    print(f"Success list saved to: {txt_path}")

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse():
    parser = argparse.ArgumentParser(
        description='Evaluate cyclic peptide generation (aligned with CP-Composer paper)')
    parser.add_argument('--result_jsonl', type=str, required=True,
                        help='Path to results.jsonl produced by generate.py')
    parser.add_argument('--output', type=str, default=None,
                        help='Path to save metrics JSON (auto-generated if omitted)')
    parser.add_argument('--n_samples', type=int, default=5,
                        help='Number of samples generated per target (default: 5)')
    parser.add_argument('--condition_type', type=str, default=None,
                        choices=['head_to_tail', 'stapled', 'disulfide', 'bicycle'],
                        help='Cyclization type (auto-detected from path if omitted)')
    return parser.parse_args()

if __name__ == '__main__':
    main(parse())

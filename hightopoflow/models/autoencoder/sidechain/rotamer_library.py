# -*- coding:utf-8 -*-
"""
Rotamer Library for constraining sidechain conformations.

Uses Dunbrack rotamer library statistics to guide chi angle predictions
towards physically realistic conformations.
"""
import torch
import torch.nn as nn
import numpy as np
from hightopoflow.models.autoencoder.sidechain.constants import AA20

# Rotamer templates must be supplied separately with redistribution permission.

AA_3TO1 = {
    'ALA': 'A', 'CYS': 'C', 'ASP': 'D', 'GLU': 'E', 'PHE': 'F',
    'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LYS': 'K', 'LEU': 'L',
    'MET': 'M', 'ASN': 'N', 'PRO': 'P', 'GLN': 'Q', 'ARG': 'R',
    'SER': 'S', 'THR': 'T', 'VAL': 'V', 'TRP': 'W', 'TYR': 'Y'
}

AA_1TO3 = {v: k for k, v in AA_3TO1.items()}

class RotamerLibrary(nn.Module):
    'Regularize side-chain chi angles against supplied rotamer templates with periodic angular differences.'

    def __init__(self, sigma_degrees=15.0):
        'Initialize the Gaussian angular kernel with sigma_degrees in degrees.'
        super().__init__()
        self.sigma_degrees = sigma_degrees
        self.sigma_rad = sigma_degrees * np.pi / 180.0

        self._build_rotamer_tensors()

    def _build_rotamer_tensors(self):
        'Build a residue-indexed tensor of rotamers and chi angles, with NaN marking unavailable angles.'

        ROTAMER_LIBRARY = _load_rotamer_library()
        max_rotamers = max(len(v) for v in ROTAMER_LIBRARY.values())
        max_chi = 4

        rotamers = torch.full((20, max_rotamers, max_chi), float('nan'))

        for i, aa_1letter in enumerate(AA20):
            aa_3letter = AA_1TO3.get(aa_1letter, 'ALA')
            aa_rotamers = ROTAMER_LIBRARY.get(aa_3letter, [])

            for j, rotamer in enumerate(aa_rotamers):
                for k, chi_val in enumerate(rotamer):
                    
                    rotamers[i, j, k] = chi_val * np.pi / 180.0

        self.register_buffer('rotamers', rotamers)

    def compute_rotamer_loss(self, chi_pred, S):
        'Compute periodic rotamer regularization for chi_pred shaped (batch, residues, 4) and residue indices S shaped (batch, residues).'
        batch_size, num_residues = S.shape
        device = chi_pred.device

        # [batch, num_residues, max_rotamers, 4]
        S_flat = S.view(-1)  # [batch * num_residues]
        rotamers_expanded = self.rotamers[S_flat].view(batch_size, num_residues, -1, 4)

        # [batch, num_residues, 1, 4] - [batch, num_residues, max_rotamers, 4]
        chi_pred_expanded = chi_pred.unsqueeze(2)

        diff = torch.abs(chi_pred_expanded - rotamers_expanded)
        diff = torch.min(diff, 2 * np.pi - diff)

        # exp(-diff^2 / (2*sigma^2))
        similarity = torch.exp(-(diff ** 2) / (2 * self.sigma_rad ** 2))

        # [batch, num_residues, max_rotamers, 4] -> [batch, num_residues, 4]
        
        valid_mask = ~torch.isnan(rotamers_expanded)
        similarity = torch.where(valid_mask, similarity, torch.zeros_like(similarity))

        max_similarity, _ = similarity.max(dim=2)  # [batch, num_residues, 4]

        loss = 1.0 - max_similarity

        valid_chi_mask = max_similarity > 0  

        if valid_chi_mask.sum() > 0:
            loss = (loss * valid_chi_mask.float()).sum() / valid_chi_mask.sum()
        else:
            loss = torch.tensor(0.0, device=device)

        return loss

    @torch.no_grad()
    def get_nearest_rotamer(self, chi_pred, S):
        'Return nearest supplied chi-angle templates for chi_pred shaped (batch, residues, 4).'
        batch_size, num_residues = S.shape

        S_flat = S.view(-1)
        rotamers_expanded = self.rotamers[S_flat].view(batch_size, num_residues, -1, 4)

        chi_pred_expanded = chi_pred.unsqueeze(2)
        diff = torch.abs(chi_pred_expanded - rotamers_expanded)
        diff = torch.min(diff, 2 * np.pi - diff)

        total_diff = diff.sum(dim=-1)  # [batch, num_residues, max_rotamers]

        total_diff = torch.where(
            torch.isnan(total_diff),
            torch.full_like(total_diff, float('inf')),
            total_diff
        )

        _, nearest_idx = total_diff.min(dim=-1)  # [batch, num_residues]

        nearest_idx_expanded = nearest_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, 4)
        chi_nearest = torch.gather(rotamers_expanded, 2, nearest_idx_expanded).squeeze(2)

        chi_nearest = torch.where(
            torch.isnan(chi_nearest),
            chi_pred,
            chi_nearest
        )

        return chi_nearest

def _load_rotamer_library():
    """Read author-supplied rotamer templates without bundling a data table."""
    import json
    import os
    from pathlib import Path

    configured = os.environ.get("HIGHTOPOFLOW_ROTAMER_JSON")
    if not configured:
        raise FileNotFoundError(
            "Rotamer templates are excluded pending data-permission review. "
            "Set HIGHTOPOFLOW_ROTAMER_JSON to an authorized JSON mapping."
        )
    with Path(configured).open(encoding="utf-8") as stream:
        library = json.load(stream)
    if not isinstance(library, dict) or not library:
        raise ValueError("Rotamer JSON must contain a non-empty residue-to-angle mapping.")
    return library

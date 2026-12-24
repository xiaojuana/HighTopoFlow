# -*- coding:utf-8 -*-
'\n\nInherited numerical implementation with externally configurable options.'
import torch
import torch.nn as nn

def compute_rigid_from_3_points(p_N, p_CA, p_C, epsilon=1e-8):
    'Build local backbone frames from N, CA and C. The origin is CA, the x axis points toward C, and the z axis is normal to the N-CA-C plane.'
    
    translations = p_CA  # (N, 3)

    v1 = p_C - p_CA
    v1 = v1 / (torch.norm(v1, dim=-1, keepdim=True) + epsilon)

    v2 = p_N - p_CA

    v3 = torch.cross(v1, v2, dim=-1)
    v3 = v3 / (torch.norm(v3, dim=-1, keepdim=True) + epsilon)

    v2 = torch.cross(v3, v1, dim=-1)
    v2 = v2 / (torch.norm(v2, dim=-1, keepdim=True) + epsilon)

    rotations = torch.stack([v1, v2, v3], dim=-1)  # (N, 3, 3)

    return rotations, translations

def apply_inverse_transform(points, rotations, translations):
    'Transform points into a local frame using R transpose times (x - t).'
    N = rotations.shape[0]
    M = points.shape[0]

    points_expanded = points.unsqueeze(0).expand(N, -1, -1)

    # translations: (N, 3) -> (N, 1, 3)
    translated = points_expanded - translations.unsqueeze(1)

    # rotations^T: (N, 3, 3), translated: (N, M, 3)
    local_points = torch.einsum('nij,nmj->nmi', rotations.transpose(-1, -2), translated)

    return local_points

def compute_fape(
    pred_positions,
    target_positions,
    pred_rotations,
    pred_translations,
    target_rotations,
    target_translations,
    mask=None,
    pair_mask=None,
    l1_clamp_distance=10.0,
    epsilon=1e-4,
    reduction='mean'
):
    'Compute frame-aligned point error across predicted and target frames, optionally clamped and masked.'
    N = pred_positions.shape[0]

    pred_local = apply_inverse_transform(
        pred_positions, pred_rotations, pred_translations
    )  # (N, N, 3)

    target_local = apply_inverse_transform(
        target_positions, target_rotations, target_translations
    )  # (N, N, 3)

    error = torch.sqrt(
        torch.sum((pred_local - target_local) ** 2, dim=-1) + epsilon
    )  # (N, N)

    if l1_clamp_distance is not None:
        error = torch.clamp(error, max=l1_clamp_distance)

    if mask is not None:
        if pair_mask is None:
            
            pair_mask = mask.unsqueeze(0).float() * mask.unsqueeze(1).float()  # (N, N)
    else:
        pair_mask = torch.ones(N, N, device=pred_positions.device)

    if reduction == 'none':
        return error * pair_mask
    elif reduction == 'sum':
        return (error * pair_mask).sum()
    else:  # mean
        return (error * pair_mask).sum() / (pair_mask.sum() + epsilon)

def backbone_fape_loss(
    pred_X,
    target_X,
    mask,
    atom_mask=None,
    l1_clamp_distance=10.0,
    epsilon=1e-4
):
    'Compute backbone frame-aligned error. Coordinates have shape (N, channels, 3); the first channels represent N, CA and C.'
    
    pred_N = pred_X[:, 0, :]   # (N, 3)
    pred_CA = pred_X[:, 1, :]  # (N, 3)
    pred_C = pred_X[:, 2, :]   # (N, 3)

    target_N = target_X[:, 0, :]
    target_CA = target_X[:, 1, :]
    target_C = target_X[:, 2, :]

    pred_rots, pred_trans = compute_rigid_from_3_points(pred_N, pred_CA, pred_C, epsilon)
    target_rots, target_trans = compute_rigid_from_3_points(target_N, target_CA, target_C, epsilon)

    fape = compute_fape(
        pred_positions=pred_CA,
        target_positions=target_CA,
        pred_rotations=pred_rots,
        pred_translations=pred_trans,
        target_rotations=target_rots,
        target_translations=target_trans,
        mask=mask,
        l1_clamp_distance=l1_clamp_distance,
        epsilon=epsilon
    )

    return fape

def sidechain_fape_loss(
    pred_X,
    target_X,
    mask,
    atom_mask,
    l1_clamp_distance=10.0,
    epsilon=1e-4
):
    'Compute side-chain frame-aligned error in backbone-defined local frames with atom masks.'
    N, n_channel, _ = pred_X.shape

    pred_N = pred_X[:, 0, :]
    pred_CA = pred_X[:, 1, :]
    pred_C = pred_X[:, 2, :]

    target_N = target_X[:, 0, :]
    target_CA = target_X[:, 1, :]
    target_C = target_X[:, 2, :]

    pred_rots, pred_trans = compute_rigid_from_3_points(pred_N, pred_CA, pred_C, epsilon)
    target_rots, target_trans = compute_rigid_from_3_points(target_N, target_CA, target_C, epsilon)

    total_fape = 0.0
    total_count = 0

    for atom_idx in range(4, n_channel):
        
        atom_valid = atom_mask[:, atom_idx] & mask
        if atom_valid.sum() == 0:
            continue

        pred_atom = pred_X[:, atom_idx, :]   # (N, 3)
        target_atom = target_X[:, atom_idx, :]

        pred_local = apply_inverse_transform(pred_atom, pred_rots, pred_trans)  # (N, N, 3)
        target_local = apply_inverse_transform(target_atom, target_rots, target_trans)

        pred_local_diag = pred_local.diagonal(dim1=0, dim2=1).T  # (N, 3)
        target_local_diag = target_local.diagonal(dim1=0, dim2=1).T

        error = torch.sqrt(
            torch.sum((pred_local_diag - target_local_diag) ** 2, dim=-1) + epsilon
        )  # (N,)

        if l1_clamp_distance is not None:
            error = torch.clamp(error, max=l1_clamp_distance)

        total_fape += (error * atom_valid.float()).sum()
        total_count += atom_valid.sum()

    if total_count > 0:
        return total_fape / total_count
    else:
        return torch.tensor(0.0, device=pred_X.device)

def full_fape_loss(
    pred_X,
    target_X,
    mask,
    atom_mask,
    backbone_weight=1.0,
    sidechain_weight=0.5,
    l1_clamp_distance=10.0,
    epsilon=1e-4
):
    'Combine backbone and side-chain frame-aligned errors using the configured weights.'
    
    bb_fape = backbone_fape_loss(
        pred_X, target_X, mask, atom_mask,
        l1_clamp_distance, epsilon
    )

    sc_fape = sidechain_fape_loss(
        pred_X, target_X, mask, atom_mask,
        l1_clamp_distance, epsilon
    )

    total_fape = backbone_weight * bb_fape + sidechain_weight * sc_fape

    return {
        'fape': total_fape,
        'fape_backbone': bb_fape,
        'fape_sidechain': sc_fape
    }

class FAPELoss(nn.Module):
    'Module interface for backbone and side-chain frame-aligned point error.'

    def __init__(
        self,
        backbone_weight=1.0,
        sidechain_weight=0.5,
        l1_clamp_distance=10.0,
        epsilon=1e-4
    ):
        super().__init__()
        self.backbone_weight = backbone_weight
        self.sidechain_weight = sidechain_weight
        self.l1_clamp_distance = l1_clamp_distance
        self.epsilon = epsilon

    def forward(self, pred_X, target_X, mask, atom_mask):
        'Compute masked frame-aligned error for predicted and target (N, channels, 3) coordinates.'
        return full_fape_loss(
            pred_X, target_X, mask, atom_mask,
            self.backbone_weight,
            self.sidechain_weight,
            self.l1_clamp_distance,
            self.epsilon
        )

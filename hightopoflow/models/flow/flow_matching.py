# -*- coding:utf-8 -*-
"""
Flow Matching Network with Enhanced Edge Embedder

Key improvements over base FlowMatching:
1. Multi-scale distance RBF (short-range + long-range)
2. Sequence distance embedding
3. Relative direction features
4. Better edge type encoding
5. Auxiliary losses (backbone atom + torsion angle)

Based on PepFlow's edge feature design.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import functools
import math
from tqdm.auto import tqdm

from torch_scatter import scatter_mean
from hightopoflow.utils.nn_utils import variadic_meshgrid

from hightopoflow.models.dyMEAN.modules.am_egnn import AMEGNN
from hightopoflow.models.dyMEAN.modules.radial_basis import RadialBasis
from hightopoflow.models.flow.enhanced_embedder import EnhancedEdgeEmbedder

# ============================================================================
# Auxiliary Loss Functions
# ============================================================================

def compute_backbone_atom_loss(v_X_pred, u_X, mask_generate, atom_mask):
    """
    Compute auxiliary loss on backbone atoms (N, CA, C, O).

    Backbone atoms (indices 0-3) are more important for structure quality.
    This provides additional supervision signal.

    Args:
        v_X_pred: (N, 14, 3) predicted velocity
        u_X: (N, 14, 3) target velocity
        mask_generate: (N,) mask for generated residues
        atom_mask: (N, 14) valid atom mask

    Returns:
        bb_loss: scalar backbone atom loss
    """
    # Backbone atom indices: N=0, CA=1, C=2, O=3
    bb_atom_mask = torch.zeros_like(atom_mask)
    bb_atom_mask[:, :4] = atom_mask[:, :4]  # Only backbone atoms

    # Combine with generation mask
    loss_mask = mask_generate[:, None] & bb_atom_mask

    if loss_mask.sum() == 0:
        return torch.tensor(0.0, device=v_X_pred.device)

    # MSE loss on backbone atoms
    loss = F.mse_loss(v_X_pred[loss_mask], u_X[loss_mask], reduction='none').sum(dim=-1)
    loss = loss.sum() / (loss_mask.sum().float() + 1e-8)

    return loss

def compute_torsion_angles(X, atom_mask):
    """
    Compute backbone torsion angles (phi, psi) from coordinates.

    phi: C(i-1) - N(i) - CA(i) - C(i)
    psi: N(i) - CA(i) - C(i) - N(i+1)

    Args:
        X: (N, 14, 3) atom coordinates
        atom_mask: (N, 14) valid atom mask

    Returns:
        phi: (N,) phi angles (radians)
        psi: (N,) psi angles (radians)
        valid_phi: (N,) valid mask for phi
        valid_psi: (N,) valid mask for psi
    """
    N_pos = X[:, 0]   # N atom
    CA_pos = X[:, 1]  # CA atom
    C_pos = X[:, 2]   # C atom

    # Check valid backbone atoms
    bb_valid = atom_mask[:, 0] & atom_mask[:, 1] & atom_mask[:, 2]

    # Initialize outputs
    phi = torch.zeros(X.shape[0], device=X.device)
    psi = torch.zeros(X.shape[0], device=X.device)
    valid_phi = torch.zeros(X.shape[0], dtype=torch.bool, device=X.device)
    valid_psi = torch.zeros(X.shape[0], dtype=torch.bool, device=X.device)

    # Compute phi: C(i-1) - N(i) - CA(i) - C(i)
    # Need C from previous residue (shifted by 1)
    C_prev = torch.roll(C_pos, 1, dims=0)
    valid_phi[1:] = bb_valid[1:] & bb_valid[:-1]  # Need both current and previous valid
    valid_phi[0] = False  # First residue has no phi

    if valid_phi.any():
        phi_angles = _compute_dihedral(C_prev, N_pos, CA_pos, C_pos)
        phi = torch.where(valid_phi, phi_angles, phi)

    # Compute psi: N(i) - CA(i) - C(i) - N(i+1)
    # Need N from next residue (shifted by -1)
    N_next = torch.roll(N_pos, -1, dims=0)
    valid_psi[:-1] = bb_valid[:-1] & bb_valid[1:]  # Need both current and next valid
    valid_psi[-1] = False  # Last residue has no psi

    if valid_psi.any():
        psi_angles = _compute_dihedral(N_pos, CA_pos, C_pos, N_next)
        psi = torch.where(valid_psi, psi_angles, psi)

    return phi, psi, valid_phi, valid_psi

def _compute_dihedral(p0, p1, p2, p3):
    """
    Compute dihedral angle between four points.

    Args:
        p0, p1, p2, p3: (N, 3) coordinates of four atoms

    Returns:
        angles: (N,) dihedral angles in radians
    """
    # Vectors along the bonds
    b0 = p1 - p0
    b1 = p2 - p1
    b2 = p3 - p2

    # Normalize b1
    b1_norm = b1 / (torch.norm(b1, dim=-1, keepdim=True) + 1e-8)

    # Compute normal vectors to planes
    n0 = torch.cross(b0, b1, dim=-1)
    n1 = torch.cross(b1, b2, dim=-1)

    # Normalize normals
    n0 = n0 / (torch.norm(n0, dim=-1, keepdim=True) + 1e-8)
    n1 = n1 / (torch.norm(n1, dim=-1, keepdim=True) + 1e-8)

    # Compute dihedral angle
    cos_angle = (n0 * n1).sum(dim=-1).clamp(-1, 1)

    # Determine sign using b1 as reference
    m0 = torch.cross(n0, b1_norm, dim=-1)
    sin_angle = (m0 * n1).sum(dim=-1)

    angles = torch.atan2(sin_angle, cos_angle)

    return angles

def compute_torsion_loss(v_X_pred, u_X, X_t, mask_generate, atom_mask, batch_ids):
    """
    Compute auxiliary loss on torsion angles.

    Instead of directly computing torsion angles (which requires multi-residue),
    we use a proxy: the consistency of predicted velocities for backbone atoms
    that should maintain proper geometry.

    Args:
        v_X_pred: (N, 14, 3) predicted velocity
        u_X: (N, 14, 3) target velocity
        X_t: (N, 14, 3) current coordinates
        mask_generate: (N,) mask for generated residues
        atom_mask: (N, 14) valid atom mask
        batch_ids: (N,) batch indices

    Returns:
        torsion_loss: scalar torsion consistency loss
    """
    # Compute predicted and target positions
    X_pred = X_t + v_X_pred
    X_target = X_t + u_X

    # Compute torsion angles for both
    phi_pred, psi_pred, valid_phi, valid_psi = compute_torsion_angles(X_pred, atom_mask)
    phi_target, psi_target, _, _ = compute_torsion_angles(X_target, atom_mask)

    # Compute loss only for valid angles in generated region
    phi_mask = valid_phi & mask_generate
    psi_mask = valid_psi & mask_generate

    loss = 0.0
    count = 0

    if phi_mask.any():
        # Angular difference (handle periodicity)
        phi_diff = torch.abs(phi_pred[phi_mask] - phi_target[phi_mask])
        phi_diff = torch.min(phi_diff, 2 * math.pi - phi_diff)
        loss = loss + phi_diff.mean()
        count += 1

    if psi_mask.any():
        psi_diff = torch.abs(psi_pred[psi_mask] - psi_target[psi_mask])
        psi_diff = torch.min(psi_diff, 2 * math.pi - psi_diff)
        loss = loss + psi_diff.mean()
        count += 1

    if count > 0:
        loss = loss / count
    else:
        loss = torch.tensor(0.0, device=v_X_pred.device)

    return loss

def low_trianguler_inv(L):
    """Compute inverse of lower triangular matrix"""
    L_inv = torch.linalg.solve_triangular(
        L, torch.eye(3).unsqueeze(0).expand_as(L).to(L.device), upper=False
    )
    return L_inv

class VelocityNetwork(nn.Module):
    """
    Velocity network with enhanced edge embedder.

    Changes from VelocityNet:
    1. Uses EnhancedEdgeEmbedder for rich edge features
    2. Supports position_ids for sequence distance computation
    """

    def __init__(
            self,
            input_size,
            hidden_size,
            n_channel,
            n_layers=3,
            n_rbf=0,
            cutoff=1.0,
            dropout=0.1,
            additional_pos_embed=True,
            # Enhanced edge embedder parameters
            num_rbf_short=16,
            num_rbf_long=16,
            cutoff_short=8.0,
            cutoff_long=20.0,
            max_seq_dist=32,
            use_direction=True,
    ):
        super().__init__()

        atom_embed_size = hidden_size // 4
        edge_embed_size = hidden_size  # Enhanced edge features
        pos_embed_size = input_size
        enc_input_size = input_size + 3 + (pos_embed_size if additional_pos_embed else 0)

        # Enhanced edge embedder
        self.edge_embedder = EnhancedEdgeEmbedder(
            hidden_size=hidden_size,
            num_rbf_short=num_rbf_short,
            num_rbf_long=num_rbf_long,
            cutoff_short=cutoff_short,
            cutoff_long=cutoff_long,
            max_seq_dist=max_seq_dist,
            use_direction=use_direction,
            dropout=dropout,
        )

        # AMEGNN encoder
        self.encoder = AMEGNN(
            enc_input_size, hidden_size, hidden_size, n_channel,
            channel_nf=atom_embed_size, radial_nf=hidden_size,
            in_edge_nf=edge_embed_size, n_layers=n_layers, residual=True,
            dropout=dropout, dense=False, n_rbf=n_rbf, cutoff=cutoff
        )

        self.hidden2input = nn.Linear(hidden_size, input_size)

    def forward(
            self, H_t, X_t, position_embedding, ctx_edges, inter_edges,
            atom_embeddings, atom_weights, mask_generate, t,
            position_ids=None, atom_mask=None,
            ctx_edge_attr=None, inter_edge_attr=None):
        """
        Predict velocity field v_t for flow matching.

        Args:
            H_t: (N, hidden_size) - latent features at time t
            X_t: (N, 14, 3) - coordinates at time t
            position_embedding: (N, hidden_size) - position embeddings
            ctx_edges: context edges [2, E_ctx]
            inter_edges: interface edges [2, E_inter]
            atom_embeddings: atom embeddings
            atom_weights: atom weights (mask)
            mask_generate: (N) - mask for generated residues
            t: (N) - time variable in [0, 1]
            position_ids: (N) - residue position IDs for sequence distance
            atom_mask: (N, 14) - valid atom mask
            ctx_edge_attr: (deprecated) context edge attributes
            inter_edge_attr: (deprecated) interface edge attributes

        Returns:
            v_H: (N, hidden_size) - velocity for latent features
            v_X: (N, 14, 3) - velocity for coordinates
        """
        # Embed time with sinusoidal encoding
        t_embed = torch.stack([t, torch.sin(2 * torch.pi * t), torch.cos(2 * torch.pi * t)], dim=-1)

        # Construct input features
        if position_embedding is None:
            in_feat = torch.cat([H_t, t_embed], dim=-1)
        else:
            in_feat = torch.cat([H_t, t_embed, position_embedding], dim=-1)

        # Combine edges
        edges = torch.cat([ctx_edges, inter_edges], dim=-1)

        # Compute enhanced edge features
        if position_ids is None:
            # Fallback: create dummy position_ids
            position_ids = torch.arange(H_t.shape[0], device=H_t.device)

        edge_attr = self.edge_embedder(
            X_t, edges, position_ids, mask_generate, atom_mask
        )

        # Forward pass through equivariant network
        next_H, next_X = self.encoder(
            in_feat, X_t, edges, ctx_edge_attr=edge_attr,
            channel_attr=atom_embeddings, channel_weights=atom_weights
        )

        # Compute velocities
        v_X = next_X - X_t
        v_X = torch.where(mask_generate[:, None, None].expand_as(v_X), v_X, torch.zeros_like(v_X))

        next_H = self.hidden2input(next_H)
        v_H = next_H - H_t
        v_H = torch.where(mask_generate[:, None].expand_as(v_H), v_H, torch.zeros_like(v_H))

        return v_H, v_X

class FlowMatching(nn.Module):
    """
    Conditional Flow Matching with enhanced edge embedder.

    Supports auxiliary losses:
    - Backbone atom loss: Additional supervision on N, CA, C, O atoms
    - Torsion angle loss: Consistency loss on phi/psi angles
    """

    def __init__(
            self,
            latent_size,
            hidden_size,
            n_channel,
            n_layers=3,
            dropout=0.1,
            n_rbf=0,
            cutoff=1.0,
            std=10.0,
            additional_pos_embed=True,
            sigma=0.0,
            sampler='euler',
            rectify_prob=0.0,
            rectify_steps=10,
            # Enhanced edge embedder parameters
            num_rbf_short=16,
            num_rbf_long=16,
            cutoff_short=8.0,
            cutoff_long=20.0,
            max_seq_dist=32,
            use_direction=True,
            # Auxiliary loss parameters
            use_auxiliary_loss=False,
            bb_atom_loss_weight=0.5,
            torsion_loss_weight=0.3,
    ):
        super().__init__()

        self.velocity_net = VelocityNetwork(
            latent_size, hidden_size, n_channel, n_layers=n_layers,
            n_rbf=n_rbf, cutoff=cutoff, dropout=dropout,
            additional_pos_embed=additional_pos_embed,
            num_rbf_short=num_rbf_short,
            num_rbf_long=num_rbf_long,
            cutoff_short=cutoff_short,
            cutoff_long=cutoff_long,
            max_seq_dist=max_seq_dist,
            use_direction=use_direction,
        )

        self.sigma = sigma
        self.sampler = sampler.lower()
        self.rectify_prob = rectify_prob
        self.rectify_steps = rectify_steps
        self.register_buffer('std', torch.tensor(std, dtype=torch.float))

        # Auxiliary loss settings
        self.use_auxiliary_loss = use_auxiliary_loss
        self.bb_atom_loss_weight = bb_atom_loss_weight
        self.torsion_loss_weight = torsion_loss_weight

        pass  # Constructor or sampling debug output removed.
        pass  # Constructor or sampling debug output removed.
        pass  # Constructor or sampling debug output removed.
        pass  # Constructor or sampling debug output removed.
        pass  # Constructor or sampling debug output removed.
        pass  # Constructor or sampling debug output removed.
        pass  # Constructor or sampling debug output removed.
        pass  # Constructor or sampling debug output removed.
        if use_auxiliary_loss:
            pass  # Constructor or sampling debug output removed.
            pass  # Constructor or sampling debug output removed.

    def _normalize_position(self, X, batch_ids, mask_generate, atom_mask, L=None):
        """Normalize positions to standard space"""
        ctx_mask = (~mask_generate[:, None].expand_as(atom_mask)) & atom_mask
        ctx_mask[:, 0] = 0
        ctx_mask[:, 2:] = 0
        centers = scatter_mean(X[ctx_mask], batch_ids[:, None].expand_as(ctx_mask)[ctx_mask], dim=0)
        centers = centers[batch_ids].unsqueeze(1)

        if L is None:
            X = (X - centers) / self.std
        else:
            with torch.no_grad():
                L_inv = low_trianguler_inv(L)
            X = X - centers
            X = torch.matmul(L_inv[batch_ids][..., None, :, :], X.unsqueeze(-1)).squeeze(-1)
        return X, centers

    def _unnormalize_position(self, X_norm, centers, batch_ids, L=None):
        """Unnormalize positions from standard space"""
        if L is None:
            X = X_norm * self.std + centers
        else:
            X = torch.matmul(L[batch_ids][..., None, :, :], X_norm.unsqueeze(-1)).squeeze(-1) + centers
        return X

    @torch.no_grad()
    def _get_batch_ids(self, mask_generate, lengths):
        """Get batch IDs from lengths"""
        batch_ids = torch.zeros_like(mask_generate).long()
        batch_ids[torch.cumsum(lengths, dim=0)[:-1]] = 1
        batch_ids.cumsum_(dim=0)
        return batch_ids

    @torch.no_grad()
    def _get_edges(self, mask_generate, batch_ids, lengths):
        """Get context and interface edges"""
        row, col = variadic_meshgrid(
            input1=torch.arange(batch_ids.shape[0], device=batch_ids.device),
            size1=lengths,
            input2=torch.arange(batch_ids.shape[0], device=batch_ids.device),
            size2=lengths,
        )

        is_ctx = mask_generate[row] == mask_generate[col]
        is_inter = ~is_ctx
        ctx_edges = torch.stack([row[is_ctx], col[is_ctx]], dim=0)
        inter_edges = torch.stack([row[is_inter], col[is_inter]], dim=0)
        return ctx_edges, inter_edges

    def sample_conditional_flow(self, x0, x1, mask_generate, batch_ids, sigma=None):
        """Sample from conditional probability path p_t(x|x0, x1)."""
        if sigma is None:
            sigma = self.sigma

        batch_size = batch_ids.max() + 1
        t = torch.rand(batch_size, device=x0.device)
        t = t[batch_ids]

        t_expanded_h = t[:, None]
        t_expanded_x = t[:, None, None]

        if x0.dim() == 2:
            t_exp = t_expanded_h
        else:
            t_exp = t_expanded_x

        x_t = (1 - t_exp) * x0 + t_exp * x1

        if sigma > 0:
            noise = torch.randn_like(x_t)
            x_t = x_t + sigma * noise

        u_t = x1 - x0

        return x_t, t, u_t

    def forward(self, H_0, X_0, position_embedding, mask_generate, lengths,
                atom_embeddings, atom_mask, L=None, sample_structure=True, sample_sequence=True,
                position_ids=None):
        """Training forward pass for flow matching."""
        batch_ids = self._get_batch_ids(mask_generate, lengths)
        X_0, centers = self._normalize_position(X_0, batch_ids, mask_generate, atom_mask, L)

        # Initialize prior
        H_prior = H_0.clone()
        if sample_sequence:
            H_prior[mask_generate] = torch.randn_like(H_prior[mask_generate])
            H_prior = torch.clamp(H_prior, -10.0, 10.0)

        X_prior = X_0.clone()
        if sample_structure:
            X_noise = torch.randn_like(X_prior)
            X_noise = torch.clamp(X_noise, -5.0, 5.0)
            mask_3d = mask_generate[:, None, None] & atom_mask[:, :, None]
            X_prior = torch.where(mask_3d, X_noise, X_prior)

        # Rectified Flow
        use_reflow = self.rectify_prob > 0 and self.training and torch.rand(1).item() < self.rectify_prob

        if use_reflow:
            ctx_edges_tmp, inter_edges_tmp = self._get_edges(mask_generate, batch_ids, lengths)
            with torch.no_grad():
                H_reflow, X_reflow = self._sample_for_reflow(
                    H_prior, X_prior, position_embedding, mask_generate, lengths,
                    atom_embeddings, atom_mask, batch_ids, ctx_edges_tmp, inter_edges_tmp, centers, L,
                    position_ids=position_ids,
                    sample_structure=sample_structure, sample_sequence=sample_sequence
                )
            if sample_sequence:
                H_0 = H_reflow
            if sample_structure:
                X_0 = X_reflow

        # Sample from conditional flow
        if sample_structure:
            X_t, t_x, u_X = self.sample_conditional_flow(X_prior, X_0, mask_generate, batch_ids)
        else:
            X_t, u_X = X_0, torch.zeros_like(X_0)
            t_x = torch.zeros(batch_ids.max() + 1, device=X_0.device)[batch_ids]

        if sample_sequence:
            H_t, t_h, u_H = self.sample_conditional_flow(H_prior, H_0, mask_generate, batch_ids)
        else:
            H_t, u_H = H_0, torch.zeros_like(H_0)
            t_h = torch.zeros(batch_ids.max() + 1, device=H_0.device)[batch_ids]

        t = (t_x + t_h) / 2 if (sample_structure and sample_sequence) else (t_x if sample_structure else t_h)

        # Get edges
        ctx_edges, inter_edges = self._get_edges(mask_generate, batch_ids, lengths)

        # Predict velocity using enhanced network
        v_H_pred, v_X_pred = self.velocity_net(
            H_t, X_t, position_embedding, ctx_edges, inter_edges,
            atom_embeddings, atom_mask.float(), mask_generate, t,
            position_ids=position_ids, atom_mask=atom_mask
        )

        loss_dict = {}

        # Structure loss
        if sample_structure:
            mask_loss = mask_generate[:, None] & atom_mask
            loss_X = F.mse_loss(v_X_pred[mask_loss], u_X[mask_loss], reduction='none').sum(dim=-1)
            loss_X = loss_X.sum() / (mask_loss.sum().float() + 1e-8)
            loss_dict['X'] = loss_X

            # Auxiliary losses (only when training structure)
            if self.use_auxiliary_loss and self.training:
                # Backbone atom auxiliary loss
                bb_loss = compute_backbone_atom_loss(v_X_pred, u_X, mask_generate, atom_mask)
                loss_dict['bb_atom'] = bb_loss

                # Torsion angle consistency loss
                torsion_loss = compute_torsion_loss(
                    v_X_pred, u_X, X_t, mask_generate, atom_mask, batch_ids
                )
                loss_dict['torsion'] = torsion_loss

                # Add auxiliary losses to main structure loss
                loss_dict['X'] = loss_dict['X'] + \
                                 self.bb_atom_loss_weight * bb_loss + \
                                 self.torsion_loss_weight * torsion_loss
        else:
            loss_dict['X'] = 0

        # Sequence loss
        if sample_sequence:
            loss_H = F.mse_loss(v_H_pred[mask_generate], u_H[mask_generate], reduction='none').sum(dim=-1)
            loss_H = loss_H.sum() / (mask_generate.sum().float() + 1e-8)
            loss_dict['H'] = loss_H
        else:
            loss_dict['H'] = 0

        return loss_dict

    @torch.no_grad()
    def _sample_for_reflow(self, H_prior, X_prior, position_embedding, mask_generate, lengths,
                           atom_embeddings, atom_mask, batch_ids, ctx_edges, inter_edges, centers, L=None,
                           position_ids=None, sample_structure=True, sample_sequence=True):
        """Fast sampling for rectified flow training."""
        H_t = H_prior.clone()
        X_t = X_prior.clone()

        num_steps = self.rectify_steps
        dt = 1.0 / num_steps

        for step in range(num_steps):
            t = step / num_steps
            t_tensor = torch.full([X_t.shape[0]], fill_value=t, dtype=torch.float, device=X_t.device)

            v_H, v_X = self.velocity_net(
                H_t, X_t, position_embedding, ctx_edges, inter_edges,
                atom_embeddings, atom_mask.float(), mask_generate, t_tensor,
                position_ids=position_ids, atom_mask=atom_mask
            )

            if sample_sequence:
                H_t = H_t + dt * v_H
            if sample_structure:
                X_t = X_t + dt * v_X

            if sample_sequence:
                H_t = torch.clamp(H_t, -10.0, 10.0)
            if sample_structure:
                X_t = torch.clamp(X_t, -10.0, 10.0)
                X_t = torch.where(atom_mask[:, :, None], X_t, X_prior)

        return H_t, X_t

    @torch.no_grad()
    def sample(self, H, X, position_embedding, mask_generate, lengths, atom_embeddings, atom_mask,
               L=None, sample_structure=True, sample_sequence=True, pbar=False,
               energy_func=None, energy_lambda=0.01, num_steps=100, position_ids=None):
        """Generate samples using learned flow."""
        batch_ids = self._get_batch_ids(mask_generate, lengths)
        X, centers = self._normalize_position(X, batch_ids, mask_generate, atom_mask, L)

        if sample_structure:
            X_rand = torch.randn_like(X)
            mask_3d = mask_generate[:, None, None] & atom_mask[:, :, None]
            X_t = torch.where(mask_3d, X_rand, X)
        else:
            X_t = X

        if sample_sequence:
            H_rand = torch.randn_like(H)
            H_t = torch.where(mask_generate[:, None].expand_as(H), H_rand, H)
        else:
            H_t = H

        traj = {}
        dt = 1.0 / num_steps

        if pbar:
            pbar_func = functools.partial(tqdm, total=num_steps, desc='Sampling')
        else:
            pbar_func = lambda x: x

        ctx_edges, inter_edges = self._get_edges(mask_generate, batch_ids, lengths)

        for step in pbar_func(range(num_steps)):
            t = step / num_steps
            t_tensor = torch.full([X_t.shape[0]], fill_value=t, dtype=torch.float, device=X_t.device)

            if getattr(self, "round_sampling", False):
                X_t, H_t = torch.round(X_t, decimals=4), torch.round(H_t, decimals=4)

            v_H, v_X = self.velocity_net(
                H_t, X_t, position_embedding, ctx_edges, inter_edges,
                atom_embeddings, atom_mask.float(), mask_generate, t_tensor,
                position_ids=position_ids, atom_mask=atom_mask
            )

            # Energy guidance
            if energy_func is not None:
                adaptive_lambda = energy_lambda * (t ** 2)
                with torch.enable_grad():
                    cur_X_state = X_t.clone().double()
                    cur_X_state.requires_grad = True
                    energy = energy_func(
                        X=self._unnormalize_position(cur_X_state, centers.double(), batch_ids,
                                                     L.double() if L is not None else None),
                        mask_generate=mask_generate, batch_ids=batch_ids
                    )
                    energy_grad = torch.autograd.grad([energy], [cur_X_state],
                                                      create_graph=False, retain_graph=False)[0].float()
                energy_grad[~mask_generate] = 0
                v_X = v_X - adaptive_lambda * energy_grad

            # Integration
            if self.sampler == 'euler':
                if sample_sequence:
                    H_t = H_t + dt * v_H
                if sample_structure:
                    X_t = X_t + dt * v_X
            else:  # heun
                t_next = (step + 1) / num_steps
                t_tensor_next = torch.full([X_t.shape[0]], fill_value=t_next, dtype=torch.float, device=X_t.device)

                H_tmp = H_t + dt * v_H if sample_sequence else H_t
                X_tmp = X_t + dt * v_X if sample_structure else X_t

                v_H2, v_X2 = self.velocity_net(
                    H_tmp, X_tmp, position_embedding, ctx_edges, inter_edges,
                    atom_embeddings, atom_mask.float(), mask_generate, t_tensor_next,
                    position_ids=position_ids, atom_mask=atom_mask
                )

                if sample_sequence:
                    H_t = H_t + 0.5 * dt * (v_H + v_H2)
                if sample_structure:
                    X_t = X_t + 0.5 * dt * (v_X + v_X2)

            # Stability
            if sample_sequence:
                H_t = torch.clamp(H_t, -10.0, 10.0)
            if sample_structure:
                X_t = torch.clamp(X_t, -10.0, 10.0)
                X_t = torch.where(atom_mask[:, :, None], X_t, X)

        # Final state
        X_final = self._unnormalize_position(X_t, centers, batch_ids, L)
        H_final = H_t

        X_final = torch.clamp(X_final, -1000.0, 1000.0)
        H_final = torch.clamp(H_final, -100.0, 100.0)

        if torch.isnan(X_final).any():
            print(f"Warning: NaN detected in X_final, replacing with zeros")
            X_final = torch.nan_to_num(X_final, nan=0.0, posinf=1000.0, neginf=-1000.0)

        if torch.isnan(H_final).any():
            print(f"Warning: NaN detected in H_final, replacing with zeros")
            H_final = torch.nan_to_num(H_final, nan=0.0, posinf=100.0, neginf=-100.0)

        traj[0] = (X_final, H_final)

        return traj

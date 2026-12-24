# -*- coding:utf-8 -*-
"""
Prompt Flow Matching Network with Enhanced Edge Embedder and CFG Support

For training cyclic peptide conditions:
1. Stapled peptide (K-D/E bridge)
2. Head-to-tail peptide
3. Disulfide peptide (Cys-Cys)
4. Bicycle peptide (3-point crosslink)

Implements Classifier-Free Guidance (CFG) for conditional generation:
- Training: Random dropout of conditions (atom_gt, guidance_edges)
- Sampling: CFG formula: v = (1+w)*v_cond - w*v_uncond

Based on CP-Composer's PromptDPM architecture, adapted for Flow Matching.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import functools
import random
from tqdm.auto import tqdm

from hightopoflow.models.dyMEAN.modules.am_egnn import AMEGNN
from hightopoflow.models.dyMEAN.modules.radial_basis import RadialBasis
from hightopoflow.models.flow.enhanced_embedder import EnhancedEdgeEmbedder
from hightopoflow.models.flow.flow_matching import FlowMatching, VelocityNetwork
from hightopoflow.models.flow.energy_guidance_strategies import get_adaptive_lambda, compute_energy_gradient
from hightopoflow.models.flow.fape_loss import backbone_fape_loss, FAPELoss
from hightopoflow.models.flow.conditions import CONDITION_SCHEMA_VERSION, NUM_AA_TYPES, get_cfg_condition, sequence_to_condition_one_hot

class PromptVelocityNetEnhanced(nn.Module):
    """
    Velocity network with enhanced edge embedder, prompt conditioning, and CFG support.

    Supports:
    - Text prompt conditioning
    - Atom type conditioning (atom_gt one-hot)
    - Guidance edge conditioning (distance constraints)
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
            # Prompt parameters
            prompt_size=8,
            # CFG parameters
            use_atom_gt_embedding=True,
    ):
        super().__init__()

        atom_embed_size = hidden_size // 4
        edge_embed_size = hidden_size  # Enhanced edge features
        pos_embed_size = input_size

        self.prompt_size = prompt_size
        self.additional_pos_embed = additional_pos_embed  

        enc_input_size = input_size + 3 + prompt_size + (pos_embed_size if additional_pos_embed else 0) + NUM_AA_TYPES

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

        guidance_rbf_dim = edge_embed_size // 2
        self.guidance_dist_rbf = RadialBasis(guidance_rbf_dim, cutoff=20.0)

        self.guidance_edge_encoder = nn.Sequential(
            nn.Linear(1, hidden_size // 4),
            nn.SiLU(),
            nn.Linear(hidden_size // 4, edge_embed_size),  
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
            ctx_edge_attr=None, inter_edge_attr=None,
            prompt_embedding=None,
            # CFG inputs
            atom_gt=None,
            guidance_edges=None,
            guidance_edge_attr=None,
    ):
        """
        Predict velocity field v_t for flow matching with prompt and CFG conditioning.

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
            prompt_embedding: (N, prompt_size) - prompt embedding for conditioning
            atom_gt: (N, 20) - one-hot encoding for target amino acids (CFG)
            guidance_edges: (2, E_guide) - edges for distance constraints (CFG)
            guidance_edge_attr: (E_guide, 1) - target distances for guidance edges
        """
        # Embed time with sinusoidal encoding
        t_embed = torch.stack([t, torch.sin(2 * torch.pi * t), torch.cos(2 * torch.pi * t)], dim=-1)

        # Prepare prompt embedding
        if prompt_embedding is None:
            prompt_embedding = torch.zeros(H_t.shape[0], self.prompt_size, device=H_t.device)

        if atom_gt is None:
            atom_gt = torch.zeros(H_t.shape[0], NUM_AA_TYPES, device=H_t.device)

        if self.additional_pos_embed:
            
            if position_embedding is None:
                raise ValueError("additional_pos_embed=True but position_embedding is None")
            in_feat = torch.cat([H_t, t_embed, prompt_embedding, position_embedding, atom_gt], dim=-1)
        else:
            in_feat = torch.cat([H_t, t_embed, prompt_embedding, atom_gt], dim=-1)

        # Combine regular edges
        edges = torch.cat([ctx_edges, inter_edges], dim=-1)

        # Compute enhanced edge features
        if position_ids is None:
            position_ids = torch.arange(H_t.shape[0], device=H_t.device)

        edge_attr = self.edge_embedder(
            X_t, edges, position_ids, mask_generate, atom_mask
        )

        # Process guidance edges for AMEGNN's guidance_gcl (parallel mechanism)

        guidance_edge_attr_encoded = None
        if guidance_edges is not None and guidance_edges.shape[1] > 0:
            
            if hasattr(self, 'guidance_dist_rbf'):
                guidance_edge_attr_encoded = self.guidance_dist_rbf(guidance_edge_attr.view(-1))
                guidance_edge_attr_encoded = guidance_edge_attr_encoded.view(guidance_edges.shape[1], -1)
            elif hasattr(self, 'guidance_edge_encoder'):
                
                guidance_edge_feat = self.guidance_edge_encoder(guidance_edge_attr)
                
                expected_dim = guidance_edge_feat.shape[-1] // 2
                guidance_edge_attr_encoded = guidance_edge_feat[:, :expected_dim]

        # Forward pass through equivariant network
        
        next_H, next_X = self.encoder(
            in_feat, X_t, edges, ctx_edge_attr=edge_attr,
            channel_attr=atom_embeddings, channel_weights=atom_weights,
            guidance_edges=guidance_edges,
            guidance_edge_attr=guidance_edge_attr_encoded
        )

        # Compute velocities
        v_X = next_X - X_t
        v_X = torch.where(mask_generate[:, None, None].expand_as(v_X), v_X, torch.zeros_like(v_X))

        next_H = self.hidden2input(next_H)
        v_H = next_H - H_t
        v_H = torch.where(mask_generate[:, None].expand_as(v_H), v_H, torch.zeros_like(v_H))

        return v_H, v_X

class ConditionalFlowMatching(FlowMatching):
    """
    Prompt-conditioned Flow Matching with enhanced edge embedder and CFG support.

    Implements Classifier-Free Guidance (CFG):
    - Training: Random dropout of atom_gt and guidance_edges
    - Sampling: CFG formula v = (1+w)*v_cond - w*v_uncond

    Based on CP-Composer's PromptDPM training strategy.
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
            # FAPE loss parameters
            use_fape_loss=False,
            fape_loss_weight=0.5,
            fape_clamp_distance=10.0,
            # Prompt parameters
            prompt_size=8,
            text_prompt_size=768,  # Size of text prompt encoder output (e.g., BERT)
            guidance_dist_rbf=16,
            guidance_dist_cutoff=20.0,
            # CFG parameters
            cfg_dropout_prob=0.1,  # Probability of dropping condition during training
            use_atom_gt_embedding=True,  # Whether to use atom_gt embedding in network
            training_condition_type=None,
            mixed_topology_training=False,
    ):
        # Initialize parent class but we'll override velocity_net
        nn.Module.__init__(self)

        self.prompt_size = prompt_size
        self.text_prompt_size = text_prompt_size
        self.cfg_dropout_prob = cfg_dropout_prob
        self.training_condition_type = training_condition_type
        self.mixed_topology_training = mixed_topology_training
        self.condition_schema_version = CONDITION_SCHEMA_VERSION

        # Prompt velocity network with CFG support
        self.velocity_net = PromptVelocityNetEnhanced(
            latent_size, hidden_size, n_channel, n_layers=n_layers,
            n_rbf=n_rbf, cutoff=cutoff, dropout=dropout,
            additional_pos_embed=additional_pos_embed,
            num_rbf_short=num_rbf_short,
            num_rbf_long=num_rbf_long,
            cutoff_short=cutoff_short,
            cutoff_long=cutoff_long,
            max_seq_dist=max_seq_dist,
            use_direction=use_direction,
            prompt_size=prompt_size,
            use_atom_gt_embedding=use_atom_gt_embedding,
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

        # FAPE loss settings
        self.use_fape_loss = use_fape_loss
        self.fape_loss_weight = fape_loss_weight
        self.fape_clamp_distance = fape_clamp_distance

        # Prompt encoder: text -> prompt embedding
        self.prompt_encoder_H = nn.Linear(text_prompt_size, prompt_size)

        # Distance guidance RBF for condition encoding (legacy, kept for compatibility)
        self.guidance_dist_rbf = RadialBasis(guidance_dist_rbf, cutoff=guidance_dist_cutoff)

        # Learnable balance parameter
        self.balance = nn.Parameter(torch.tensor([5.0]))

        pass  # Constructor or sampling debug output removed.
        pass  # Constructor or sampling debug output removed.
        pass  # Constructor or sampling debug output removed.
        pass  # Constructor or sampling debug output removed.
        pass  # Constructor or sampling debug output removed.
        pass  # Constructor or sampling debug output removed.
        pass  # Constructor or sampling debug output removed.
        pass  # Constructor or sampling debug output removed.

    def _generate_training_condition_legacy(self, X, S, mask_generate, batch_ids, condition_type=None):
        'Build legacy residue-type and distance-edge training conditions. Kept for explicit historical compatibility.'
        device = X.device
        N = mask_generate.shape[0]
        batch_size = batch_ids.max().item() + 1

        guidance_flag = random.random()

        if guidance_flag < 0.2:
            return None, None, None

        atom_gt = torch.zeros(N, NUM_AA_TYPES, device=device)
        guidance_edges_list = []
        edge_attr_list = []

        for b in range(batch_size):
            batch_mask = (batch_ids == b) & mask_generate
            indices = torch.where(batch_mask)[0]

            if len(indices) < 2:
                continue

            n_select = random.randint(1, min(4, len(indices)))
            perm = torch.randperm(len(indices), device=device)[:n_select]
            selected_global = indices[perm]

            if S is not None:
                for idx in selected_global:
                    if S.dim() == 1:
                        one_hot = sequence_to_condition_one_hot(
                            S[idx].reshape(1)
                        )[0].to(device)
                    else:
                        one_hot = S[idx]
                    atom_gt[idx] = one_hot

            indices_list = indices.tolist()
            n_residues = len(indices_list)

            ca_coords = X[:, 1, :]  # (N, 3)

            for k in [3, 4, 6]:
                if n_residues <= k:
                    continue
                
                valid_pairs = []
                for i in range(n_residues - k):
                    valid_pairs.append((indices_list[i], indices_list[i + k]))

                if valid_pairs:
                    
                    n_sample = random.randint(0, min(2, len(valid_pairs)))
                    if n_sample > 0:
                        sampled_pairs = random.sample(valid_pairs, n_sample)
                        for i_global, j_global in sampled_pairs:
                            guidance_edges_list.append([i_global, j_global])
                            guidance_edges_list.append([j_global, i_global])
                            
                            real_dist = torch.norm(ca_coords[i_global] - ca_coords[j_global]).item()
                            edge_attr_list.append([real_dist])
                            edge_attr_list.append([real_dist])

            if n_residues >= 2:
                first_idx = indices_list[0]
                last_idx = indices_list[-1]
                guidance_edges_list.append([first_idx, last_idx])
                guidance_edges_list.append([last_idx, first_idx])
                
                real_ht_dist = torch.norm(ca_coords[first_idx] - ca_coords[last_idx]).item()
                edge_attr_list.append([real_ht_dist])
                edge_attr_list.append([real_ht_dist])

        if guidance_edges_list:
            guidance_edges = torch.tensor(guidance_edges_list, device=device).T
            guidance_edge_attr = torch.tensor(edge_attr_list, device=device)  # (E_guide, 1)
        else:
            guidance_edges = None
            guidance_edge_attr = None

        if 0.2 <= guidance_flag < 0.5:
            atom_gt = torch.zeros_like(atom_gt)
        
        elif 0.5 <= guidance_flag < 0.8:
            guidance_edges = None
            guidance_edge_attr = None

        if atom_gt.sum() == 0 and guidance_edges is None:
            return None, None, None

        return atom_gt, guidance_edges, guidance_edge_attr

    def _generate_training_condition(self, X, S, mask_generate, batch_ids, condition_type=None):
        """Create correctly aligned descriptive conditions for CFG training.

        A configured cyclic condition uses the exact same implementation as
        sampling. Without a configured condition, paper-style composable
        constraints are sampled from real residue types and observed k-hop
        distances. Head-to-tail is deliberately not added to every sample.
        """
        mixed_condition_input = isinstance(condition_type, (list, tuple))
        if mixed_condition_input:
            if not getattr(self, 'mixed_topology_training', False):
                raise ValueError(
                    'per-sample condition_type requires '
                    'mixed_topology_training=True'
                )
            condition_type = list(condition_type)
            batch_size = (
                int(batch_ids.max().item()) + 1 if batch_ids.numel() else 0
            )
            if len(condition_type) != batch_size:
                raise ValueError(
                    'per-sample condition_type length differs from batch size: '
                    f'{len(condition_type)} != {batch_size}'
                )
            allowed = {'condition2', 'condition3'}
            unknown = sorted({
                repr(value) for value in condition_type
                if value not in allowed
            })
            if unknown:
                raise ValueError(
                    f'unknown mixed-training condition_type: {unknown}'
                )

        if random.random() < self.cfg_dropout_prob:
            return None, None, None

        if condition_type is None or isinstance(condition_type, str):
            condition_type = condition_type or getattr(
                self, 'training_condition_type', None
            )
        else:
            if not mixed_condition_input:
                raise ValueError(
                    'per-sample condition_type must be a list or tuple'
                )

            sample_is_c2 = torch.tensor(
                [value == 'condition2' for value in condition_type],
                dtype=torch.bool,
                device=batch_ids.device,
            )
            sample_is_c3 = torch.tensor(
                [value == 'condition3' for value in condition_type],
                dtype=torch.bool,
                device=batch_ids.device,
            )
            assert not bool((sample_is_c2 & sample_is_c3).any())

            atom_gt_parts = []
            edge_parts = []
            edge_attr_parts = []
            for routed_type, sample_selector in (
                ('condition2', sample_is_c2),
                ('condition3', sample_is_c3),
            ):
                if not bool(sample_selector.any()):
                    continue
                routed_mask = mask_generate & sample_selector[batch_ids]
                condition_func = get_cfg_condition(routed_type)
                atom_part, edges_part, attrs_part = condition_func(
                    routed_mask, batch_ids, S=S, device=X.device, X=X
                )
                atom_gt_parts.append(atom_part)
                edge_parts.append(edges_part)
                edge_attr_parts.append(attrs_part)

            atom_gt = torch.zeros_like(atom_gt_parts[0])
            for atom_part in atom_gt_parts:
                overlap = atom_gt.any(dim=-1) & atom_part.any(dim=-1)
                assert not bool(overlap.any())
                atom_gt = atom_gt + atom_part
            edges = torch.cat(edge_parts, dim=1)
            edge_attr = torch.cat(edge_attr_parts, dim=0)
            if edges.shape[1] > 0:
                assert bool(torch.all(
                    batch_ids[edges[0]] == batch_ids[edges[1]]
                ))
            if not bool(atom_gt.any()) and edges.shape[1] == 0:
                return None, None, None
            return atom_gt, edges, edge_attr

        if condition_type is not None:
            condition_func = get_cfg_condition(condition_type)
            atom_gt, edges, edge_attr = condition_func(
                mask_generate, batch_ids, S=S, device=X.device, X=X
            )
            if not bool(atom_gt.any()) and edges.shape[1] == 0:
                return None, None, None
            return atom_gt, edges, edge_attr

        if S is None:
            return None, None, None

        device = X.device
        atom_gt = torch.zeros(
            mask_generate.shape[0], NUM_AA_TYPES, device=device, dtype=X.dtype
        )
        sequence_one_hot = sequence_to_condition_one_hot(S, mask_generate).to(
            device=device, dtype=X.dtype
        )
        coords = X[:, 0] if X.dim() == 3 else X
        edges, edge_attrs = [], []

        for batch_id in torch.unique(batch_ids, sorted=True):
            indices = torch.where((batch_ids == batch_id) & mask_generate)[0]
            if len(indices) < 2:
                continue

            n_select = random.randint(1, min(4, len(indices)))
            selected = indices[torch.randperm(len(indices), device=device)[:n_select]]
            atom_gt[selected] = sequence_one_hot[selected]

            index_list = indices.tolist()
            for offset in (3, 4, 6):
                candidates = [
                    (index_list[i], index_list[i + offset])
                    for i in range(len(index_list) - offset)
                ]
                if not candidates:
                    continue
                n_pairs = random.randint(0, min(2, len(candidates)))
                for first, second in random.sample(candidates, n_pairs):
                    distance = torch.linalg.vector_norm(
                        coords[first] - coords[second]
                    ).detach()
                    edges.extend(((first, second), (second, first)))
                    edge_attrs.extend((distance, distance))

        guidance_edges = None
        guidance_edge_attr = None
        if edges:
            guidance_edges = torch.tensor(
                edges, dtype=torch.long, device=device
            ).t().contiguous()
            guidance_edge_attr = torch.stack(edge_attrs).reshape(-1, 1).to(device)

        # Modality dropout teaches type-only, distance-only and composed inputs;
        # cfg_dropout_prob above supplies the unconditional branch.
        modality = random.random()
        if modality < 0.375:
            atom_gt.zero_()
        elif modality < 0.75:
            guidance_edges = None
            guidance_edge_attr = None

        if not bool(atom_gt.any()) and guidance_edges is None:
            return None, None, None
        return atom_gt, guidance_edges, guidance_edge_attr

    def _compute_guidance_embedding(self, X, atom_gt, mask_generate, batch_ids, use_dist=True, use_atom=True):
        """
        Compute guidance embedding for cyclic peptide conditions (legacy method).
        Kept for compatibility with text prompt combination.
        """
        device = X.device
        N = X.shape[0]

        # Initialize zero embedding
        guidance_embedding = torch.zeros(N, self.prompt_size, device=device)

        # Structured conditions are already passed to velocity_net through
        # atom_gt/guidance_edges. The previous implementation additionally
        # encoded the first-to-last distance for every condition, which
        # silently biased stapled/disulfide/bicycle training toward head-tail.
        return guidance_embedding

        # Get first and last residue indices per batch
        batch_size = batch_ids.max() + 1

        # Build mapping from global index to peptide-only index for atom_gt
        peptide_indices = torch.where(mask_generate)[0]

        for b in range(batch_size):
            batch_mask = (batch_ids == b) & mask_generate
            if batch_mask.sum() == 0:
                continue

            indices = torch.where(batch_mask)[0]
            if len(indices) < 2:
                continue

            first_idx = indices[0]
            last_idx = indices[-1]

            if use_dist:
                # Distance between first and last CA atoms
                ca_first = X[first_idx, 1]  # CA is index 1
                ca_last = X[last_idx, 1]
                dist = torch.norm(ca_first - ca_last)

                # Encode distance using RBF
                dist_embed = self.guidance_dist_rbf(dist.unsqueeze(0))

                # Project to prompt size if needed
                half_size = self.prompt_size // 2
                if dist_embed.shape[-1] > half_size:
                    dist_embed = dist_embed[:, :half_size]
                elif dist_embed.shape[-1] < half_size:
                    dist_embed = F.pad(dist_embed, (0, half_size - dist_embed.shape[-1]))

                guidance_embedding[batch_mask, :half_size] = dist_embed.expand(batch_mask.sum(), -1)

        return guidance_embedding

    def forward(self, H_0, X_0, position_embedding, mask_generate, lengths,
                atom_embeddings, atom_mask, L=None, sample_structure=True, sample_sequence=True,
                position_ids=None, text_prompt=None, atom_gt=None, condition_type=None,
                sequence_indices=None):
        'Compute conditional flow-matching training losses from H_0, X_0, positions and structured conditions.'
        batch_ids = self._get_batch_ids(mask_generate, lengths)
        X_0_normalized, centers = self._normalize_position(X_0, batch_ids, mask_generate, atom_mask, L)

        device = X_0.device
        
        S = sequence_indices if sequence_indices is not None else atom_gt

        # Generate condition with CFG dropout
        train_atom_gt, guidance_edges, guidance_edge_attr = self._generate_training_condition(
            X_0, S, mask_generate, batch_ids, condition_type
        )

        # Compute guidance embedding for text prompt combination
        guidance_embedding = self._compute_guidance_embedding(
            X_0, train_atom_gt, mask_generate, batch_ids,
            use_dist=(guidance_edges is not None),
            use_atom=(train_atom_gt is not None)
        )

        # Combine with text prompt if provided
        if text_prompt is not None:
            text_embed = self.prompt_encoder_H(text_prompt)
            text_embed_expanded = text_embed[batch_ids]
            prompt_embedding = guidance_embedding + self.balance.abs() * text_embed_expanded
        else:
            prompt_embedding = guidance_embedding

        # Initialize prior
        H_prior = H_0.clone()
        if sample_sequence:
            H_prior[mask_generate] = torch.randn_like(H_prior[mask_generate])
            H_prior = torch.clamp(H_prior, -10.0, 10.0)

        X_prior = X_0_normalized.clone()
        if sample_structure:
            X_noise = torch.randn_like(X_prior)
            X_noise = torch.clamp(X_noise, -5.0, 5.0)
            mask_3d = mask_generate[:, None, None] & atom_mask[:, :, None]
            X_prior = torch.where(mask_3d, X_noise, X_prior)

        # Sample from conditional flow
        if sample_structure:
            X_t, t_x, u_X = self.sample_conditional_flow(X_prior, X_0_normalized, mask_generate, batch_ids)
        else:
            X_t, u_X = X_0_normalized, torch.zeros_like(X_0_normalized)
            t_x = torch.zeros(batch_ids.max() + 1, device=X_0.device)[batch_ids]

        if sample_sequence:
            H_t, t_h, u_H = self.sample_conditional_flow(H_prior, H_0, mask_generate, batch_ids)
        else:
            H_t, u_H = H_0, torch.zeros_like(H_0)
            t_h = torch.zeros(batch_ids.max() + 1, device=H_0.device)[batch_ids]

        t = (t_x + t_h) / 2 if (sample_structure and sample_sequence) else (t_x if sample_structure else t_h)

        # Get edges
        ctx_edges, inter_edges = self._get_edges(mask_generate, batch_ids, lengths)

        # Predict velocity with prompt and CFG conditioning
        v_H_pred, v_X_pred = self.velocity_net(
            H_t, X_t, position_embedding, ctx_edges, inter_edges,
            atom_embeddings, atom_mask.float(), mask_generate, t,
            position_ids=position_ids, atom_mask=atom_mask,
            prompt_embedding=prompt_embedding,
            atom_gt=train_atom_gt,
            guidance_edges=guidance_edges,
            guidance_edge_attr=guidance_edge_attr,
        )

        loss_dict = {}

        # Structure loss
        if sample_structure:
            mask_loss = mask_generate[:, None] & atom_mask
            loss_X = F.mse_loss(v_X_pred[mask_loss], u_X[mask_loss], reduction='none').sum(dim=-1)
            loss_X = loss_X.sum() / (mask_loss.sum().float() + 1e-8)
            loss_dict['X'] = loss_X

            # Auxiliary losses
            if self.use_auxiliary_loss and self.training:
                from hightopoflow.models.flow.flow_matching import compute_backbone_atom_loss, compute_torsion_loss

                bb_loss = compute_backbone_atom_loss(v_X_pred, u_X, mask_generate, atom_mask)
                loss_dict['bb_atom'] = bb_loss

                torsion_loss = compute_torsion_loss(
                    v_X_pred, u_X, X_t, mask_generate, atom_mask, batch_ids
                )
                loss_dict['torsion'] = torsion_loss

                loss_dict['X'] = loss_dict['X'] + \
                                 self.bb_atom_loss_weight * bb_loss + \
                                 self.torsion_loss_weight * torsion_loss

            # FAPE loss
            if self.use_fape_loss and self.training:
                t_expanded = t[:, None, None]
                X_pred_final = X_t + (1.0 - t_expanded) * v_X_pred

                fape_loss = backbone_fape_loss(
                    pred_X=X_pred_final,
                    target_X=X_0_normalized,
                    mask=mask_generate,
                    atom_mask=atom_mask,
                    l1_clamp_distance=self.fape_clamp_distance
                )
                loss_dict['fape'] = fape_loss
                loss_dict['X'] = loss_dict['X'] + self.fape_loss_weight * fape_loss
        else:
            loss_dict['X'] = 0

        # Sequence loss
        if sample_sequence:
            loss_H = F.mse_loss(v_H_pred[mask_generate], u_H[mask_generate], reduction='none').sum(dim=-1)
            loss_H = loss_H.sum() / (mask_generate.sum().float() + 1e-8)
            loss_dict['H'] = loss_H

            if train_atom_gt is not None and self.training:
                
                condition_mask = (train_atom_gt.sum(dim=-1) > 0) & mask_generate  # (N,)
                n_conditioned = condition_mask.sum().float()

                if n_conditioned > 0:

                    cfg_loss_H = F.mse_loss(
                        v_H_pred[condition_mask], u_H[condition_mask], reduction='none'
                    ).sum(dim=-1)
                    cfg_loss_H = cfg_loss_H.sum() / (n_conditioned + 1e-8)
                    loss_dict['cfg_H'] = cfg_loss_H
                    loss_dict['H'] = loss_dict['H'] + 3.0 * cfg_loss_H  
        else:
            loss_dict['H'] = 0

        return loss_dict

    @torch.no_grad()
    def sample(self, H, X, position_embedding, mask_generate, lengths, atom_embeddings, atom_mask,
               L=None, sample_structure=True, sample_sequence=True, pbar=False,
               energy_func=None, energy_lambda=0.01, num_steps=100, position_ids=None,
               text_prompt=None, atom_gt=None, atom_gt_dict=None, guidance_strength=1.0,
               lambda_schedule='constant', energy_steps=1,
               # CFG sampling parameters
               cfg_weight=0.0,  # CFG weight w: v = (1+w)*v_cond - w*v_uncond
               condition_type=None,  # Type of condition for CFG
               ):
        """
        Generate samples using learned flow with CFG support.

        CFG Formula: v = (1 + cfg_weight) * v_conditioned - cfg_weight * v_unconditioned

        Args:
            H, X, position_embedding, mask_generate, lengths, atom_embeddings, atom_mask, L:
                Standard sampling inputs
            sample_structure, sample_sequence: what to sample
            pbar: show progress bar
            energy_func: optional energy function for additional guidance
            energy_lambda: energy guidance strength
            num_steps: number of integration steps
            position_ids: position indices
            text_prompt: (batch_size, text_prompt_size) text prompt
            atom_gt: ground truth amino acid types tensor (legacy)
            atom_gt_dict: dict with amino acid embeddings (legacy)
            guidance_strength: multiplier for guidance embedding
            lambda_schedule: lambda scheduling strategy
            energy_steps: number of energy guidance steps per integration step
            cfg_weight: CFG weight (0 = conditional-only without classifier-free
                extrapolation, >0 = paired conditional/unconditional CFG)
            condition_type: type of condition ('condition1', ..., 'condition4')
        """
        batch_ids = self._get_batch_ids(mask_generate, lengths)
        X, centers = self._normalize_position(X, batch_ids, mask_generate, atom_mask, L)

        device = X.device

        # Check if model supports CFG (has guidance_edge_encoder)
        model_supports_cfg = hasattr(self.velocity_net, 'guidance_edge_encoder')

        # Non-negative weights use the requested condition.  At w == 0 this is
        # conditional-only sampling; w > 0 additionally enables the paired
        # conditional/unconditional CFG extrapolation below.
        cfg_atom_gt = None
        cfg_guidance_edges = None
        cfg_guidance_edge_attr = None

        if condition_type is not None and model_supports_cfg and cfg_weight >= 0:
            condition_func = get_cfg_condition(condition_type)
            if condition_func is not None:
                cfg_atom_gt, cfg_guidance_edges, cfg_guidance_edge_attr = condition_func(
                    mask_generate, batch_ids, None, device
                )
                
                if not hasattr(self, '_cfg_debug_printed'):
                    pass  # Constructor or sampling debug output removed.
                    pass  # Constructor or sampling debug output removed.
                    pass  # Constructor or sampling debug output removed.
                    self._cfg_debug_printed = True
        elif cfg_weight > 0:
            # Debug: CFG requested but not available
            if not hasattr(self, '_cfg_debug_printed'):
                pass  # Constructor or sampling debug output removed.
                pass  # Constructor or sampling debug output removed.
                self._cfg_debug_printed = True

        # Compute guidance embedding
        guidance_embedding = self._compute_guidance_embedding(
            X, atom_gt, mask_generate, batch_ids,
            use_dist=True, use_atom=(atom_gt is not None or cfg_atom_gt is not None)
        ) * guidance_strength

        # Combine with text prompt if provided
        if text_prompt is not None:
            text_embed = self.prompt_encoder_H(text_prompt)
            text_embed_expanded = text_embed[batch_ids]
            prompt_embedding = guidance_embedding + self.balance.abs() * text_embed_expanded
        else:
            prompt_embedding = guidance_embedding

        # Initialize random state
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

        use_cfg = cfg_weight > 0 and cfg_atom_gt is not None

        if not hasattr(self, '_cfg_use_printed'):
            pass  # Constructor or sampling debug output removed.
            self._cfg_use_printed = True

        for step in pbar_func(range(num_steps)):
            t = step / num_steps
            t_tensor = torch.full([X_t.shape[0]], fill_value=t, dtype=torch.float, device=X_t.device)

            # Update guidance embedding periodically
            if step > 0 and step % 10 == 0:
                X_unnorm = self._unnormalize_position(X_t, centers, batch_ids, L)
                guidance_embedding = self._compute_guidance_embedding(
                    X_unnorm, atom_gt, mask_generate, batch_ids, use_dist=True, use_atom=True
                ) * guidance_strength

                if text_prompt is not None:
                    prompt_embedding = guidance_embedding + self.balance.abs() * text_embed_expanded
                else:
                    prompt_embedding = guidance_embedding

            if use_cfg:
                # CFG: compute both conditioned and unconditioned velocities
                # Conditioned
                v_H_cond, v_X_cond = self.velocity_net(
                    H_t, X_t, position_embedding, ctx_edges, inter_edges,
                    atom_embeddings, atom_mask.float(), mask_generate, t_tensor,
                    position_ids=position_ids, atom_mask=atom_mask,
                    prompt_embedding=prompt_embedding,
                    atom_gt=cfg_atom_gt,
                    guidance_edges=cfg_guidance_edges,
                    guidance_edge_attr=cfg_guidance_edge_attr,
                )

                # Unconditioned
                v_H_uncond, v_X_uncond = self.velocity_net(
                    H_t, X_t, position_embedding, ctx_edges, inter_edges,
                    atom_embeddings, atom_mask.float(), mask_generate, t_tensor,
                    position_ids=position_ids, atom_mask=atom_mask,
                    prompt_embedding=None,  # No prompt
                    atom_gt=None,  # No atom_gt
                    guidance_edges=None,  # No guidance edges
                    guidance_edge_attr=None,
                )

                # CFG formula: v = (1 + w) * v_cond - w * v_uncond
                v_H = (1 + cfg_weight) * v_H_cond - cfg_weight * v_H_uncond
                v_X = (1 + cfg_weight) * v_X_cond - cfg_weight * v_X_uncond
            else:
                # Standard sampling without CFG
                v_H, v_X = self.velocity_net(
                    H_t, X_t, position_embedding, ctx_edges, inter_edges,
                    atom_embeddings, atom_mask.float(), mask_generate, t_tensor,
                    position_ids=position_ids, atom_mask=atom_mask,
                    prompt_embedding=prompt_embedding,
                    atom_gt=cfg_atom_gt,
                    guidance_edges=cfg_guidance_edges,
                    guidance_edge_attr=cfg_guidance_edge_attr,
                )

            # Energy guidance (legacy, for condition2 head-to-tail which works well)
            
            if energy_func is not None and energy_lambda > 0:
                adaptive_lambda = get_adaptive_lambda(energy_lambda, t, lambda_schedule)
                step_lambda = adaptive_lambda / energy_steps

                for _ in range(energy_steps):
                    needs_H_constraint = atom_gt_dict is not None

                    if step == 0 and _ == 0:
                        pass  # Constructor or sampling debug output removed.

                    if needs_H_constraint and sample_sequence:
                        energy_grad_X, energy_grad_H = compute_energy_gradient(
                            energy_func=energy_func,
                            X_t=X_t,
                            centers=centers,
                            batch_ids=batch_ids,
                            mask_generate=mask_generate,
                            unnormalize_func=self._unnormalize_position,
                            L=L,
                            H_t=H_t,
                            atom_gt=atom_gt_dict
                        )
                        v_X = v_X - step_lambda * energy_grad_X
                    else:
                        energy_grad_X, _ = compute_energy_gradient(
                            energy_func=energy_func,
                            X_t=X_t,
                            centers=centers,
                            batch_ids=batch_ids,
                            mask_generate=mask_generate,
                            unnormalize_func=self._unnormalize_position,
                            L=L
                        )
                        v_X = v_X - step_lambda * energy_grad_X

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

                if use_cfg:
                    v_H2_cond, v_X2_cond = self.velocity_net(
                        H_tmp, X_tmp, position_embedding, ctx_edges, inter_edges,
                        atom_embeddings, atom_mask.float(), mask_generate, t_tensor_next,
                        position_ids=position_ids, atom_mask=atom_mask,
                        prompt_embedding=prompt_embedding,
                        atom_gt=cfg_atom_gt,
                        guidance_edges=cfg_guidance_edges,
                        guidance_edge_attr=cfg_guidance_edge_attr,
                    )
                    v_H2_uncond, v_X2_uncond = self.velocity_net(
                        H_tmp, X_tmp, position_embedding, ctx_edges, inter_edges,
                        atom_embeddings, atom_mask.float(), mask_generate, t_tensor_next,
                        position_ids=position_ids, atom_mask=atom_mask,
                        prompt_embedding=None,
                        atom_gt=None,
                        guidance_edges=None,
                        guidance_edge_attr=None,
                    )
                    v_H2 = (1 + cfg_weight) * v_H2_cond - cfg_weight * v_H2_uncond
                    v_X2 = (1 + cfg_weight) * v_X2_cond - cfg_weight * v_X2_uncond
                else:
                    v_H2, v_X2 = self.velocity_net(
                        H_tmp, X_tmp, position_embedding, ctx_edges, inter_edges,
                        atom_embeddings, atom_mask.float(), mask_generate, t_tensor_next,
                        position_ids=position_ids, atom_mask=atom_mask,
                        prompt_embedding=prompt_embedding,
                        atom_gt=cfg_atom_gt,
                        guidance_edges=cfg_guidance_edges,
                        guidance_edge_attr=cfg_guidance_edge_attr,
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

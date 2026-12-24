# -*- coding:utf-8 -*-
"""
Enhanced Edge Embedder for Peptide Flow Matching

Inspired by PepFlow's multi-scale edge feature encoding:
1. Multi-scale distance RBF (short-range + long-range)
2. Sequence distance embedding
3. Relative direction features
4. Edge type embedding (context vs interface)

References:
- PepFlow ICML 2024: Uses rich edge features for better structure prediction
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional

from hightopoflow.models.dyMEAN.modules.radial_basis import RadialBasis, GaussianSmearing

class SinusoidalPositionEncoding(nn.Module):
    """Sinusoidal position encoding for continuous values."""

    def __init__(self, dim: int, max_val: float = 100.0):
        super().__init__()
        self.dim = dim
        self.max_val = max_val

        # Precompute frequency bands
        half_dim = dim // 2
        freqs = torch.exp(
            -math.log(max_val) * torch.arange(half_dim, dtype=torch.float) / half_dim
        )
        self.register_buffer('freqs', freqs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input values [...] any shape
        Returns:
            Encoded values [..., dim]
        """
        x = x.unsqueeze(-1)  # [..., 1]
        x = x * self.freqs  # [..., half_dim]
        return torch.cat([torch.sin(x), torch.cos(x)], dim=-1)  # [..., dim]

class EnhancedEdgeEmbedder(nn.Module):
    """
    Enhanced edge feature encoder with multi-scale representations.

    Features:
    1. Multi-scale distance RBF (captures both local and global interactions)
    2. Sequence distance embedding (captures chain connectivity)
    3. Relative direction features (captures spatial orientation)
    4. Edge type embedding (distinguishes context vs interface edges)
    """

    def __init__(
            self,
            hidden_size: int = 128,
            num_rbf_short: int = 16,
            num_rbf_long: int = 16,
            cutoff_short: float = 8.0,
            cutoff_long: float = 20.0,
            max_seq_dist: int = 32,
            use_direction: bool = True,
            dropout: float = 0.1,
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.use_direction = use_direction
        self.max_seq_dist = max_seq_dist

        # Multi-scale distance RBF
        self.dist_rbf_short = RadialBasis(num_rbf_short, cutoff_short)
        self.dist_rbf_long = RadialBasis(num_rbf_long, cutoff_long)

        # Sequence distance embedding
        # Range: [-max_seq_dist, +max_seq_dist] -> 2*max_seq_dist+1 bins
        self.seq_dist_embed = nn.Embedding(max_seq_dist * 2 + 1, hidden_size // 4)

        # Edge type embedding (0: context-context, 1: context-interface, 2: interface-interface)
        self.edge_type_embed = nn.Embedding(3, hidden_size // 4)

        # Direction features (optional)
        if use_direction:
            # 3D unit direction vector -> features
            self.direction_encoder = nn.Sequential(
                nn.Linear(3, hidden_size // 4),
                nn.SiLU(),
                nn.Linear(hidden_size // 4, hidden_size // 4),
            )
            direction_dim = hidden_size // 4
        else:
            direction_dim = 0

        # Fusion MLP
        input_dim = (
                num_rbf_short +  # Short-range RBF
                num_rbf_long +  # Long-range RBF
                hidden_size // 4 +  # Sequence distance
                hidden_size // 4 +  # Edge type
                direction_dim  # Direction (optional)
        )

        self.fusion = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
        )

        # Initialize
        self._init_weights()

    def _init_weights(self):
        """Initialize weights with small values for stable training."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.1)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def forward(
            self,
            X: torch.Tensor,
            edges: torch.Tensor,
            position_ids: torch.Tensor,
            mask_generate: torch.Tensor,
            atom_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute enhanced edge features.

        Args:
            X: Coordinates [N, n_channel, 3]
            edges: Edge indices [2, E]
            position_ids: Residue position IDs [N]
            mask_generate: Generation mask [N] (True for generated residues)
            atom_mask: Valid atom mask [N, n_channel] (optional)

        Returns:
            edge_features: Enhanced edge features [E, hidden_size]
        """
        src, dst = edges  # [E], [E]
        E = edges.shape[1]
        device = X.device

        # === 1. Distance Features ===
        # Use CA atom (index 1) for distance calculation
        ca_pos = X[:, 1]  # [N, 3]

        # Handle missing CA atoms
        if atom_mask is not None:
            no_ca_mask = ~atom_mask[:, 1]
            # Fall back to first available atom
            ca_pos = ca_pos.clone()
            ca_pos[no_ca_mask] = X[no_ca_mask, 0]

        # Compute pairwise distances
        diff = ca_pos[dst] - ca_pos[src]  # [E, 3]
        dist = torch.norm(diff, dim=-1)  # [E]

        # Multi-scale RBF encoding
        rbf_short = self.dist_rbf_short(dist)  # [E, num_rbf_short]
        rbf_long = self.dist_rbf_long(dist)  # [E, num_rbf_long]

        # === 2. Sequence Distance Features ===
        seq_dist = position_ids[dst] - position_ids[src]  # [E]
        # Clamp to valid range and shift to positive indices
        seq_dist_clamped = seq_dist.clamp(-self.max_seq_dist, self.max_seq_dist) + self.max_seq_dist
        seq_embed = self.seq_dist_embed(seq_dist_clamped)  # [E, hidden_size//4]

        # === 3. Edge Type Features ===
        # Determine edge type based on mask_generate
        src_is_gen = mask_generate[src]  # [E]
        dst_is_gen = mask_generate[dst]  # [E]

        # Edge type: 0=ctx-ctx, 1=ctx-gen or gen-ctx, 2=gen-gen
        edge_type = (src_is_gen.long() + dst_is_gen.long())  # 0, 1, or 2
        edge_type_embed = self.edge_type_embed(edge_type)  # [E, hidden_size//4]

        # === 4. Direction Features (optional) ===
        if self.use_direction:
            # Normalized direction vector
            direction = F.normalize(diff, dim=-1, eps=1e-6)  # [E, 3]
            direction_feat = self.direction_encoder(direction)  # [E, hidden_size//4]

            # Concatenate all features
            edge_feat = torch.cat([
                rbf_short,
                rbf_long,
                seq_embed,
                edge_type_embed,
                direction_feat,
            ], dim=-1)
        else:
            edge_feat = torch.cat([
                rbf_short,
                rbf_long,
                seq_embed,
                edge_type_embed,
            ], dim=-1)

        # === 5. Fusion ===
        edge_features = self.fusion(edge_feat)  # [E, hidden_size]

        return edge_features

class EnhancedNodeEmbedder(nn.Module):
    """
    Enhanced node feature encoder.

    Features:
    1. Residue type embedding (if available)
    2. Position encoding
    3. Local geometry features (optional)
    """

    def __init__(
            self,
            hidden_size: int = 128,
            max_position: int = 512,
            use_local_geometry: bool = True,
            dropout: float = 0.1,
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.use_local_geometry = use_local_geometry

        # Position encoding
        self.position_encoding = SinusoidalPositionEncoding(hidden_size // 2, max_val=max_position)

        # Local geometry encoder (optional)
        if use_local_geometry:
            # Encode local frame information (CA-N, CA-C vectors)
            self.geometry_encoder = nn.Sequential(
                nn.Linear(6, hidden_size // 4),  # 2 * 3D vectors
                nn.SiLU(),
                nn.Linear(hidden_size // 4, hidden_size // 4),
            )
            geometry_dim = hidden_size // 4
        else:
            geometry_dim = 0

        # Fusion
        input_dim = hidden_size // 2 + geometry_dim
        self.fusion = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(
            self,
            X: torch.Tensor,
            position_ids: torch.Tensor,
            atom_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute enhanced node features.

        Args:
            X: Coordinates [N, n_channel, 3]
            position_ids: Residue position IDs [N]
            atom_mask: Valid atom mask [N, n_channel] (optional)

        Returns:
            node_features: Enhanced node features [N, hidden_size]
        """
        N = X.shape[0]
        device = X.device

        # Position encoding
        pos_embed = self.position_encoding(position_ids.float())  # [N, hidden_size//2]

        if self.use_local_geometry:
            # Extract backbone atoms
            N_pos = X[:, 0]  # [N, 3]
            CA_pos = X[:, 1]  # [N, 3]
            C_pos = X[:, 2]  # [N, 3]

            # Compute local vectors
            v_ca_n = F.normalize(N_pos - CA_pos, dim=-1, eps=1e-6)  # [N, 3]
            v_ca_c = F.normalize(C_pos - CA_pos, dim=-1, eps=1e-6)  # [N, 3]

            local_geom = torch.cat([v_ca_n, v_ca_c], dim=-1)  # [N, 6]
            geom_feat = self.geometry_encoder(local_geom)  # [N, hidden_size//4]

            node_feat = torch.cat([pos_embed, geom_feat], dim=-1)
        else:
            node_feat = pos_embed

        # Fusion
        node_features = self.fusion(node_feat)  # [N, hidden_size]

        return node_features

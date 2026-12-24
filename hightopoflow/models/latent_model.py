# -*- coding:utf-8 -*-
"""
LFM Peptide Design with Enhanced Edge Embedder

Key improvements:
1. Multi-scale distance RBF (short-range + long-range)
2. Sequence distance embedding
3. Relative direction features
4. Better edge type encoding

Based on PepFlow's edge feature design (ICML 2024).
"""
import torch
import torch.nn as nn

import hightopoflow.utils.register as R
from hightopoflow.utils.oom_decorator import oom_decorator
from hightopoflow.data.format import VOCAB

from hightopoflow.models.flow.flow_matching import FlowMatching
from hightopoflow.geometry.guidance import dist_energy
from hightopoflow.models.autoencoder.model import AutoEncoder
from hightopoflow.models.autoencoder.model_enhanced import AutoEncoderEnhanced

@R.register('LatentFlowModel')
class LatentFlowModel(nn.Module):
    """
    Latent Flow Matching with Enhanced Edge Embedder for Peptide Design.
    """

    def __init__(
            self,
            autoencoder_ckpt,
            autoencoder_no_randomness,
            hidden_size,
            num_steps,
            n_layers,
            n_rbf=0,
            cutoff=1.0,
            max_gen_position=30,
            mode='codesign',
            h_loss_weight=None,
            flow_matching_opt={},
            # Enhanced edge embedder parameters
            enhanced_edge_opt={}):
        super().__init__()
        self.autoencoder_no_randomness = autoencoder_no_randomness
        self.latent_idx = VOCAB.symbol_to_idx(VOCAB.LAT)
        self.num_steps = num_steps

        # Load pretrained autoencoder
        self.autoencoder = self._load_autoencoder(autoencoder_ckpt)
        for param in self.autoencoder.parameters():
            param.requires_grad = False
        self.autoencoder.eval()

        # Set mode
        self.train_sequence, self.train_structure = True, True
        if mode == 'fixbb':
            self.train_structure = False
        elif mode == 'fixseq':
            self.train_sequence = False

        latent_size = self.autoencoder.latent_size if self.train_sequence else hidden_size

        # Position encoding
        self.abs_position_encoding = nn.Embedding(max_gen_position, latent_size)

        # Default enhanced edge options
        default_enhanced_edge_opt = {
            'num_rbf_short': 16,
            'num_rbf_long': 16,
            'cutoff_short': 8.0,
            'cutoff_long': 20.0,
            'max_seq_dist': 32,
            'use_direction': True,
        }
        default_enhanced_edge_opt.update(enhanced_edge_opt)

        # Flow matching with enhanced edge embedder
        self.flow_matching = FlowMatching(
            latent_size=latent_size,
            hidden_size=hidden_size,
            n_channel=self.autoencoder.n_channel,
            n_layers=n_layers,
            n_rbf=n_rbf,
            cutoff=cutoff,
            **flow_matching_opt,
            **default_enhanced_edge_opt
        )

        # Debug info
        pass  # Constructor or sampling debug output removed.
        pass  # Constructor or sampling debug output removed.
        pass  # Constructor or sampling debug output removed.
        pass  # Constructor or sampling debug output removed.
        pass  # Constructor or sampling debug output removed.
        pass  # Constructor or sampling debug output removed.
        pass  # Constructor or sampling debug output removed.
        pass  # Constructor or sampling debug output removed.
        pass  # Constructor or sampling debug output removed.

        if self.train_sequence:
            self.hidden2latent = nn.Linear(hidden_size, self.autoencoder.latent_size)
            if h_loss_weight is None:
                self.h_loss_weight = self.autoencoder.latent_n_channel * 3 / self.autoencoder.latent_size
            else:
                self.h_loss_weight = h_loss_weight

        if self.train_structure:
            self.consec_dist_mean, self.consec_dist_std = None, None

    @oom_decorator
    def forward(self, X, S, mask, position_ids, lengths, atom_mask, L=None):
        """Forward pass for training."""
        # Encode to latent space
        with torch.no_grad():
            self.autoencoder.eval()
            H, Z, _, _ = self.autoencoder.encode(
                X, S, mask, position_ids, lengths, atom_mask,
                no_randomness=self.autoencoder_no_randomness
            )

        # Prepare inputs
        if self.train_sequence:
            S = S.clone()
            S[mask] = self.latent_idx

        with torch.no_grad():
            H_0, (atom_embeddings, _) = self.autoencoder.aa_feature(S, position_ids)

        position_embedding = self.abs_position_encoding(
            torch.where(mask, position_ids + 1, torch.zeros_like(position_ids))
        )

        if self.train_sequence:
            H_0 = self.hidden2latent(H_0)
            H_0 = H_0.clone()
            H_0[mask] = H

        if self.train_structure:
            X = X.clone()
            X[mask] = self.autoencoder._fill_latent_channels(Z)
            atom_mask = atom_mask.clone()
            atom_mask_gen = atom_mask[mask]
            atom_mask_gen[:, :self.autoencoder.latent_n_channel] = 1
            atom_mask_gen[:, self.autoencoder.latent_n_channel:] = 0
            atom_mask[mask] = atom_mask_gen
            del atom_mask_gen
        else:
            atom_mask = self.autoencoder._remove_sidechain_atom_mask(atom_mask, mask)

        # Flow matching forward pass with position_ids
        loss_dict = self.flow_matching.forward(
            H_0=H_0,
            X_0=X,
            position_embedding=position_embedding,
            mask_generate=mask,
            lengths=lengths,
            atom_embeddings=atom_embeddings,
            atom_mask=atom_mask,
            L=L,
            sample_structure=self.train_structure,
            sample_sequence=self.train_sequence,
            position_ids=position_ids,  # Pass position_ids for sequence distance
        )

        # Compute total loss
        loss = 0
        if self.train_sequence:
            loss = loss + loss_dict['H'] * self.h_loss_weight
        if self.train_structure:
            loss = loss + loss_dict['X']

        return loss, loss_dict

    def set_consec_dist(self, mean: float, std: float):
        """Set consecutive distance statistics for geometry guidance."""
        self.consec_dist_mean = mean
        self.consec_dist_std = std

    def latent_geometry_guidance(self, X, mask_generate, batch_ids, tolerance=3, **kwargs):
        """Energy function for geometry guidance during sampling."""
        assert self.consec_dist_mean is not None and self.consec_dist_std is not None, \
            'Please run set_consec_dist(self, mean, std) to setup guidance parameters'
        return dist_energy(
            X, mask_generate, batch_ids,
            self.consec_dist_mean, self.consec_dist_std,
            tolerance=tolerance, **kwargs
        )

    @torch.no_grad()
    def sample(
            self,
            X, S, mask, position_ids, lengths, atom_mask, L=None,
            sample_opt=None,
            return_tensor=False,
            optimize_sidechain=True,
    ):
        """Sample peptides using learned flow with enhanced edge features."""
        if sample_opt is None:
            sample_opt = {}

        pbar = sample_opt.get('pbar', False)
        energy_func = sample_opt.get('energy_func', None)
        energy_lambda = sample_opt.get('energy_lambda', 0.0)
        autoencoder_n_iter = sample_opt.get('autoencoder_n_iter', 1)
        num_steps = sample_opt.get('num_steps', self.num_steps)

        self.autoencoder.eval()

        # Prepare inputs
        if self.train_sequence:
            S = S.clone()
            S[mask] = self.latent_idx

        H_0, (atom_embeddings, _) = self.autoencoder.aa_feature(S, position_ids)
        position_embedding = self.abs_position_encoding(
            torch.where(mask, position_ids + 1, torch.zeros_like(position_ids))
        )

        if self.train_sequence:
            H_0 = self.hidden2latent(H_0)
            H_0 = H_0.clone()
            H_0[mask] = 0

        if self.train_structure:
            X = X.clone()
            X[mask] = 0
            atom_mask = atom_mask.clone()
            atom_mask_gen = atom_mask[mask]
            atom_mask_gen[:, :self.autoencoder.latent_n_channel] = 1
            atom_mask_gen[:, self.autoencoder.latent_n_channel:] = 0
            atom_mask[mask] = atom_mask_gen
            del atom_mask_gen
        else:
            atom_mask = self.autoencoder._remove_sidechain_atom_mask(atom_mask, mask)

        if energy_func is None:
            pass
        elif energy_func == 'default':
            energy_func = self.latent_geometry_guidance

        # Generate using flow matching with enhanced edge features
        import time
        start_time = time.time()

        traj = self.flow_matching.sample(
            H_0, X, position_embedding, mask, lengths,
            atom_embeddings, atom_mask, L,
            sample_structure=self.train_structure,
            sample_sequence=self.train_sequence,
            pbar=pbar,
            energy_func=energy_func,
            energy_lambda=energy_lambda,
            num_steps=num_steps,
            position_ids=position_ids,  # Pass position_ids
        )

        sampling_time = time.time() - start_time
        pass  # Constructor or sampling debug output removed.

        X_0, H_0 = traj[0]

        if torch.isnan(X_0).any():
            pass  # Constructor or sampling debug output removed.
        if torch.isnan(H_0).any():
            pass  # Constructor or sampling debug output removed.

        X_0, H_0 = X_0[mask][:, :self.autoencoder.latent_n_channel], H_0[mask]

        # Decode to full-atom peptides
        batch_X, batch_S, batch_ppls = self.autoencoder.test(
            X, S, mask, position_ids, lengths, atom_mask,
            given_laten_H=H_0, given_latent_X=X_0, return_tensor=return_tensor,
            allow_unk=False, optimize_sidechain=optimize_sidechain,
            n_iter=autoencoder_n_iter
        )

        if return_tensor and batch_X is not None:
            if torch.isnan(batch_X).any():
                pass  # Constructor or sampling debug output removed.

        return batch_X, batch_S, batch_ppls

    def _load_autoencoder(self, ckpt_path):
        """Load old or versioned autoencoder checkpoints on CPU."""
        from hightopoflow.utils.checkpoint import load_model_checkpoint
        return load_model_checkpoint(ckpt_path, map_location='cpu')

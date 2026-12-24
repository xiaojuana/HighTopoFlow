# -*- coding:utf-8 -*-
"""
Prompt LFM Peptide Design with Enhanced Edge Embedder

Supports 4 cyclic peptide conditions:
1. Stapled peptide (K-D/E bridge)
2. Head-to-tail peptide
3. Disulfide peptide (Cys-Cys)
4. Bicycle peptide (3-point crosslink)

Training mode: Uses ConditionalFlowMatching for condition learning
Inference mode: Uses energy-based guidance for condition satisfaction
"""
import torch
import torch.nn as nn

import hightopoflow.utils.register as R
from hightopoflow.utils.oom_decorator import oom_decorator
from hightopoflow.data.format import VOCAB

from hightopoflow.models.latent_model import LatentFlowModel
from hightopoflow.models.flow.conditional_flow import ConditionalFlowMatching
from hightopoflow.geometry.guidance import dist_energy, condition1_guidance, condition2_guidance, condition3_guidance, condition4_guidance

@R.register('HighTopoFlow')
class HighTopoFlow(LatentFlowModel):
    """
    Prompt-based Latent Flow Matching with Enhanced Edge Embedder.

    Training:
        Uses ConditionalFlowMatching with dropout strategy:
        - 20% no guidance
        - 30% distance guidance only
        - 30% atom type guidance only
        - 20% both guidances

    Inference:
        Uses energy-based guidance for cyclic peptide conditions.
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
            enhanced_edge_opt={},
            # Prompt-specific options
            prompt_opt={}):
        # Don't call super().__init__() directly, initialize manually
        nn.Module.__init__(self)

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

        # Default prompt options
        default_prompt_opt = {
            'prompt_size': 8,
            'text_prompt_size': 768,
            'guidance_dist_rbf': 16,
            'guidance_dist_cutoff': 20.0,
        }
        default_prompt_opt.update(prompt_opt)

        # Use PromptFlowMatchingEnhanced instead of FlowMatchingEnhanced
        self.flow_matching = ConditionalFlowMatching(
            latent_size=latent_size,
            hidden_size=hidden_size,
            n_channel=self.autoencoder.n_channel,
            n_layers=n_layers,
            n_rbf=n_rbf,
            cutoff=cutoff,
            **flow_matching_opt,
            **default_enhanced_edge_opt,
            **default_prompt_opt
        )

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

    def condition1(self, X, H, atom_gt, mask_generate, batch_ids, tolerance=3, **kwargs):
        """
        Stapled peptide condition (K-D/E bridge).
        """
        assert self.consec_dist_mean is not None and self.consec_dist_std is not None, \
            'Please run set_consec_dist(self, mean, std) to setup guidance parameters'
        return condition1_guidance(
            X, H, atom_gt, mask_generate, batch_ids,
            self.consec_dist_mean, self.consec_dist_std,
            tolerance=tolerance, **kwargs
        )

    def condition2(self, X, mask_generate, batch_ids, tolerance=3, **kwargs):
        """
        Head-to-tail peptide condition.
        """
        assert self.consec_dist_mean is not None and self.consec_dist_std is not None, \
            'Please run set_consec_dist(self, mean, std) to setup guidance parameters'
        return condition2_guidance(
            X, None, None, mask_generate, batch_ids,
            self.consec_dist_mean, self.consec_dist_std,
            tolerance=tolerance, **kwargs
        )

    def condition3(self, X, H, atom_gt, mask_generate, batch_ids, tolerance=3, **kwargs):
        """
        Disulfide peptide condition (Cys-Cys bridge).
        """
        assert self.consec_dist_mean is not None and self.consec_dist_std is not None, \
            'Please run set_consec_dist(self, mean, std) to setup guidance parameters'
        return condition3_guidance(
            X, H, atom_gt, mask_generate, batch_ids,
            self.consec_dist_mean, self.consec_dist_std,
            tolerance=tolerance, **kwargs
        )

    def condition4(self, X, H, atom_gt, mask_generate, batch_ids, tolerance=3, **kwargs):
        """
        Bicycle peptide condition (3-point crosslink).
        """
        assert self.consec_dist_mean is not None and self.consec_dist_std is not None, \
            'Please run set_consec_dist(self, mean, std) to setup guidance parameters'
        return condition4_guidance(
            X, H, atom_gt, mask_generate, batch_ids,
            self.consec_dist_mean, self.consec_dist_std,
            tolerance=tolerance, **kwargs
        )

    def set_consec_dist(self, mean: float, std: float):
        """Set consecutive distance statistics for geometry guidance."""
        self.consec_dist_mean = mean
        self.consec_dist_std = std

    @oom_decorator
    def forward(self, X, S, mask, position_ids, lengths, atom_mask, atom_gt=None, L=None,
                prompt=None, key_mask=None, condition_type=None, **kwargs):
        """
        Forward pass for training with prompt conditioning.

        Args:
            X: (N, 14, 3) atom coordinates
            S: (N,) sequence indices
            mask: (N,) generation mask
            position_ids: (N,) position indices
            lengths: (batch_size,) sequence lengths
            atom_mask: (N, 14) valid atom mask
            atom_gt: (N, 20) one-hot encoding or (N,) amino acid indices (for guidance)
            L: optional covariance matrix
            prompt: dict with 'prompt1' and 'prompt2' text embeddings from PromptDataset
            key_mask: dict with 'prompt1_mask' and 'prompt2_mask' attention masks
            **kwargs: additional arguments (ignored for compatibility)
        """
        # Extract text_prompt from prompt dict if available
        text_prompt = None
        if prompt is not None and isinstance(prompt, dict):
            # Use prompt1 (pooled representation) for conditioning
            if 'prompt1' in prompt:
                # Take mean of sequence to get fixed-size embedding
                prompt1 = prompt['prompt1']  # (batch_size, seq_len, hidden_size)
                if prompt1.dim() == 3:
                    text_prompt = prompt1.mean(dim=1)  # (batch_size, hidden_size)
                else:
                    text_prompt = prompt1
        # Encode to latent space
        with torch.no_grad():
            self.autoencoder.eval()
            H, Z, _, _ = self.autoencoder.encode(
                X, S, mask, position_ids, lengths, atom_mask,
                no_randomness=self.autoencoder_no_randomness
            )

        S_original = S.clone()  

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

        # Flow matching forward pass with prompt conditioning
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
            position_ids=position_ids,
            text_prompt=text_prompt,
            atom_gt=atom_gt,
            condition_type=condition_type,
            sequence_indices=S_original,  
        )

        # Compute total loss
        loss = 0
        if self.train_sequence:
            loss = loss + loss_dict['H'] * self.h_loss_weight
        if self.train_structure:
            loss = loss + loss_dict['X']

        return loss, loss_dict

    @torch.no_grad()
    def sample(
            self,
            X, S, mask, position_ids, lengths, atom_mask,
            prompt=None, key_mask=None,
            L=None, atom_gt=None,
            sample_opt=None,
            return_tensor=False,
            optimize_sidechain=True,
            **kwargs,
    ):
        """
        Sample peptides with cyclic peptide condition guidance.

        Args:
            X, S, mask, position_ids, lengths, atom_mask: input data
            prompt: text prompt dict (optional)
            key_mask: key mask dict (optional)
            L: optional covariance matrix
            atom_gt: ground truth atom embeddings for condition guidance
            sample_opt: sampling options
            return_tensor: return tensors instead of lists
            optimize_sidechain: optimize sidechain conformations
            **kwargs: additional arguments (ignored for compatibility)
        """
        if sample_opt is None:
            sample_opt = {}

        X_init = X.clone()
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

        # Handle energy function selection
        energy_func = sample_opt.get('energy_func', None)

        # Build atom_gt dict for condition guidance (K, D, C, E amino acid embeddings)
        # Use atom_type_embedding from model if available (computed by setup_latent_guidance_type.py)
        device = H_0.device

        # Check if model has pre-computed atom_type_embedding
        if hasattr(self, 'atom_type_embedding') and self.atom_type_embedding is not None:
            # Use pre-computed latent embeddings (the correct way)
            atom_gt_dict = {
                'K': self.atom_type_embedding.get('K', torch.zeros(H_0.shape[-1], device=device)),
                'D': self.atom_type_embedding.get('D', torch.zeros(H_0.shape[-1], device=device)),
                'C': self.atom_type_embedding.get('C', torch.zeros(H_0.shape[-1], device=device)),
                'E': self.atom_type_embedding.get('E', torch.zeros(H_0.shape[-1], device=device)),
            }
            # Ensure tensors are on correct device
            for k in atom_gt_dict:
                if atom_gt_dict[k].device != device:
                    atom_gt_dict[k] = atom_gt_dict[k].to(device)
        else:
            # Fallback: create simple one-hot embeddings (less accurate)
            # Only warn once to avoid log spam
            if not hasattr(self, '_atom_type_embedding_warned'):
                pass  # Constructor or sampling debug output removed.
                self._atom_type_embedding_warned = True
            latent_size = H_0.shape[-1]
            atom_gt_dict = {
                'K': torch.zeros(latent_size, device=device),
                'D': torch.zeros(latent_size, device=device),
                'C': torch.zeros(latent_size, device=device),
                'E': torch.zeros(latent_size, device=device),
            }

        needs_H_constraint = False

        if energy_func is None:
            pass
        elif energy_func == 'default':
            sample_opt['energy_func'] = self.latent_geometry_guidance
        elif energy_func == 'condition1':
            
            sample_opt['energy_func'] = self.condition1
            needs_H_constraint = True
        elif energy_func == 'condition2':
            
            sample_opt['energy_func'] = self.condition2
        elif energy_func == 'condition3':
            
            sample_opt['energy_func'] = self.condition3
            needs_H_constraint = True
        elif energy_func == 'condition4':
            
            sample_opt['energy_func'] = self.condition4
            needs_H_constraint = True

        pbar = sample_opt.get('pbar', False)
        energy_lambda = sample_opt.get('energy_lambda', 0.0)
        autoencoder_n_iter = sample_opt.get('autoencoder_n_iter', 1)
        num_steps = sample_opt.get('num_steps', self.num_steps)
        guidance_strength = sample_opt.get('guidance_strength', 1.0)
        lambda_schedule = sample_opt.get('lambda_schedule', 'constant')
        energy_steps = sample_opt.get('energy_steps', 1)

        # CFG parameters
        cfg_weight = sample_opt.get('cfg_weight', 0.0)
        # Get condition_type from energy_func string for CFG
        condition_type = None
        if isinstance(energy_func, str) and energy_func.startswith('condition'):
            condition_type = energy_func  # 'condition1', 'condition2', etc.

        # Extract text_prompt from prompt dict if available
        text_prompt = None
        if prompt is not None and isinstance(prompt, dict):
            if 'prompt1' in prompt:
                prompt1 = prompt['prompt1']  # (batch_size, seq_len, hidden_size)
                if prompt1.dim() == 3:
                    text_prompt = prompt1.mean(dim=1)  # (batch_size, hidden_size)
                else:
                    text_prompt = prompt1
        elif prompt is not None:
            text_prompt = prompt

        # Generate using flow matching with prompt conditioning and CFG
        import time
        start_time = time.time()

        traj = self.flow_matching.sample(
            H_0, X, position_embedding, mask, lengths,
            atom_embeddings, atom_mask, L,
            sample_structure=self.train_structure,
            sample_sequence=self.train_sequence,
            pbar=pbar,
            energy_func=sample_opt.get('energy_func', None),
            energy_lambda=energy_lambda,
            num_steps=num_steps,
            position_ids=position_ids,
            text_prompt=text_prompt,
            atom_gt=atom_gt,  
            atom_gt_dict=atom_gt_dict if needs_H_constraint else None,  
            guidance_strength=guidance_strength,
            lambda_schedule=lambda_schedule,
            energy_steps=energy_steps,
            # CFG parameters
            cfg_weight=cfg_weight,
            condition_type=condition_type,
        )

        sampling_time = time.time() - start_time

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

        return batch_X, batch_S, batch_ppls

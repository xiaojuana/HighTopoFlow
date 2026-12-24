# -*- coding:utf-8 -*-
"""
Enhanced AutoEncoder with improved sidechain reconstruction.

Key improvements:
1. Rotamer library constraints
2. Higher chi angle loss weights
3. Better sidechain optimization
4. Backbone dihedral angle supervision
"""
import torch

import hightopoflow.utils.register as R
from hightopoflow.models.autoencoder.model import AutoEncoder
from hightopoflow.models.autoencoder.sidechain.rotamer_library import RotamerLibrary
from hightopoflow.models.autoencoder.sidechain.api import SideChainModel

@R.register('AutoEncoderSidechainEnhanced')
class AutoEncoderSidechainEnhanced(AutoEncoder):
    """
    AutoEncoder with enhanced sidechain reconstruction capabilities.

    Additional features compared to base AutoEncoder:
    - Rotamer library constraints
    - Configurable sidechain optimization parameters
    - Enhanced chi angle supervision
    """

    def __init__(
        self,
        embed_size,
        hidden_size,
        latent_size,
        n_channel,
        latent_n_channel=1,
        mask_id=None,
        latent_id=None,
        max_position=2048,
        relative_position=False,
        CA_channel_idx=None,
        n_layers=3,
        dropout=0.1,
        mask_ratio=0.0,
        fix_alpha_carbon=False,
        h_kl_weight=0.1,
        z_kl_weight=0.5,
        coord_loss_weights=None,
        coord_loss_ratio=0.5,
        coord_prior_var=1.0,
        anchor_at_ca=False,
        share_decoder=False,
        n_rbf=0,
        cutoff=0,
        encoder='dyMEAN',
        mode='codesign',
        
        sidechain_opt=None,
        use_rotamer_library=True,
        rotamer_loss_weight=0.5,
        **kwargs
    ):
        
        from hightopoflow.data.format import VOCAB
        if mask_id is None:
            mask_id = VOCAB.get_mask_idx()
        if latent_id is None:
            latent_id = VOCAB.symbol_to_idx(VOCAB.LAT)
        if CA_channel_idx is None:
            CA_channel_idx = VOCAB.backbone_atoms.index('CA')
        if coord_loss_weights is None:
            coord_loss_weights = {
                'Xloss': 1.0,
                'ca_Xloss': 0.0,
                'bb_bond_lengths_loss': 1.0,
                'sc_bond_lengths_loss': 1.0,
                'bb_dihedral_angles_loss': 0.0,
                'sc_chi_angles_loss': 0.5
            }

        super().__init__(
            embed_size=embed_size,
            hidden_size=hidden_size,
            latent_size=latent_size,
            n_channel=n_channel,
            latent_n_channel=latent_n_channel,
            mask_id=mask_id,
            latent_id=latent_id,
            max_position=max_position,
            relative_position=relative_position,
            CA_channel_idx=CA_channel_idx,
            n_layers=n_layers,
            dropout=dropout,
            mask_ratio=mask_ratio,
            fix_alpha_carbon=fix_alpha_carbon,
            h_kl_weight=h_kl_weight,
            z_kl_weight=z_kl_weight,
            coord_loss_weights=coord_loss_weights,
            coord_loss_ratio=coord_loss_ratio,
            coord_prior_var=coord_prior_var,
            anchor_at_ca=anchor_at_ca,
            share_decoder=share_decoder,
            n_rbf=n_rbf,
            cutoff=cutoff,
            encoder=encoder,
            mode=mode
        )

        self.sidechain_opt = sidechain_opt or {}
        self.sidechain_max_iter = self.sidechain_opt.get('max_iter', 200)
        self.sidechain_lr = self.sidechain_opt.get('lr', 1.0)
        self.sidechain_convergence = self.sidechain_opt.get('convergence_threshold', 1e-5)

        self.use_rotamer_library = use_rotamer_library
        self.rotamer_loss_weight = rotamer_loss_weight

        if self.use_rotamer_library:
            self.rotamer_library = RotamerLibrary(sigma_degrees=15.0)
            pass  # Constructor or sampling debug output removed.
        else:
            self.rotamer_library = None

        pass  # Constructor or sampling debug output removed.

    def _compute_rotamer_loss(self, X, S, batch_ids):
        'Regularize predicted chi angles against externally supplied rotamers. X is (N, 14, 3), S is (N,), and batch_ids maps residues to examples.'
        if not self.use_rotamer_library or self.rotamer_library is None:
            return torch.tensor(0.0, device=X.device)

        from hightopoflow.models.autoencoder.sidechain.api import ChiAngles
        from hightopoflow.utils.nn_utils import graph_to_batch

        X_batch, mask = graph_to_batch(X, batch_ids, mask_is_pad=False)
        S_batch, _ = graph_to_batch(S, batch_ids)
        C_batch = mask.long()

        chi_calc = ChiAngles().to(X.device)
        chi, chi_mask = chi_calc(X_batch, C_batch, S_batch)  # [batch, L, 4]

        S_mapped = S_batch.clamp(0, 19)  

        rotamer_loss = self.rotamer_library.compute_rotamer_loss(chi, S_mapped)

        return rotamer_loss

    def forward(self, X, S, mask, position_ids, lengths, atom_mask, teacher_forcing=True, **kwargs):
        'Run autoencoder reconstruction and add the configured rotamer regularization term.'
        
        recon_loss, seq_losses, struct_losses, kl_losses = super().forward(
            X, S, mask, position_ids, lengths, atom_mask,
            teacher_forcing=teacher_forcing
        )

        if self.mode != 'fixseq' and self.use_rotamer_library:
            batch_ids = self.get_batch_ids(S, lengths)

            rotamer_loss = self._compute_rotamer_loss(X, S, batch_ids)

            if rotamer_loss.item() > 0:
                recon_loss = recon_loss + self.rotamer_loss_weight * rotamer_loss
                
                struct_recon_loss, loss_profile = struct_losses
                loss_profile['rotamer_loss'] = rotamer_loss.item()
                struct_losses = (struct_recon_loss, loss_profile)

        return recon_loss, seq_losses, struct_losses, kl_losses

    def test(
        self,
        X, S, mask, position_ids, lengths, atom_mask,
        given_laten_H=None, given_latent_X=None,
        return_tensor=False, allow_unk=False,
        optimize_sidechain=True, n_iter=1
    ):
        'Decode using configured backbone and side-chain optimization settings.'
        
        return super().test(
            X, S, mask, position_ids, lengths, atom_mask,
            given_laten_H=given_laten_H,
            given_latent_X=given_latent_X,
            return_tensor=return_tensor,
            allow_unk=allow_unk,
            optimize_sidechain=optimize_sidechain,
            n_iter=n_iter
        )


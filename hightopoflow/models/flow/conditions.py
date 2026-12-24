# -*- coding:utf-8 -*-
"""Shared cyclic-peptide conditions for Prompt/CFG training and sampling.

The 20-way amino-acid condition order is defined by ``data.format.VOCAB``.
Raw sequence tensors use block-vocabulary ids (including four special tokens);
they must never be used directly as indices into a 20-way condition vector.
"""
import random

import torch
import torch.nn.functional as F

from hightopoflow.data.format import VOCAB

NUM_AA_TYPES = len(VOCAB.amino_acid_symbols)
AA_VOCAB = dict(VOCAB.aa_symbol2condition_idx)  # backwards-compatible name
CONDITION_SCHEMA_VERSION = 2

def create_one_hot(aa_type, device=None, dtype=torch.float):
    """Create a 20-way condition vector from a symbol or condition id."""
    condition_idx = (
        VOCAB.symbol_to_condition_idx(aa_type)
        if isinstance(aa_type, str)
        else int(aa_type)
    )
    if not 0 <= condition_idx < NUM_AA_TYPES:
        raise ValueError(f'Invalid amino-acid condition id: {condition_idx}')
    return F.one_hot(
        torch.tensor(condition_idx, device=device),
        num_classes=NUM_AA_TYPES,
    ).to(dtype=dtype)

def vocab_ids_to_condition_indices(sequence):
    """Map raw block-vocabulary ids to dense condition ids.

    Non-amino-acid/special ids are returned as ``-1``. A pre-existing
    ``(..., 20)`` one-hot/probability tensor is also accepted.
    """
    if sequence is None:
        return None
    if sequence.dim() > 1:
        if sequence.shape[-1] != NUM_AA_TYPES:
            raise ValueError(
                f'Expected a {NUM_AA_TYPES}-way condition tensor, got '
                f'shape {tuple(sequence.shape)}'
            )
        return sequence.argmax(dim=-1)

    result = torch.full_like(sequence, -1, dtype=torch.long)
    for vocab_idx, condition_idx in VOCAB.aa_vocab2condition_idx.items():
        result[sequence == vocab_idx] = condition_idx
    return result

def sequence_to_condition_one_hot(sequence, mask=None):
    """Convert raw sequence ids to aligned 20-way one-hot vectors."""
    condition_ids = vocab_ids_to_condition_indices(sequence)
    valid = condition_ids >= 0
    if mask is not None:
        valid = valid & mask.bool()
    safe_ids = condition_ids.clamp_min(0)
    one_hot = F.one_hot(safe_ids, num_classes=NUM_AA_TYPES).float()
    return one_hot * valid.unsqueeze(-1).to(one_hot.dtype)

def _empty_condition(mask_generate, device):
    n_nodes = mask_generate.shape[0]
    return (
        torch.zeros(n_nodes, NUM_AA_TYPES, device=device),
        torch.zeros(2, 0, dtype=torch.long, device=device),
        torch.zeros(0, 1, device=device),
    )

def _batch_indices(mask_generate, batch_ids):
    if batch_ids.numel() == 0:
        return
    for batch_id in torch.unique(batch_ids, sorted=True):
        yield torch.where((batch_ids == batch_id) & mask_generate)[0]

def _append_bidirectional_edge(edges, attrs, first, second, distance):
    first, second = int(first), int(second)
    distance = float(distance)
    edges.extend(((first, second), (second, first)))
    attrs.extend(((distance,), (distance,)))

def _observed_distance(X, first, second, fallback):
    """Return the observed latent/CA-anchor distance for descriptive training."""
    if X is None:
        return float(fallback)
    coords = X[:, 0] if X.dim() == 3 else X
    return float(torch.linalg.vector_norm(coords[first] - coords[second]).detach())

def _finalize(atom_gt, edges, attrs):
    device = atom_gt.device
    if not edges:
        return (
            atom_gt,
            torch.zeros(2, 0, dtype=torch.long, device=device),
            torch.zeros(0, 1, device=device),
        )
    return (
        atom_gt,
        torch.tensor(edges, dtype=torch.long, device=device).t().contiguous(),
        torch.tensor(attrs, dtype=atom_gt.dtype, device=device),
    )

def condition1_cfg(mask_generate, batch_ids, S=None, device=None, tolerance=None, X=None):
    """Stapled condition: K@i/D@i+3 or K@i/E@i+4.

    With ``S`` present, an existing valid motif is selected and its observed
    distance is used. During sampling, a D/i+3 or E/i+4 motif is sampled and
    the shared 4.5 Angstrom target is used.
    """
    device = device or mask_generate.device
    atom_gt, _, _ = _empty_condition(mask_generate, device)
    edges, attrs = [], []
    condition_ids = vocab_ids_to_condition_indices(S)
    k_id, d_id, e_id = (AA_VOCAB[x] for x in ('K', 'D', 'E'))

    for indices in _batch_indices(mask_generate, batch_ids):
        if len(indices) < 4:
            continue
        selected = None
        if condition_ids is not None:
            seq = condition_ids[indices]
            candidates = []
            for i in range(len(seq) - 3):
                if int(seq[i]) == k_id and int(seq[i + 3]) == d_id:
                    candidates.append((i, i + 3, d_id))
            for i in range(len(seq) - 4):
                if int(seq[i]) == k_id and int(seq[i + 4]) == e_id:
                    candidates.append((i, i + 4, e_id))
            if candidates:
                selected = random.choice(candidates)
            else:
                continue
        else:
            options = [(d_id, 3)]
            if len(indices) >= 5:
                options.append((e_id, 4))
            partner_id, offset = random.choice(options)
            i = random.randrange(len(indices) - offset)
            selected = (i, i + offset, partner_id)

        i, j, partner_id = selected
        first, second = int(indices[i]), int(indices[j])
        atom_gt[first] = create_one_hot(k_id, device)
        atom_gt[second] = create_one_hot(partner_id, device)
        target = _observed_distance(X, first, second, 4.5)
        _append_bidirectional_edge(edges, attrs, first, second, target)

    return _finalize(atom_gt, edges, attrs)

def condition2_cfg(mask_generate, batch_ids, S=None, device=None, X=None):
    """Head-to-tail condition between the first and last generated residues."""
    device = device or mask_generate.device
    atom_gt, _, _ = _empty_condition(mask_generate, device)
    edges, attrs = [], []
    for indices in _batch_indices(mask_generate, batch_ids):
        if len(indices) < 2:
            continue
        first, last = int(indices[0]), int(indices[-1])
        target = _observed_distance(X, first, last, 3.8)
        _append_bidirectional_edge(edges, attrs, first, last, target)
    return _finalize(atom_gt, edges, attrs)

def condition3_cfg(mask_generate, batch_ids, S=None, device=None, X=None):
    """Disulfide condition: two non-adjacent Cys residues."""
    device = device or mask_generate.device
    atom_gt, _, _ = _empty_condition(mask_generate, device)
    edges, attrs = [], []
    condition_ids = vocab_ids_to_condition_indices(S)
    cys_id = AA_VOCAB['C']

    for indices in _batch_indices(mask_generate, batch_ids):
        if len(indices) < 4:
            continue
        if condition_ids is not None:
            local_cys = torch.where(condition_ids[indices] == cys_id)[0].tolist()
            pairs = [
                (i, j) for pos, i in enumerate(local_cys)
                for j in local_cys[pos + 1:] if j - i >= 2
            ]
            if not pairs:
                continue
            i, j = random.choice(pairs)
        else:
            i = random.randrange(len(indices) - 3)
            j = i + 3

        first, second = int(indices[i]), int(indices[j])
        atom_gt[first] = create_one_hot(cys_id, device)
        atom_gt[second] = create_one_hot(cys_id, device)
        target = _observed_distance(X, first, second, 3.8)
        _append_bidirectional_edge(edges, attrs, first, second, target)

    return _finalize(atom_gt, edges, attrs)

def condition4_cfg(mask_generate, batch_ids, S=None, device=None, X=None):
    """Bicycle condition: three non-adjacent Cys residues."""
    device = device or mask_generate.device
    atom_gt, _, _ = _empty_condition(mask_generate, device)
    edges, attrs = [], []
    condition_ids = vocab_ids_to_condition_indices(S)
    cys_id = AA_VOCAB['C']

    for indices in _batch_indices(mask_generate, batch_ids):
        if len(indices) < 13:
            continue
        if condition_ids is not None:
            local_cys = torch.where(condition_ids[indices] == cys_id)[0].tolist()
            triplets = []
            for a in range(len(local_cys)):
                for b in range(a + 1, len(local_cys)):
                    for c in range(b + 1, len(local_cys)):
                        i, j, k = local_cys[a], local_cys[b], local_cys[c]
                        if j - i >= 2 and k - j >= 2:
                            triplets.append((i, j, k))
            if not triplets:
                continue
            local_positions = random.choice(triplets)
        else:
            start = random.randrange(len(indices) - 12)
            local_positions = (start, start + 6, start + 12)

        positions = [int(indices[i]) for i in local_positions]
        for position in positions:
            atom_gt[position] = create_one_hot(cys_id, device)
        for first, second in (
            (positions[0], positions[1]),
            (positions[1], positions[2]),
            (positions[0], positions[2]),
        ):
            target = _observed_distance(X, first, second, 8.0)
            _append_bidirectional_edge(edges, attrs, first, second, target)

    return _finalize(atom_gt, edges, attrs)

_CONDITIONS = {
    'condition1': condition1_cfg,
    'stapled': condition1_cfg,
    'condition2': condition2_cfg,
    'head_to_tail': condition2_cfg,
    'condition3': condition3_cfg,
    'disulfide': condition3_cfg,
    'condition4': condition4_cfg,
    'bicycle': condition4_cfg,
}

def get_cfg_condition(condition_type):
    """Return a shared training/sampling condition function."""
    if condition_type is None or condition_type == 'null':
        return None
    try:
        return _CONDITIONS[condition_type]
    except KeyError as exc:
        raise ValueError(f'Unknown condition type: {condition_type}') from exc

class CFGConditionManager:
    """Apply the same condition implementation with optional CFG dropout."""

    def __init__(self, condition_type=None, cfg_dropout_prob=0.1):
        self.condition_type = condition_type
        self.condition_func = get_cfg_condition(condition_type)
        self.cfg_dropout_prob = cfg_dropout_prob

    def get_training_condition(self, mask_generate, batch_ids, S=None, device=None, X=None):
        if self.condition_func is None or random.random() < self.cfg_dropout_prob:
            return None, None, None, False
        atom_gt, edges, attrs = self.condition_func(
            mask_generate, batch_ids, S=S, device=device, X=X
        )
        is_conditioned = bool(edges.shape[1] or atom_gt.any())
        if not is_conditioned:
            return None, None, None, False
        return atom_gt, edges, attrs, True

    def get_sampling_condition(self, mask_generate, batch_ids, S=None, device=None, X=None):
        if self.condition_func is None:
            return None, None, None
        return self.condition_func(
            mask_generate, batch_ids, S=S, device=device, X=X
        )

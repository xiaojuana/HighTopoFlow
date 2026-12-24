# -*- coding:utf-8 -*-
"""Versioned checkpoint I/O with backwards compatibility."""
import os
import warnings
from copy import deepcopy

import torch
import yaml

from hightopoflow.utils import register as R

CHECKPOINT_FORMAT_VERSION = 2

def load_checkpoint_payload(path, map_location='cpu'):
    """Load safe state checkpoints first, falling back for legacy model pickles."""
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except Exception:
        return torch.load(path, map_location=map_location, weights_only=False)

def _discover_model_config(checkpoint_path):
    """Find the train_config.yaml adjacent to a versioned checkpoint."""
    checkpoint_dir = os.path.dirname(os.path.abspath(checkpoint_path))
    candidates = (
        os.path.join(os.path.dirname(checkpoint_dir), 'train_config.yaml'),
        os.path.join(checkpoint_dir, 'train_config.yaml'),
    )
    for candidate in candidates:
        if not os.path.isfile(candidate):
            continue
        with open(candidate, 'r', encoding='utf-8') as fin:
            config = yaml.safe_load(fin)
        if isinstance(config, dict) and isinstance(config.get('model'), dict):
            return config['model']
    return None

def _is_raw_state_dict(payload):
    return (
        isinstance(payload, dict)
        and payload
        and all(isinstance(key, str) for key in payload)
        and all(torch.is_tensor(value) for value in payload.values())
    )

def load_model_checkpoint(
        checkpoint_path,
        model_config=None,
        map_location='cpu',
        strict=True,
):
    """Load a model from v2, previous state-dict, or legacy full-model files."""
    payload = load_checkpoint_payload(checkpoint_path, map_location=map_location)
    if isinstance(payload, torch.nn.Module):
        flow = getattr(payload, 'flow_matching', None)
        if flow is not None and flow.__class__.__name__ == 'ConditionalFlowMatching':
            warnings.warn(
                'This legacy full-model Prompt/CFG checkpoint has no condition '
                'schema metadata and may use the incompatible pre-v2 amino-acid '
                'encoding. Use it only for historical comparison.',
                RuntimeWarning,
            )
            if not hasattr(flow, 'training_condition_type'):
                flow.training_condition_type = None
        return payload

    state_dict = None
    stored_config = None
    if isinstance(payload, dict) and 'model_state_dict' in payload:
        state_dict = payload['model_state_dict']
        stored_config = payload.get('model_config')
    elif isinstance(payload, dict) and 'state_dict' in payload:
        state_dict = payload['state_dict']
        stored_config = payload.get('model_config')
    elif _is_raw_state_dict(payload):
        state_dict = payload

    if state_dict is None:
        raise ValueError(
            f'Unsupported checkpoint payload in {checkpoint_path!r}: '
            f'{type(payload).__name__}'
        )

    resolved_config = stored_config or model_config or _discover_model_config(checkpoint_path)
    if not isinstance(resolved_config, dict) or 'class' not in resolved_config:
        raise ValueError(
            'A model configuration is required for a state-dict checkpoint. '
            'Use a v2 checkpoint containing model_config, pass model_config, '
            'or place train_config.yaml next to the checkpoint directory.'
        )

    if (
        resolved_config['class'] == 'HighTopoFlow'
        and isinstance(payload, dict)
        and payload.get('condition_schema_version') != 2
    ):
        warnings.warn(
            'This Prompt/CFG checkpoint predates condition schema v2 and was '
            'trained with incompatible amino-acid ids. Use it only for '
            'historical comparison; retraining or fine-tuning is required.',
            RuntimeWarning,
        )

    model = R.construct(deepcopy(resolved_config))
    try:
        model.load_state_dict(state_dict, strict=strict)
    except RuntimeError as exc:
        raise RuntimeError(
            f'Checkpoint architecture does not match model class '
            f'{resolved_config["class"]!r}: {checkpoint_path}'
        ) from exc
    return model

def checkpoint_model_config(checkpoint, fallback=None):
    """Return a copied model config suitable for storing in a checkpoint."""
    config = checkpoint.get('model_config') if isinstance(checkpoint, dict) else None
    return deepcopy(config or fallback)

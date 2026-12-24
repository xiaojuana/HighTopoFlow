# -*- coding:utf-8 -*-
'\n\nInherited numerical implementation with externally configurable options.'
import math
import torch

def get_adaptive_lambda(energy_lambda: float, t: float, schedule: str = 'constant') -> float:
    'Compute energy-guidance strength from integration progress and the requested schedule.'
    if schedule == 'constant':
        
        return energy_lambda

    elif schedule == 'increase':

        return energy_lambda * (t ** 2)

    elif schedule == 'decrease':

        return energy_lambda * ((1 - t) + 0.2)

    elif schedule == 'cosine':

        return energy_lambda * 0.5 * (1 + math.cos(math.pi * t))

    elif schedule == 'warmup':

        return energy_lambda * math.exp(-((t - 0.3) ** 2) / 0.2)

    else:
        return energy_lambda

def compute_energy_gradient(
    energy_func,
    X_t: torch.Tensor,
    centers: torch.Tensor,
    batch_ids: torch.Tensor,
    mask_generate: torch.Tensor,
    unnormalize_func,
    L: torch.Tensor = None,
    H_t: torch.Tensor = None,
    atom_gt: dict = None
) -> tuple:
    'Compute masked coordinate and sequence energy gradients, including optional repeated inner steps.'
    with torch.enable_grad():
        cur_X_state = X_t.clone().double()
        cur_X_state.requires_grad = True

        cur_H_state = None
        if H_t is not None:
            cur_H_state = H_t.clone().double()
            cur_H_state.requires_grad = True

        X_unnorm = unnormalize_func(
            cur_X_state,
            centers.double(),
            batch_ids,
            L.double() if L is not None else None
        )

        if cur_H_state is not None and atom_gt is not None:
            
            energy = energy_func(
                X=X_unnorm,
                H=cur_H_state,
                atom_gt=atom_gt,
                mask_generate=mask_generate,
                batch_ids=batch_ids
            )
            
            if not hasattr(compute_energy_gradient, '_debug_printed'):
                pass  # Constructor or sampling debug output removed.
                compute_energy_gradient._debug_printed = True
        else:
            
            energy = energy_func(
                X=X_unnorm,
                mask_generate=mask_generate,
                batch_ids=batch_ids
            )

        if cur_H_state is not None:
            grads = torch.autograd.grad(
                [energy],
                [cur_X_state, cur_H_state],
                create_graph=False,
                retain_graph=False,
                allow_unused=True
            )
            energy_grad_X = grads[0].float() if grads[0] is not None else torch.zeros_like(X_t)
            energy_grad_H = grads[1].float() if grads[1] is not None else torch.zeros_like(H_t)

            if not hasattr(compute_energy_gradient, '_grad_debug_printed'):
                grad_X_norm = energy_grad_X.norm().item()
                grad_H_norm = energy_grad_H.norm().item()
                pass  # Constructor or sampling debug output removed.
                pass  # Constructor or sampling debug output removed.
                compute_energy_gradient._grad_debug_printed = True
        else:
            energy_grad_X = torch.autograd.grad(
                [energy],
                [cur_X_state],
                create_graph=False,
                retain_graph=False
            )[0].float()
            energy_grad_H = None

    energy_grad_X[~mask_generate] = 0
    if energy_grad_H is not None:
        energy_grad_H[~mask_generate] = 0

    return energy_grad_X, energy_grad_H

def apply_energy_guidance(
    v_X: torch.Tensor,
    energy_func,
    X_t: torch.Tensor,
    centers: torch.Tensor,
    batch_ids: torch.Tensor,
    mask_generate: torch.Tensor,
    unnormalize_func,
    energy_lambda: float,
    t: float,
    L: torch.Tensor = None,
    lambda_schedule: str = 'constant',
    energy_steps: int = 1
) -> torch.Tensor:
    'Subtract the configured energy gradient from the coordinate velocity field.'
    if energy_func is None:
        return v_X

    adaptive_lambda = get_adaptive_lambda(energy_lambda, t, lambda_schedule)

    step_lambda = adaptive_lambda / energy_steps

    for _ in range(energy_steps):
        energy_grad = compute_energy_gradient(
            energy_func=energy_func,
            X_t=X_t,
            centers=centers,
            batch_ids=batch_ids,
            mask_generate=mask_generate,
            unnormalize_func=unnormalize_func,
            L=L
        )
        v_X = v_X - step_lambda * energy_grad

    return v_X

# ============================================================================

# ============================================================================


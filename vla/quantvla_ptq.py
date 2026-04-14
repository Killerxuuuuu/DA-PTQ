"""
quantvla_ptq.py

QuantVLA-style post-training quantization utilities for CogACT.
Implements selective quantization layout + ATM/OHB calibration without retraining.
"""

from __future__ import annotations

import copy
import hashlib
import math
import os
import re
import time
from types import MethodType
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from tqdm.auto import tqdm
except Exception:
    tqdm = None


@dataclass
class QuantVLAConfig:
    enable: bool = False
    llm_weight_bits: int = 4
    llm_act_bits: int = 8
    # DuQuant-style default: quantize core LLM attention/MLP linears, keep fragile heads/embeddings in float.
    llm_include_regex: str = r".*(q_proj|k_proj|v_proj|o_proj|out_proj|fc1|fc2|up_proj|down_proj|gate_proj).*"
    llm_exclude_regex: str = r"(?:^|\.)(vision|embed|lm_head|norm|ln|layernorm)(?:\.|$)"
    dit_mlp_weight_bits: int = 4
    dit_mlp_act_bits: int = 8
    # Keep boundary DiT blocks in float to reduce endpoint action degradation.
    dit_skip_first_blocks: int = 1
    dit_skip_last_blocks: int = 2
    # Use RTN by default for a fast, stable W4A8 baseline.
    weight_scale_mode: str = "rtn"
    weight_mse_chunk_rows: int = 256
    act_percentile: float = 99.9
    act_calib_batches: int = 64
    enable_runtime_act_quant_inference: bool = True
    # Optional DuQuant-style pre-transform path: x -> x P R_in, W -> R_out W P R_in.
    pre_rotate_enable: bool = False
    pre_rotate_permute: bool = True
    pre_rotate_rin: bool = True
    pre_rotate_rout: bool = False
    pre_rotate_rout_mode: str = "restore"  # restore | propagate | off
    pre_rotate_block_size: int = 16
    pre_rotate_block_out_size: int = 16
    pre_rotate_lambda_smooth: float = 0.15
    pre_rotate_svd_device: str = "cpu"  # cpu | cuda | auto
    pre_rotate_cache_enable: bool = True
    pre_rotate_cache_dir: str = ".cache/quantvla_pre_rotate"
    progress_bar: bool = True
    calibrate_steps: int = 128
    spatial_balanced_calibration: bool = False
    spatial_balance_bins: int = 4
    spatial_balance_warmup_steps: int = 64
    spatial_balance_action_timestep: int = 0
    calibration_seed: int = 3407
    repeated_diffusion_steps: int = 1
    atm_enable: bool = True
    ohb_enable: bool = True
    atm_alpha_min: float = 0.5
    atm_alpha_max: float = 2.0
    atm_neutral_threshold: float = 0.02
    ohb_beta_min: float = 0.5
    ohb_beta_max: float = 2.0
    ohb_log_clamp: float = 0.30
    ohb_neutral_threshold: float = 0.02
    # Optional LV->Action affine compensation for condition projection moments.
    lvc_affine_enable: bool = False
    lvc_affine_include_regex: str = r"(?:^|\.)action_model\.net\.z_embedder\.linear$"
    lvc_affine_scale_min: float = 0.5
    lvc_affine_scale_max: float = 2.0
    lvc_affine_shift_max: float = 3.0
    lvc_affine_neutral_scale_threshold: float = 0.02
    # Lightweight VL->A compensation: per-group affine with shrinkage.
    lvc_affine_group_size: int = 1
    lvc_affine_group_shrink: float = 1.0
    lvc_affine_dense_enable: bool = False
    lvc_affine_dense_ridge: float = 1e-4
    lvc_affine_dense_min_eig: float = 1e-6
    lvc_affine_dense_max_dim: int = 2048
    lvc_affine_dense_weight_gain: float = 1.0
    lvc_affine_dense_feature_lambda: float = 1.0
    lvc_affine_dense_identity_lambda: float = 8.0
    lvc_affine_dense_solver_rcond: float = 1e-3
    lvc_affine_dense_structure: str = "lowrank"  # full | blockdiag | lowrank | blockdiag_lowrank
    lvc_affine_dense_block_size: int = 64
    lvc_affine_dense_rank: int = 8
    lvc_affine_dense_delta_clip: float = 0.25
    lvc_affine_dense_fp16_bypass_enable: bool = True
    lvc_affine_dense_fp16_bypass_rank: int = 8
    lvc_affine_dense_fp16_bypass_dtype: str = "float16"  # float16 | bfloat16 | float32
    physical_sensitivity_enable: bool = False
    physical_sensitivity_probe_steps: int = 8
    physical_sensitivity_scope: str = "all"  # all | llm | dit_mlp
    physical_sensitivity_high_bit_ratio: float = 0.20
    physical_sensitivity_high_weight_bits: int = 8
    physical_sensitivity_low_weight_bits: int = 4
    physical_sensitivity_action_timestep: int = 0
    physical_sensitivity_joint_dims: int = 7
    physical_sensitivity_fk_link_lengths: str = "0.35,0.30,0.25,0.20,0.15,0.10,0.08"
    physical_sensitivity_damping: float = 1e-3
    physical_sensitivity_translation_weight: float = 1.0
    physical_sensitivity_rotation_weight: float = 0.35
    physical_sensitivity_gain: float = 1.0
    eps: float = 1e-6

    @classmethod
    def from_dict(cls, cfg: Optional[Dict[str, Any]]) -> "QuantVLAConfig":
        if cfg is None:
            return cls()
        valid_keys = set(cls.__dataclass_fields__.keys())
        return cls(**{k: v for k, v in dict(cfg).items() if k in valid_keys})

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _normalize_weight_scale_mode(mode: str) -> str:
    mode_str = str(mode).strip().lower()
    if mode_str in {"mse", "mse_grid", "grid"}:
        return "mse"
    if mode_str in {"rtn", "max", "maxabs", "nearest", "round_to_nearest", "symmetric"}:
        return "rtn"
    # Default unknown modes to RTN to keep behavior explicit and deterministic.
    return "rtn"


def _is_attention_qkvo_projection(module_name: str) -> bool:
    return bool(
        re.search(
            r"(?:^|\.)(q_proj|k_proj|v_proj|o_proj|out_proj)(?:\.|$)",
            str(module_name),
        )
    )


def _is_lvc_affine_target_module(module_name: str, include_regex: str) -> bool:
    pattern = str(include_regex).strip()
    if len(pattern) == 0:
        return False
    try:
        return bool(re.search(pattern, str(module_name)))
    except re.error:
        return False


def _iter_lvc_affine_target_modules(
    cogact_model: nn.Module,
    include_regex: str,
) -> Iterator[Tuple[str, nn.Module]]:
    for module_name, module in cogact_model.named_modules():
        if not isinstance(module, (nn.Linear, PTQLinear)):
            continue
        if not _is_lvc_affine_target_module(module_name, include_regex):
            continue
        yield module_name, module


def _parse_lvc_bypass_dtype(dtype_name: str) -> torch.dtype:
    name = str(dtype_name).strip().lower()
    if name in {"fp16", "float16", "half"}:
        return torch.float16
    if name in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if name in {"fp32", "float32", "single"}:
        return torch.float32
    return torch.float16


def _factorize_dense_delta_low_rank(matrix: torch.Tensor, rank: int) -> Tuple[torch.Tensor, torch.Tensor]:
    transform = torch.as_tensor(matrix, dtype=torch.float32)
    if transform.ndim != 2 or transform.shape[0] != transform.shape[1]:
        return torch.empty((0, 0), dtype=torch.float32), torch.empty((0, 0), dtype=torch.float32)

    out_dim = int(transform.shape[0])
    keep_rank = max(0, min(int(rank), out_dim))
    if keep_rank <= 0:
        return torch.empty((out_dim, 0), dtype=torch.float32), torch.empty((out_dim, 0), dtype=torch.float32)

    eye = torch.eye(out_dim, dtype=torch.float32, device=transform.device)
    delta = transform - eye
    if (not bool(torch.isfinite(delta).all())) or float(delta.abs().amax().item()) <= 0.0:
        return torch.empty((out_dim, 0), dtype=torch.float32), torch.empty((out_dim, 0), dtype=torch.float32)

    try:
        u, s, vh = torch.linalg.svd(delta.to(torch.float64), full_matrices=False)
    except Exception:
        return torch.empty((out_dim, 0), dtype=torch.float32), torch.empty((out_dim, 0), dtype=torch.float32)

    r = min(keep_rank, int(s.numel()))
    if r <= 0:
        return torch.empty((out_dim, 0), dtype=torch.float32), torch.empty((out_dim, 0), dtype=torch.float32)

    s_keep = s[:r]
    valid = s_keep > 1e-10
    if not bool(torch.any(valid)):
        return torch.empty((out_dim, 0), dtype=torch.float32), torch.empty((out_dim, 0), dtype=torch.float32)

    u_keep = u[:, :r][:, valid]
    s_keep = s_keep[valid]
    vh_keep = vh[:r, :][valid, :]

    left = (u_keep * s_keep.unsqueeze(0)).to(torch.float32)
    right = vh_keep.transpose(0, 1).to(torch.float32)
    return left, right


def _install_lvc_dense_low_rank_bypass_(
    module: "PTQLinear",
    matrix: torch.Tensor,
    shift: torch.Tensor,
    rank: int,
    dtype_name: str,
) -> bool:
    transform = torch.as_tensor(matrix, dtype=torch.float32)
    shift_vec = torch.as_tensor(shift, dtype=torch.float32).flatten()
    if transform.ndim != 2 or transform.shape[0] != transform.shape[1]:
        return False
    if shift_vec.numel() != int(transform.shape[0]):
        return False
    if not bool(torch.isfinite(transform).all()) or not bool(torch.isfinite(shift_vec).all()):
        return False
    if int(module.out_features) != int(transform.shape[0]):
        return False

    left, right = _factorize_dense_delta_low_rank(transform, rank=rank)
    return module.set_lvc_dense_bypass_(
        left=left,
        right=right,
        shift=shift_vec,
        bypass_dtype=_parse_lvc_bypass_dtype(dtype_name),
    )


def _fold_output_affine_into_linear_(module: nn.Module, scale: torch.Tensor, shift: torch.Tensor) -> bool:
    scale_vec = torch.as_tensor(scale, dtype=torch.float32).flatten()
    shift_vec = torch.as_tensor(shift, dtype=torch.float32).flatten()
    if scale_vec.numel() == 0 or shift_vec.numel() == 0:
        return False
    if scale_vec.numel() != shift_vec.numel():
        return False

    if isinstance(module, PTQLinear):
        if module.out_features != int(scale_vec.numel()):
            return False
        with torch.no_grad():
            module.clear_lvc_dense_bypass_()
            scale_cpu = scale_vec.to(device="cpu", dtype=torch.float32)
            shift_cpu = shift_vec.to(device="cpu", dtype=torch.float32)

            module.weight_master.mul_(scale_cpu[:, None])

            if module.bias_master is not None:
                module.bias_master.mul_(scale_cpu).add_(shift_cpu)
            elif module.bias is not None:
                scale_dev = scale_vec.to(device=module.bias.device, dtype=module.bias.dtype)
                shift_dev = shift_vec.to(device=module.bias.device, dtype=module.bias.dtype)
                module.bias.mul_(scale_dev).add_(shift_dev)
            elif bool(torch.any(shift_cpu.abs() > 1e-8)):
                return False

            module.requantize_weights_()
        return True

    if isinstance(module, nn.Linear):
        if module.out_features != int(scale_vec.numel()):
            return False
        with torch.no_grad():
            scale_w = scale_vec.to(device=module.weight.device, dtype=module.weight.dtype).view(-1, 1)
            module.weight.mul_(scale_w)

            if module.bias is not None:
                scale_b = scale_vec.to(device=module.bias.device, dtype=module.bias.dtype)
                shift_b = shift_vec.to(device=module.bias.device, dtype=module.bias.dtype)
                module.bias.mul_(scale_b).add_(shift_b)
            elif bool(torch.any(shift_vec.abs() > 1e-8)):
                return False
        return True

    return False


def _fold_output_dense_affine_into_linear_(module: nn.Module, matrix: torch.Tensor, shift: torch.Tensor) -> bool:
    transform = torch.as_tensor(matrix, dtype=torch.float32)
    shift_vec = torch.as_tensor(shift, dtype=torch.float32).flatten()
    if transform.ndim != 2 or transform.shape[0] != transform.shape[1]:
        return False
    if transform.shape[0] == 0:
        return False
    if shift_vec.numel() != int(transform.shape[0]):
        return False
    if not bool(torch.isfinite(transform).all()) or not bool(torch.isfinite(shift_vec).all()):
        return False

    out_dim = int(transform.shape[0])

    if isinstance(module, PTQLinear):
        if int(module.out_features) != out_dim:
            return False

        use_bypass = bool(getattr(module, "lvc_dense_bypass_request_enable", False))
        if use_bypass:
            bypass_rank = int(getattr(module, "lvc_dense_bypass_request_rank", 8))
            bypass_dtype = str(getattr(module, "lvc_dense_bypass_request_dtype", "float16"))
            installed = _install_lvc_dense_low_rank_bypass_(
                module,
                matrix=transform,
                shift=shift_vec,
                rank=bypass_rank,
                dtype_name=bypass_dtype,
            )
            if installed:
                return True

        with torch.no_grad():
            module.clear_lvc_dense_bypass_()
            transform_cpu = transform.to(device="cpu", dtype=torch.float32)
            shift_cpu = shift_vec.to(device="cpu", dtype=torch.float32)
            new_weight_master = transform_cpu.transpose(0, 1) @ module.weight_master
            module.weight_master.copy_(new_weight_master)

            if module.bias_master is not None:
                new_bias_master = (module.bias_master @ transform_cpu) + shift_cpu
                module.bias_master.copy_(new_bias_master)
            elif module.bias is not None:
                transform_dev = transform.to(device=module.bias.device, dtype=module.bias.dtype)
                shift_dev = shift_vec.to(device=module.bias.device, dtype=module.bias.dtype)
                new_bias = (module.bias @ transform_dev) + shift_dev
                module.bias.copy_(new_bias)
            elif bool(torch.any(shift_cpu.abs() > 1e-8)):
                return False

            module.requantize_weights_()
        return True

    if isinstance(module, nn.Linear):
        if int(module.out_features) != out_dim:
            return False

        with torch.no_grad():
            transform_dev = transform.to(device=module.weight.device, dtype=module.weight.dtype)
            new_weight = transform_dev.transpose(0, 1) @ module.weight
            module.weight.copy_(new_weight)

            if module.bias is not None:
                shift_dev = shift_vec.to(device=module.bias.device, dtype=module.bias.dtype)
                transform_bias = transform.to(device=module.bias.device, dtype=module.bias.dtype)
                new_bias = (module.bias @ transform_bias) + shift_dev
                module.bias.copy_(new_bias)
            elif bool(torch.any(shift_vec.abs() > 1e-8)):
                return False
        return True

    return False


def _symmetrize_matrix(matrix: torch.Tensor) -> torch.Tensor:
    return 0.5 * (matrix + matrix.transpose(0, 1))


def _matrix_sqrt_and_invsqrt(matrix: torch.Tensor, min_eig: float) -> Tuple[torch.Tensor, torch.Tensor]:
    sym = _symmetrize_matrix(matrix.to(torch.float64))
    eigvals, eigvecs = torch.linalg.eigh(sym)
    eigvals = eigvals.clamp(min=float(min_eig))

    sqrt_vals = eigvals.sqrt()
    inv_sqrt_vals = torch.reciprocal(sqrt_vals)

    sqrt_matrix = (eigvecs * sqrt_vals.unsqueeze(0)) @ eigvecs.transpose(0, 1)
    inv_sqrt_matrix = (eigvecs * inv_sqrt_vals.unsqueeze(0)) @ eigvecs.transpose(0, 1)
    return sqrt_matrix.to(torch.float32), inv_sqrt_matrix.to(torch.float32)


def _project_block_diagonal(matrix: torch.Tensor, block_size: int) -> torch.Tensor:
    data = torch.as_tensor(matrix, dtype=torch.float32)
    if data.ndim != 2 or data.shape[0] != data.shape[1]:
        return data

    dim = int(data.shape[0])
    blk = max(1, int(block_size))
    if blk >= dim:
        return data

    projected = torch.zeros_like(data)
    for start in range(0, dim, blk):
        end = min(dim, start + blk)
        projected[start:end, start:end] = data[start:end, start:end]
    return projected


def _project_low_rank_identity_delta(matrix: torch.Tensor, rank: int) -> torch.Tensor:
    data = torch.as_tensor(matrix, dtype=torch.float32)
    if data.ndim != 2 or data.shape[0] != data.shape[1]:
        return data

    dim = int(data.shape[0])
    keep_rank = max(0, int(rank))
    eye = torch.eye(dim, dtype=torch.float32)
    if keep_rank <= 0:
        return eye
    if keep_rank >= dim:
        return data

    try:
        delta = (data - eye).to(torch.float64)
        u, s, vh = torch.linalg.svd(delta, full_matrices=False)
        r = min(keep_rank, int(s.numel()))
        if r <= 0:
            return eye
        delta_lr = (u[:, :r] * s[:r].unsqueeze(0)) @ vh[:r, :]
        return (eye.to(torch.float64) + delta_lr).to(torch.float32)
    except Exception:
        return data


def _clip_dense_affine_delta(matrix: torch.Tensor, delta_clip: float) -> torch.Tensor:
    data = torch.as_tensor(matrix, dtype=torch.float32)
    if data.ndim != 2 or data.shape[0] != data.shape[1]:
        return data

    clip_value = max(0.0, float(delta_clip))
    if clip_value <= 0.0:
        return data

    dim = int(data.shape[0])
    eye = torch.eye(dim, dtype=torch.float32)
    delta = (data - eye).clamp(min=-clip_value, max=clip_value)
    return eye + delta


def _solve_weighted_identity_prior_dense_affine(
    quant_cov: torch.Tensor,
    teacher_cov: torch.Tensor,
    anchor_matrix: torch.Tensor,
    weight_vec: torch.Tensor,
    ridge: float,
    feature_lambda: float,
    identity_lambda: float,
    solver_rcond: float,
) -> torch.Tensor:
    q_cov = torch.as_tensor(quant_cov, dtype=torch.float64)
    t_cov = torch.as_tensor(teacher_cov, dtype=torch.float64)
    anchor = torch.as_tensor(anchor_matrix, dtype=torch.float64)
    weights = torch.as_tensor(weight_vec, dtype=torch.float64).flatten()

    dim = int(q_cov.shape[0])
    eye = torch.eye(dim, dtype=torch.float64)
    if weights.numel() != dim:
        weights = torch.ones(dim, dtype=torch.float64)

    row_weights = weights.view(-1, 1)
    q_weighted = q_cov * row_weights
    t_weighted = t_cov * row_weights

    lhs = q_weighted.transpose(0, 1) @ q_weighted
    rhs = q_weighted.transpose(0, 1) @ t_weighted

    ridge_term = max(0.0, float(ridge))
    feature_term = max(0.0, float(feature_lambda))
    identity_term = max(0.0, float(identity_lambda))

    if ridge_term > 0.0:
        lhs = lhs + ridge_term * eye
    if feature_term > 0.0:
        lhs = lhs + feature_term * eye
        rhs = rhs + feature_term * anchor
    if identity_term > 0.0:
        lhs = lhs + identity_term * eye
        rhs = rhs + identity_term * eye

    try:
        solution = torch.linalg.lstsq(lhs, rhs).solution
    except Exception:
        rcond_value = max(1e-8, float(solver_rcond))
        solution = torch.linalg.pinv(lhs, rcond=rcond_value) @ rhs

    if not bool(torch.isfinite(solution).all()):
        rcond_value = max(1e-8, float(solver_rcond))
        solution = torch.linalg.pinv(lhs, rcond=rcond_value) @ rhs

    return solution.to(torch.float32)


def _extract_dit_block_index(module_name: str) -> Optional[int]:
    match = re.search(r"(?:^|\.)(?:blocks|layers)\.(\d+)(?:\.|$)", str(module_name))
    if match is None:
        return None
    try:
        return int(match.group(1))
    except Exception:
        return None


def _infer_dit_mlp_block_count(dit_module: nn.Module) -> Optional[int]:
    max_index = -1
    for name, module in dit_module.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if not (name.endswith(".mlp.fc1") or name.endswith(".mlp.fc2")):
            continue
        block_index = _extract_dit_block_index(name)
        if block_index is None:
            continue
        if block_index > max_index:
            max_index = block_index

    if max_index < 0:
        return None
    return max_index + 1


def _symmetric_quant_dequant(
    tensor: torch.Tensor,
    num_bits: int,
    clip_abs: Optional[torch.Tensor] = None,
    per_channel: bool = False,
    channel_dim: int = 0,
) -> torch.Tensor:
    if num_bits >= 16 or not torch.is_floating_point(tensor) or tensor.numel() == 0:
        return tensor

    data = tensor.float()
    if clip_abs is None:
        if per_channel and data.ndim > 1:
            reduce_dims = tuple(dim for dim in range(data.ndim) if dim != channel_dim)
            clip_abs = data.detach().abs().amax(dim=reduce_dims, keepdim=True).clamp(min=1e-8)
        else:
            clip_abs = data.detach().abs().amax().clamp(min=1e-8)
    else:
        clip_abs = clip_abs.to(device=data.device, dtype=data.dtype).clamp(min=1e-8)

    qmax = float((1 << (int(num_bits) - 1)) - 1)
    scale = clip_abs / max(qmax, 1.0)
    quant = torch.round((data / scale).clamp(min=-qmax - 1.0, max=qmax)) * scale
    return quant.to(dtype=tensor.dtype)


def _compute_mse_scales_per_outchannel(
    weight_2d: torch.Tensor,
    num_bits: int,
    chunk_rows: int = 256,
) -> torch.Tensor:
    """DuQuant-style tiny-grid MSE scale search, chunked to avoid OOM.

    Args:
        weight_2d: [out_features, in_features] float tensor.
        num_bits: quantization bits.
        chunk_rows: rows per chunk in the MSE search.
    """
    if num_bits >= 16 or weight_2d.numel() == 0:
        return torch.ones(weight_2d.shape[0], device=weight_2d.device, dtype=weight_2d.dtype)

    w = weight_2d.to(torch.float32)
    out_features = w.shape[0]
    qmax = float((1 << (int(num_bits) - 1)) - 1)
    alphas = torch.tensor([0.5, 0.75, 1.0, 1.25, 1.5], device=w.device, dtype=w.dtype)

    best_scales = torch.empty(out_features, device=w.device, dtype=w.dtype)
    step = max(1, int(chunk_rows))

    for start in range(0, out_features, step):
        end = min(start + step, out_features)
        block = w[start:end]  # [C, I]

        max_abs = block.detach().abs().amax(dim=1).clamp(min=1e-8)
        base = max_abs / max(qmax, 1.0)
        scales = (base[:, None] / alphas[None, :]).clamp(min=1e-8)  # [C, 5]

        block_exp = block[:, None, :]  # [C, 1, I]
        scales_exp = scales[:, :, None]  # [C, 5, I]

        quant = torch.round((block_exp / scales_exp).clamp(min=-qmax - 1.0, max=qmax)) * scales_exp
        mse = ((quant - block_exp) ** 2).mean(dim=2)  # [C, 5]
        idx = torch.argmin(mse, dim=1)

        row_ids = torch.arange(end - start, device=w.device)
        best_scales[start:end] = scales[row_ids, idx]

    return best_scales


def _zigzag_permutation(energy: torch.Tensor) -> torch.Tensor:
    order = torch.argsort(energy, descending=True)
    n = int(order.numel())
    if n <= 1:
        return order.to(dtype=torch.long)

    perm = torch.empty(n, dtype=torch.long, device=order.device)
    left, right = 0, n - 1
    for idx in range(n):
        if idx % 2 == 0:
            perm[idx] = order[left]
            left += 1
        else:
            perm[idx] = order[right]
            right -= 1
    return perm


def _svd_orthogonal_basis(
    matrix_2d: torch.Tensor,
    width: int,
    svd_device: Optional[torch.device] = None,
) -> torch.Tensor:
    if width <= 0:
        return torch.zeros((0, 0), dtype=torch.float32)

    device = svd_device or torch.device("cpu")

    def _run_svd(target_device: torch.device) -> torch.Tensor:
        data = matrix_2d.detach().to(device=target_device, dtype=torch.float32)
        u, _, _ = torch.linalg.svd(data, full_matrices=True)
        return u.detach().to(device="cpu", dtype=torch.float32)

    try:
        u = _run_svd(device)
    except Exception:
        if device.type != "cpu":
            try:
                u = _run_svd(torch.device("cpu"))
            except Exception:
                return torch.eye(width, dtype=torch.float32)
        else:
            return torch.eye(width, dtype=torch.float32)

    if u.shape[0] != width:
        return torch.eye(width, dtype=torch.float32)
    if u.shape[1] < width:
        pad = torch.zeros((width, width - u.shape[1]), dtype=u.dtype)
        u = torch.cat([u, pad], dim=1)
    return u[:, :width].to(dtype=torch.float32)


def _safe_cache_name(name: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9_.-]", "_", str(name))
    return normalized.strip("._") or "module"


def _weight_signature(weight_cpu: torch.Tensor) -> str:
    if weight_cpu.numel() == 0:
        return "empty"

    flat = weight_cpu.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
    sample_count = min(128, int(flat.numel()))
    if sample_count <= 0:
        return "empty"

    head = flat[: sample_count // 2]
    tail = flat[-(sample_count - head.numel()) :]
    summary = torch.tensor(
        [
            float(flat.mean().item()),
            float(flat.std(unbiased=False).item()),
            float(flat.abs().amax().item()),
        ],
        dtype=torch.float32,
    )
    signature_tensor = torch.cat([head, tail, summary], dim=0).contiguous()
    return hashlib.sha1(signature_tensor.numpy().tobytes()).hexdigest()[:16]


class PTQLinear(nn.Linear):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        weight_bits: int = 4,
        act_bits: int = 8,
        weight_scale_mode: str = "rtn",
        weight_mse_chunk_rows: int = 256,
        act_percentile: float = 99.9,
        act_calib_batches: int = 64,
        pre_rotate_enable: bool = False,
        pre_rotate_permute: bool = True,
        pre_rotate_rin: bool = True,
        pre_rotate_rout: bool = False,
        pre_rotate_rout_mode: str = "restore",
        pre_rotate_block_size: int = 16,
        pre_rotate_block_out_size: int = 16,
        pre_rotate_lambda_smooth: float = 0.15,
        pre_rotate_svd_device: str = "cpu",
        pre_rotate_cache_enable: bool = True,
        pre_rotate_cache_dir: str = ".cache/quantvla_pre_rotate",
        module_name: str = "",
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        self.weight_bits = max(2, int(weight_bits))
        self.act_bits = max(2, int(act_bits))
        self.weight_scale_mode = _normalize_weight_scale_mode(weight_scale_mode)
        self.weight_mse_chunk_rows = max(1, int(weight_mse_chunk_rows))
        self.act_percentile = float(act_percentile)
        self.act_calib_batches = max(1, int(act_calib_batches))

        self.pre_rotate_enable = bool(pre_rotate_enable)
        self.pre_rotate_permute = bool(pre_rotate_permute)
        self.pre_rotate_rin = bool(pre_rotate_rin)
        self.pre_rotate_rout = bool(pre_rotate_rout)
        self.pre_rotate_rout_mode = str(pre_rotate_rout_mode).lower()
        if self.pre_rotate_rout_mode not in {"restore", "propagate", "off"}:
            self.pre_rotate_rout_mode = "restore"
        self.pre_rotate_block_size = max(1, int(pre_rotate_block_size))
        self.pre_rotate_block_out_size = max(1, int(pre_rotate_block_out_size))
        self.pre_rotate_lambda_smooth = max(0.0, float(pre_rotate_lambda_smooth))
        self.pre_rotate_svd_device = str(pre_rotate_svd_device).lower()
        if self.pre_rotate_svd_device not in {"cpu", "cuda", "auto"}:
            self.pre_rotate_svd_device = "cpu"
        self.pre_rotate_cache_enable = bool(pre_rotate_cache_enable)
        self.pre_rotate_cache_dir = str(pre_rotate_cache_dir)

        self.module_name = module_name

        self.register_buffer("weight_master", torch.zeros(self.weight.shape, dtype=torch.float32, device="cpu"))
        if self.bias is not None:
            self.register_buffer("bias_master", torch.zeros(self.bias.shape, dtype=torch.float32, device="cpu"))
        else:
            self.bias_master = None

        self.register_buffer("act_absmax", torch.zeros((), dtype=torch.float32, device=self.weight.device))
        self.register_buffer("act_channel_absmax", torch.zeros(self.in_features, dtype=torch.float32, device=self.weight.device))
        self.register_buffer("act_obs_batches", torch.zeros((), dtype=torch.int32, device=self.weight.device))
        self.register_buffer("act_scale_ready", torch.zeros((), dtype=torch.bool, device=self.weight.device))
        self.register_buffer("folded_output_scale", torch.ones((), dtype=torch.float32, device=self.weight.device))
        self.register_buffer("pre_rotate_perm", torch.empty(0, dtype=torch.long, device=self.weight.device))
        self.register_buffer("adaptive_weight_bits", torch.zeros(self.out_features, dtype=torch.int16, device=self.weight.device))
        self.register_buffer("adaptive_weight_bits_enabled", torch.zeros((), dtype=torch.bool, device=self.weight.device))
        self.register_buffer("adaptive_weight_bits", torch.zeros(self.out_features, dtype=torch.int16, device=self.weight.device))
        self.register_buffer("adaptive_weight_bits_enabled", torch.zeros((), dtype=torch.bool, device=self.weight.device))
        self.register_buffer("lvc_bypass_left", torch.empty((self.out_features, 0), dtype=torch.float16, device=self.weight.device))
        self.register_buffer("lvc_bypass_right", torch.empty((self.out_features, 0), dtype=torch.float16, device=self.weight.device))
        self.register_buffer("lvc_bypass_shift", torch.zeros(self.out_features, dtype=torch.float32, device=self.weight.device))
        self.register_buffer("lvc_bypass_enabled", torch.zeros((), dtype=torch.bool, device=self.weight.device))

        self.lvc_dense_bypass_request_enable: bool = False
        self.lvc_dense_bypass_request_rank: int = 8
        self.lvc_dense_bypass_request_dtype: str = "float16"
        self.lvc_dense_bypass_runtime_enable: bool = True

        self._rin_block_indices: List[int] = []
        self._rout_block_indices: List[int] = []
        self.pre_rotate_cache_hit: bool = False
        self.pre_rotate_cache_path: str = ""

        self.observe_acts = False
        self.runtime_act_quant = False

    def _keep_master_buffers_on_cpu_(self) -> None:
        # Master copies are only used for occasional requantization; keeping them on CPU
        # avoids duplicating large LLM weights in GPU memory.
        weight_master = self._buffers.get("weight_master", None)
        if torch.is_tensor(weight_master):
            self._buffers["weight_master"] = weight_master.to(device="cpu", dtype=torch.float32)

        bias_master = self._buffers.get("bias_master", None)
        if torch.is_tensor(bias_master):
            self._buffers["bias_master"] = bias_master.to(device="cpu", dtype=torch.float32)

    def _apply(self, fn):
        # Prevent transient GPU spikes: keep master copies out of nn.Module._apply
        # traversal so `.to("cuda")` does not momentarily copy them to GPU.
        weight_master = self._buffers.pop("weight_master", None)
        bias_master = self._buffers.pop("bias_master", None)

        try:
            module = super()._apply(fn)
        finally:
            if torch.is_tensor(weight_master):
                self._buffers["weight_master"] = weight_master.to(device="cpu", dtype=torch.float32)
            elif weight_master is not None:
                self._buffers["weight_master"] = weight_master

            if torch.is_tensor(bias_master):
                self._buffers["bias_master"] = bias_master.to(device="cpu", dtype=torch.float32)
            elif bias_master is not None:
                self._buffers["bias_master"] = bias_master

        self._keep_master_buffers_on_cpu_()
        return module

    @classmethod
    def from_linear(
        cls,
        source_linear: nn.Linear,
        weight_bits: int = 4,
        act_bits: int = 8,
        weight_scale_mode: str = "rtn",
        weight_mse_chunk_rows: int = 256,
        act_percentile: float = 99.9,
        act_calib_batches: int = 64,
        pre_rotate_enable: bool = False,
        pre_rotate_permute: bool = True,
        pre_rotate_rin: bool = True,
        pre_rotate_rout: bool = False,
        pre_rotate_rout_mode: str = "restore",
        pre_rotate_block_size: int = 16,
        pre_rotate_block_out_size: int = 16,
        pre_rotate_lambda_smooth: float = 0.15,
        pre_rotate_svd_device: str = "cpu",
        pre_rotate_cache_enable: bool = True,
        pre_rotate_cache_dir: str = ".cache/quantvla_pre_rotate",
        module_name: str = "",
    ) -> "PTQLinear":
        module = cls(
            in_features=source_linear.in_features,
            out_features=source_linear.out_features,
            bias=(source_linear.bias is not None),
            weight_bits=weight_bits,
            act_bits=act_bits,
            weight_scale_mode=weight_scale_mode,
            weight_mse_chunk_rows=weight_mse_chunk_rows,
            act_percentile=act_percentile,
            act_calib_batches=act_calib_batches,
            pre_rotate_enable=pre_rotate_enable,
            pre_rotate_permute=pre_rotate_permute,
            pre_rotate_rin=pre_rotate_rin,
            pre_rotate_rout=pre_rotate_rout,
            pre_rotate_rout_mode=pre_rotate_rout_mode,
            pre_rotate_block_size=pre_rotate_block_size,
            pre_rotate_block_out_size=pre_rotate_block_out_size,
            pre_rotate_lambda_smooth=pre_rotate_lambda_smooth,
            pre_rotate_svd_device=pre_rotate_svd_device,
            pre_rotate_cache_enable=pre_rotate_cache_enable,
            pre_rotate_cache_dir=pre_rotate_cache_dir,
            module_name=module_name,
            device=source_linear.weight.device,
            dtype=source_linear.weight.dtype,
        )
        module.weight_master.copy_(source_linear.weight.detach().float().cpu())
        if module.bias is not None and module.bias_master is not None:
            module.bias_master.copy_(source_linear.bias.detach().float().cpu())
        module._initialize_pre_rotate_from_weight_(module.weight_master)
        module.requantize_weights_()
        module._keep_master_buffers_on_cpu_()
        module.requires_grad_(False)
        return module

    def set_activation_observer(self, enabled: bool) -> None:
        self.observe_acts = bool(enabled)

    def set_runtime_act_quantization(self, enabled: bool) -> None:
        self.runtime_act_quant = bool(enabled)

    def clear_lvc_dense_bypass_(self) -> None:
        self._buffers["lvc_bypass_left"] = torch.empty((self.out_features, 0), dtype=torch.float16, device=self.weight.device)
        self._buffers["lvc_bypass_right"] = torch.empty((self.out_features, 0), dtype=torch.float16, device=self.weight.device)
        self._buffers["lvc_bypass_shift"] = torch.zeros(self.out_features, dtype=torch.float32, device=self.weight.device)
        self.lvc_bypass_enabled.zero_()

    def set_lvc_dense_bypass_(
        self,
        left: torch.Tensor,
        right: torch.Tensor,
        shift: torch.Tensor,
        bypass_dtype: torch.dtype,
    ) -> bool:
        left_tensor = torch.as_tensor(left, dtype=torch.float32)
        right_tensor = torch.as_tensor(right, dtype=torch.float32)
        shift_tensor = torch.as_tensor(shift, dtype=torch.float32).flatten()

        if shift_tensor.numel() != int(self.out_features):
            return False
        if left_tensor.ndim != 2 or right_tensor.ndim != 2:
            return False
        if left_tensor.shape[0] != int(self.out_features) or right_tensor.shape[0] != int(self.out_features):
            return False
        if left_tensor.shape[1] != right_tensor.shape[1]:
            return False
        if not bool(torch.isfinite(left_tensor).all()) or not bool(torch.isfinite(right_tensor).all()):
            return False
        if not bool(torch.isfinite(shift_tensor).all()):
            return False

        target_dtype = bypass_dtype if bypass_dtype in {torch.float16, torch.bfloat16, torch.float32} else torch.float16
        self._buffers["lvc_bypass_left"] = left_tensor.to(device=self.weight.device, dtype=target_dtype).contiguous()
        self._buffers["lvc_bypass_right"] = right_tensor.to(device=self.weight.device, dtype=target_dtype).contiguous()
        self._buffers["lvc_bypass_shift"] = shift_tensor.to(device=self.weight.device, dtype=torch.float32).contiguous()
        self.lvc_bypass_enabled.fill_(True)
        return True

    def set_lvc_dense_bypass_runtime_enable_(self, enabled: bool) -> None:
        self.lvc_dense_bypass_runtime_enable = bool(enabled)

    def _apply_lvc_dense_bypass_(self, output: torch.Tensor) -> torch.Tensor:
        if (
            (not bool(getattr(self, "lvc_dense_bypass_runtime_enable", True)))
            or (not bool(self.lvc_bypass_enabled.item()))
            or output.ndim == 0
            or output.shape[-1] != self.out_features
        ):
            return output

        left = self._buffers.get("lvc_bypass_left", None)
        right = self._buffers.get("lvc_bypass_right", None)
        shift = self._buffers.get("lvc_bypass_shift", None)
        if (not torch.is_tensor(left)) or (not torch.is_tensor(right)) or (not torch.is_tensor(shift)):
            return output

        flat = output.reshape(-1, self.out_features)
        out_dtype = flat.dtype
        if left.ndim != 2 or right.ndim != 2 or left.shape[0] != self.out_features or right.shape[0] != self.out_features:
            return output
        if left.shape[1] != right.shape[1]:
            return output

        rank = int(left.shape[1])
        if rank > 0:
            work_dtype = left.dtype
            if flat.device.type == "cpu" and work_dtype in {torch.float16, torch.bfloat16}:
                work_dtype = torch.float32

            flat_work = flat.to(dtype=work_dtype)
            left_work = left.to(device=flat.device, dtype=work_dtype)
            right_work = right.to(device=flat.device, dtype=work_dtype)
            correction = (flat_work @ left_work) @ right_work.transpose(0, 1)
            flat = flat + correction.to(dtype=out_dtype)

        shift_work = shift.to(device=flat.device, dtype=out_dtype)
        flat = flat + shift_work
        return flat.reshape_as(output)

    def clear_adaptive_weight_bits_(self) -> None:
        self.adaptive_weight_bits.zero_()
        self.adaptive_weight_bits_enabled.zero_()
        self.requantize_weights_()

    def set_adaptive_weight_bits_(self, bits_per_output: torch.Tensor) -> None:
        if (not torch.is_tensor(bits_per_output)) or bits_per_output.numel() != self.out_features:
            raise ValueError(
                f"Expected bits_per_output with {self.out_features} elements, got {getattr(bits_per_output, 'numel', lambda: 0)()}"
            )

        bits = bits_per_output.detach().to(device=self.weight.device, dtype=torch.int16).reshape(self.out_features)
        bits = bits.clamp(min=2, max=16)
        self.adaptive_weight_bits.copy_(bits)
        self.adaptive_weight_bits_enabled.fill_(True)
        self.requantize_weights_()

    def clear_adaptive_weight_bits_(self) -> None:
        self.adaptive_weight_bits.zero_()
        self.adaptive_weight_bits_enabled.zero_()
        self.requantize_weights_()

    def set_adaptive_weight_bits_(self, bits_per_output: torch.Tensor) -> None:
        if (not torch.is_tensor(bits_per_output)) or bits_per_output.numel() != self.out_features:
            raise ValueError(
                f"Expected bits_per_output with {self.out_features} elements, got {getattr(bits_per_output, 'numel', lambda: 0)()}"
            )

        bits = bits_per_output.detach().to(device=self.weight.device, dtype=torch.int16).reshape(self.out_features)
        bits = bits.clamp(min=2, max=16)
        self.adaptive_weight_bits.copy_(bits)
        self.adaptive_weight_bits_enabled.fill_(True)
        self.requantize_weights_()

    def _clear_pre_rotate_buffers_(self) -> None:
        for block_idx in self._rin_block_indices:
            self._buffers.pop(f"pre_rotate_rin_{block_idx}", None)
        for block_idx in self._rout_block_indices:
            self._buffers.pop(f"pre_rotate_rout_{block_idx}", None)
        self._rin_block_indices.clear()
        self._rout_block_indices.clear()
        self._buffers["pre_rotate_perm"] = torch.empty(0, dtype=torch.long, device=self.weight.device)

    def _has_pre_rotate_rout_(self) -> bool:
        return (
            self.pre_rotate_enable
            and self.pre_rotate_rout
            and self.pre_rotate_rout_mode in {"restore", "propagate"}
            and len(self._rout_block_indices) > 0
        )

    def _resolve_pre_rotate_svd_device_(self) -> torch.device:
        request = str(self.pre_rotate_svd_device).lower()
        if request == "cpu":
            return torch.device("cpu")
        if request == "cuda":
            return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        # auto
        return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    def _resolve_pre_rotate_cache_path_(self, weight_master_cpu: torch.Tensor) -> Optional[str]:
        if (not self.pre_rotate_enable) or (not self.pre_rotate_cache_enable):
            return None
        if not self.pre_rotate_cache_dir:
            return None

        module_key = _safe_cache_name(self.module_name or f"linear_{self.in_features}_{self.out_features}")
        weight_sig = _weight_signature(weight_master_cpu)
        cfg_sig = (
            f"perm{int(self.pre_rotate_permute)}_"
            f"rin{int(self.pre_rotate_rin)}_"
            f"rout{int(self.pre_rotate_rout)}_"
            f"mode{self.pre_rotate_rout_mode}_"
            f"bin{self.pre_rotate_block_size}_"
            f"bout{self.pre_rotate_block_out_size}_"
            f"ls{self.pre_rotate_lambda_smooth:.4f}_"
            f"svd{self.pre_rotate_svd_device}"
        )
        raw_key = f"{module_key}|{self.in_features}|{self.out_features}|{cfg_sig}|{weight_sig}"
        key = hashlib.sha1(raw_key.encode("utf-8")).hexdigest()

        cache_dir = os.path.abspath(self.pre_rotate_cache_dir)
        return os.path.join(cache_dir, f"{module_key}_{key}.pt")

    def _load_pre_rotate_cache_(self, cache_path: str) -> bool:
        if not cache_path or (not os.path.exists(cache_path)):
            return False

        try:
            payload = torch.load(cache_path, map_location="cpu")
        except Exception:
            return False

        if not isinstance(payload, dict):
            return False
        meta = payload.get("meta", {})
        if not isinstance(meta, dict):
            return False

        if int(meta.get("in_features", -1)) != int(self.in_features):
            return False
        if int(meta.get("out_features", -1)) != int(self.out_features):
            return False
        if int(meta.get("block_size", -1)) != int(self.pre_rotate_block_size):
            return False
        if int(meta.get("block_out_size", -1)) != int(self.pre_rotate_block_out_size):
            return False

        perm_cpu = payload.get("perm", None)
        rin_payload = payload.get("rin", {})
        rout_payload = payload.get("rout", {})
        if perm_cpu is not None and (not torch.is_tensor(perm_cpu)):
            return False
        if not isinstance(rin_payload, dict) or not isinstance(rout_payload, dict):
            return False

        self._clear_pre_rotate_buffers_()
        if torch.is_tensor(perm_cpu):
            self._buffers["pre_rotate_perm"] = perm_cpu.to(device=self.weight.device, dtype=torch.long)

        for key in sorted(rin_payload.keys(), key=lambda x: int(x)):
            tensor = rin_payload.get(key, None)
            if not torch.is_tensor(tensor):
                continue
            idx = int(key)
            self.register_buffer(
                f"pre_rotate_rin_{idx}",
                tensor.to(device=self.weight.device, dtype=self.weight.dtype),
            )
            self._rin_block_indices.append(idx)

        for key in sorted(rout_payload.keys(), key=lambda x: int(x)):
            tensor = rout_payload.get(key, None)
            if not torch.is_tensor(tensor):
                continue
            idx = int(key)
            self.register_buffer(
                f"pre_rotate_rout_{idx}",
                tensor.to(device=self.weight.device, dtype=self.weight.dtype),
            )
            self._rout_block_indices.append(idx)

        self.pre_rotate_cache_hit = True
        self.pre_rotate_cache_path = cache_path
        return True

    def _save_pre_rotate_cache_(self, cache_path: str) -> None:
        if not cache_path:
            return

        try:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        except Exception:
            return

        try:
            payload: Dict[str, Any] = {
                "meta": {
                    "in_features": int(self.in_features),
                    "out_features": int(self.out_features),
                    "block_size": int(self.pre_rotate_block_size),
                    "block_out_size": int(self.pre_rotate_block_out_size),
                },
                "perm": (
                    self.pre_rotate_perm.detach().cpu().to(torch.long)
                    if self.pre_rotate_perm.numel() > 0
                    else None
                ),
                "rin": {
                    str(idx): self._buffers[f"pre_rotate_rin_{idx}"].detach().cpu().to(torch.float32)
                    for idx in self._rin_block_indices
                    if torch.is_tensor(self._buffers.get(f"pre_rotate_rin_{idx}", None))
                },
                "rout": {
                    str(idx): self._buffers[f"pre_rotate_rout_{idx}"].detach().cpu().to(torch.float32)
                    for idx in self._rout_block_indices
                    if torch.is_tensor(self._buffers.get(f"pre_rotate_rout_{idx}", None))
                },
            }
            torch.save(payload, cache_path)
            self.pre_rotate_cache_path = cache_path
        except Exception:
            return

    def _initialize_pre_rotate_from_weight_(self, weight_master_cpu: torch.Tensor) -> None:
        self._clear_pre_rotate_buffers_()
        self.pre_rotate_cache_hit = False
        self.pre_rotate_cache_path = ""
        if not self.pre_rotate_enable:
            return

        cache_path = self._resolve_pre_rotate_cache_path_(weight_master_cpu)
        if cache_path is not None and self._load_pre_rotate_cache_(cache_path):
            return

        weight_cpu = weight_master_cpu.detach().to(device="cpu", dtype=torch.float32)
        svd_device = self._resolve_pre_rotate_svd_device_()
        weight_work = weight_cpu if svd_device.type == "cpu" else weight_cpu.to(device=svd_device)
        out_features, in_features = weight_cpu.shape

        if self.pre_rotate_permute:
            channel_energy = weight_work.pow(2).mean(dim=0)
            if self.pre_rotate_lambda_smooth > 0.0:
                mean_energy = channel_energy.mean()
                channel_energy = (
                    (1.0 - self.pre_rotate_lambda_smooth) * channel_energy
                    + self.pre_rotate_lambda_smooth * mean_energy
                )
            perm_for_ops = _zigzag_permutation(channel_energy).to(device=weight_work.device, dtype=torch.long)
            self._buffers["pre_rotate_perm"] = perm_for_ops.to(device=self.weight.device, dtype=torch.long)
        else:
            perm_for_ops = torch.arange(in_features, device=weight_work.device, dtype=torch.long)

        if self.pre_rotate_rin:
            weight_for_rin = (
                weight_work.index_select(dim=1, index=perm_for_ops)
                if self.pre_rotate_permute
                else weight_work
            )

            n_blocks = (in_features + self.pre_rotate_block_size - 1) // self.pre_rotate_block_size
            for block_idx in range(n_blocks):
                start = block_idx * self.pre_rotate_block_size
                end = min((block_idx + 1) * self.pre_rotate_block_size, in_features)
                width = end - start
                if width <= 0:
                    continue

                weight_block = weight_for_rin[:, start:end]
                rin = _svd_orthogonal_basis(
                    weight_block.transpose(0, 1),
                    width,
                    svd_device=svd_device,
                )
                buffer_name = f"pre_rotate_rin_{block_idx}"
                self.register_buffer(buffer_name, rin.to(device=self.weight.device, dtype=self.weight.dtype))
                self._rin_block_indices.append(block_idx)

        if self.pre_rotate_rout and self.pre_rotate_rout_mode in {"restore", "propagate"}:
            n_row_blocks = (out_features + self.pre_rotate_block_out_size - 1) // self.pre_rotate_block_out_size
            for block_idx in range(n_row_blocks):
                row_start = block_idx * self.pre_rotate_block_out_size
                row_end = min((block_idx + 1) * self.pre_rotate_block_out_size, out_features)
                width = row_end - row_start
                if width <= 0:
                    continue

                weight_rows = weight_work[row_start:row_end, :]
                rout = _svd_orthogonal_basis(weight_rows, width, svd_device=svd_device)
                buffer_name = f"pre_rotate_rout_{block_idx}"
                self.register_buffer(buffer_name, rout.to(device=self.weight.device, dtype=self.weight.dtype))
                self._rout_block_indices.append(block_idx)

        if svd_device.type != "cpu":
            del weight_work

        if cache_path is not None:
            self._save_pre_rotate_cache_(cache_path)

    def _iter_rin_rotations_(self) -> Iterator[Tuple[int, torch.Tensor]]:
        for block_idx in self._rin_block_indices:
            rot = self._buffers.get(f"pre_rotate_rin_{block_idx}", None)
            if torch.is_tensor(rot):
                yield block_idx, rot

    def _iter_rout_rotations_(self) -> Iterator[Tuple[int, torch.Tensor]]:
        for block_idx in self._rout_block_indices:
            rot = self._buffers.get(f"pre_rotate_rout_{block_idx}", None)
            if torch.is_tensor(rot):
                yield block_idx, rot

    def _apply_input_pre_rotate_(self, input: torch.Tensor) -> torch.Tensor:
        if not self.pre_rotate_enable or input.ndim == 0 or input.shape[-1] != self.in_features:
            return input

        transformed = input
        perm = self._buffers.get("pre_rotate_perm", None)
        if torch.is_tensor(perm) and perm.numel() == self.in_features:
            transformed = transformed.index_select(dim=-1, index=perm)

        if len(self._rin_block_indices) == 0:
            return transformed

        flat = transformed.reshape(-1, self.in_features)
        rotated = flat.clone()
        for block_idx, rin in self._iter_rin_rotations_():
            start = block_idx * self.pre_rotate_block_size
            end = min((block_idx + 1) * self.pre_rotate_block_size, self.in_features)
            width = end - start
            if width <= 0:
                continue
            rin_block = rin[:width, :width].to(device=flat.device, dtype=flat.dtype)
            rotated[:, start:end] = flat[:, start:end] @ rin_block

        return rotated.reshape_as(transformed)

    def _apply_weight_pre_rotate_(self, weight_2d: torch.Tensor) -> torch.Tensor:
        if not self.pre_rotate_enable:
            return weight_2d

        transformed = weight_2d
        perm = self._buffers.get("pre_rotate_perm", None)
        if torch.is_tensor(perm) and perm.numel() == transformed.shape[1]:
            transformed = transformed.index_select(dim=1, index=perm)

        if len(self._rin_block_indices) > 0:
            rotated_cols = transformed.clone()
            in_features = transformed.shape[1]
            for block_idx, rin in self._iter_rin_rotations_():
                start = block_idx * self.pre_rotate_block_size
                end = min((block_idx + 1) * self.pre_rotate_block_size, in_features)
                width = end - start
                if width <= 0:
                    continue
                rin_block = rin[:width, :width].to(device=transformed.device, dtype=transformed.dtype)
                rotated_cols[:, start:end] = transformed[:, start:end] @ rin_block
            transformed = rotated_cols

        if self._has_pre_rotate_rout_():
            rotated_rows = transformed.clone()
            out_features = transformed.shape[0]
            for block_idx, rout in self._iter_rout_rotations_():
                row_start = block_idx * self.pre_rotate_block_out_size
                row_end = min((block_idx + 1) * self.pre_rotate_block_out_size, out_features)
                width = row_end - row_start
                if width <= 0:
                    continue
                rout_block = rout[:width, :width].to(device=transformed.device, dtype=transformed.dtype)
                rotated_rows[row_start:row_end, :] = rout_block @ transformed[row_start:row_end, :]
            transformed = rotated_rows

        return transformed

    def _apply_output_restore_(self, output: torch.Tensor) -> torch.Tensor:
        if (
            (not self._has_pre_rotate_rout_())
            or self.pre_rotate_rout_mode != "restore"
            or output.ndim == 0
            or output.shape[-1] != self.out_features
        ):
            return output

        flat = output.reshape(-1, self.out_features)
        restored = flat.clone()
        for block_idx, rout in self._iter_rout_rotations_():
            row_start = block_idx * self.pre_rotate_block_out_size
            row_end = min((block_idx + 1) * self.pre_rotate_block_out_size, self.out_features)
            width = row_end - row_start
            if width <= 0:
                continue
            rout_block = rout[:width, :width].to(device=flat.device, dtype=flat.dtype)
            restored[:, row_start:row_end] = flat[:, row_start:row_end] @ rout_block

        return restored.reshape_as(output)

    def _apply_bias_row_rotate_(self, bias_vector: torch.Tensor) -> torch.Tensor:
        if (
            (not self._has_pre_rotate_rout_())
            or self.pre_rotate_rout_mode != "propagate"
            or bias_vector.ndim != 1
            or bias_vector.shape[0] != self.out_features
        ):
            return bias_vector

        rotated_bias = bias_vector.clone()
        for block_idx, rout in self._iter_rout_rotations_():
            row_start = block_idx * self.pre_rotate_block_out_size
            row_end = min((block_idx + 1) * self.pre_rotate_block_out_size, self.out_features)
            width = row_end - row_start
            if width <= 0:
                continue
            rout_block = rout[:width, :width].to(device=bias_vector.device, dtype=bias_vector.dtype)
            rotated_bias[row_start:row_end] = rout_block @ bias_vector[row_start:row_end]

        return rotated_bias

    def reset_activation_observer_(self) -> None:
        self.act_absmax.zero_()
        self.act_channel_absmax.zero_()
        self.act_obs_batches.zero_()
        self.act_scale_ready.zero_()

    def _compute_channel_abs_percentile(self, input: torch.Tensor) -> Optional[torch.Tensor]:
        if input.ndim == 0 or input.shape[-1] != self.in_features:
            return None

        x_abs = input.detach().abs().to(torch.float32)
        x_2d = x_abs.reshape(-1, self.in_features)
        if x_2d.numel() == 0:
            return None

        # Limit sample rows to keep calibration overhead bounded on long sequences.
        if x_2d.shape[0] > 4096:
            x_2d = x_2d[:4096]

        try:
            percentile = torch.quantile(x_2d, float(self.act_percentile) / 100.0, dim=0)
        except Exception:
            percentile = x_2d.amax(dim=0)
        return percentile.clamp(min=1e-8)

    def requantize_weights_(self) -> None:
        scale = float(self.folded_output_scale.item())
        base_weight = (self.weight_master * scale).to(device=self.weight.device, dtype=self.weight.dtype)
        base_weight = self._apply_weight_pre_rotate_(base_weight)

        use_adaptive_bits = bool(self.adaptive_weight_bits_enabled.item()) and self.adaptive_weight_bits.numel() == self.out_features
        if use_adaptive_bits:
            bits_per_row = self.adaptive_weight_bits.to(device=base_weight.device, dtype=torch.float32).clamp(min=2.0, max=16.0)
            if bool(torch.all(bits_per_row >= 16.0)):
                qdq_weight = base_weight
            else:
                # Mixed per-row bitwidth path (RTN-style): robust and fast for sensitivity-driven allocation.
                row_abs = base_weight.detach().abs().amax(dim=1).clamp(min=1e-8)
                qmax = torch.pow(torch.full_like(bits_per_row, 2.0), bits_per_row - 1.0) - 1.0
                qmax = qmax.clamp(min=1.0)
                qmin = -qmax - 1.0
                row_scale = (row_abs / qmax).clamp(min=1e-8)
                normalized = base_weight / row_scale[:, None]
                clipped = torch.minimum(torch.maximum(torch.round(normalized), qmin[:, None]), qmax[:, None])
                qdq_weight = clipped * row_scale[:, None]

                # Rows marked as >=16 bits should stay in original floating precision.
                fp_rows = bits_per_row >= 16.0
                if bool(torch.any(fp_rows)):
                    qdq_weight[fp_rows, :] = base_weight[fp_rows, :].to(dtype=qdq_weight.dtype)
        elif self.weight_scale_mode == "mse" and self.weight_bits < 16:
            row_scales = _compute_mse_scales_per_outchannel(
                base_weight,
                num_bits=self.weight_bits,
                chunk_rows=self.weight_mse_chunk_rows,
            ).to(dtype=base_weight.dtype)
            qmax = float((1 << (int(self.weight_bits) - 1)) - 1)
            qdq_weight = (
                torch.round((base_weight / row_scales[:, None]).clamp(min=-qmax - 1.0, max=qmax))
                * row_scales[:, None]
            )
        else:
            qdq_weight = _symmetric_quant_dequant(base_weight, self.weight_bits, per_channel=True, channel_dim=0)
        self.weight.data.copy_(qdq_weight.to(dtype=self.weight.dtype))

        if self.bias is not None and self.bias_master is not None:
            bias_value = (self.bias_master * scale).to(device=self.bias.device, dtype=self.bias.dtype)
            bias_value = self._apply_bias_row_rotate_(bias_value)
            self.bias.data.copy_(bias_value)

    def apply_output_scale_(self, output_scale: float) -> None:
        updated = float(self.folded_output_scale.item()) * float(output_scale)
        self.folded_output_scale.fill_(updated)
        self.requantize_weights_()

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if torch.is_floating_point(input):
            input = self._apply_input_pre_rotate_(input)

            current_absmax: Optional[torch.Tensor] = None
            current_channel_absmax: Optional[torch.Tensor] = None
            need_runtime_fallback = self.runtime_act_quant and (not bool(self.act_scale_ready.item()))
            if self.observe_acts or need_runtime_fallback:
                current_absmax = input.detach().abs().amax().to(dtype=torch.float32)
                if input.ndim >= 1:
                    current_channel_absmax = input.detach().abs().to(torch.float32).reshape(-1, input.shape[-1]).amax(dim=0)

            if self.observe_acts and current_absmax is not None:
                self.act_absmax.copy_(torch.maximum(self.act_absmax, current_absmax.to(self.act_absmax.device)))

                if int(self.act_obs_batches.item()) < int(self.act_calib_batches):
                    percentile = self._compute_channel_abs_percentile(input)
                    if percentile is not None and percentile.numel() == self.act_channel_absmax.numel():
                        percentile = percentile.to(device=self.act_channel_absmax.device, dtype=torch.float32)
                        self.act_channel_absmax.copy_(torch.maximum(self.act_channel_absmax, percentile))
                        self.act_scale_ready.fill_(True)
                    self.act_obs_batches.add_(1)

            if self.runtime_act_quant and self.act_bits < 16:
                use_channel_quant = (
                    input.ndim >= 1
                    and input.shape[-1] == self.in_features
                    and bool(self.act_scale_ready.item())
                )

                if use_channel_quant:
                    observed_channel = self.act_channel_absmax.to(device=input.device, dtype=torch.float32)
                    input = _symmetric_quant_dequant(
                        input,
                        self.act_bits,
                        clip_abs=observed_channel.to(input.dtype),
                        per_channel=True,
                        channel_dim=input.ndim - 1,
                    )
                else:
                    if current_absmax is None:
                        current_absmax = input.detach().abs().amax().to(dtype=torch.float32)
                    observed_absmax = self.act_absmax.to(device=input.device, dtype=torch.float32)
                    clip_abs = torch.maximum(observed_absmax, current_absmax)
                    input = _symmetric_quant_dequant(
                        input,
                        self.act_bits,
                        clip_abs=clip_abs.to(input.dtype),
                        per_channel=False,
                    )
        output = F.linear(input, self.weight, self.bias)
        output = self._apply_output_restore_(output)
        return self._apply_lvc_dense_bypass_(output)


def _get_parent_module(root_module: nn.Module, target_name: str) -> Tuple[nn.Module, str]:
    if "." not in target_name:
        return root_module, target_name
    parent_path, child_name = target_name.rsplit(".", 1)
    return root_module.get_submodule(parent_path), child_name


def _wrap_linears(
    root_module: nn.Module,
    predicate,
    weight_bits: int,
    act_bits: int,
    weight_scale_mode: str,
    weight_mse_chunk_rows: int,
    act_percentile: float,
    act_calib_batches: int,
    pre_rotate_enable: bool,
    pre_rotate_permute: bool,
    pre_rotate_rin: bool,
    pre_rotate_rout: bool,
    pre_rotate_rout_mode: str,
    pre_rotate_block_size: int,
    pre_rotate_block_out_size: int,
    pre_rotate_lambda_smooth: float,
    pre_rotate_svd_device: str,
    pre_rotate_cache_enable: bool,
    pre_rotate_cache_dir: str,
    progress_bar_enabled: bool,
    progress_desc: str,
    module_name_prefix: str = "",
) -> Tuple[str, ...]:
    wrapped: List[str] = []
    layer_timings: List[Tuple[float, str]] = []
    cache_hits = 0

    candidates: List[Tuple[str, nn.Linear]] = []
    for full_name, module in list(root_module.named_modules()):
        if not full_name:
            continue
        if not isinstance(module, nn.Linear) or isinstance(module, PTQLinear):
            continue
        if not predicate(full_name, module):
            continue
        candidates.append((full_name, module))

    total_candidates = len(candidates)
    progress_iter: Iterable[Tuple[str, nn.Linear]] = candidates
    progress_handle = None
    if progress_bar_enabled and total_candidates > 0 and tqdm is not None:
        progress_handle = tqdm(
            candidates,
            total=total_candidates,
            desc=progress_desc,
            leave=True,
            dynamic_ncols=True,
        )
        progress_iter = progress_handle

    fallback_every = max(1, total_candidates // 20) if total_candidates > 0 else 1
    for idx, (full_name, module) in enumerate(progress_iter, start=1):
        start_time = time.perf_counter()
        parent, child_name = _get_parent_module(root_module, full_name)
        replacement = PTQLinear.from_linear(
            module,
            weight_bits=weight_bits,
            act_bits=act_bits,
            weight_scale_mode=weight_scale_mode,
            weight_mse_chunk_rows=weight_mse_chunk_rows,
            act_percentile=act_percentile,
            act_calib_batches=act_calib_batches,
            pre_rotate_enable=pre_rotate_enable,
            pre_rotate_permute=pre_rotate_permute,
            pre_rotate_rin=pre_rotate_rin,
            pre_rotate_rout=pre_rotate_rout,
            pre_rotate_rout_mode=pre_rotate_rout_mode,
            pre_rotate_block_size=pre_rotate_block_size,
            pre_rotate_block_out_size=pre_rotate_block_out_size,
            pre_rotate_lambda_smooth=pre_rotate_lambda_smooth,
            pre_rotate_svd_device=pre_rotate_svd_device,
            pre_rotate_cache_enable=pre_rotate_cache_enable,
            pre_rotate_cache_dir=pre_rotate_cache_dir,
            module_name=f"{module_name_prefix}{full_name}",
        )
        parent._modules[child_name] = replacement
        wrapped.append(full_name)
        elapsed = time.perf_counter() - start_time
        layer_timings.append((elapsed, full_name))

        if bool(getattr(replacement, "pre_rotate_cache_hit", False)):
            cache_hits += 1

        if progress_handle is not None:
            progress_handle.set_postfix_str(
                f"{full_name} | {elapsed:.2f}s | cache {cache_hits}/{idx}"
            )

        if progress_handle is None and progress_bar_enabled:
            if (idx % fallback_every == 0) or (idx == total_candidates) or (elapsed > 5.0):
                print(
                    f"[{progress_desc}] {idx}/{total_candidates} | {full_name} | {elapsed:.2f}s | cache {cache_hits}/{idx}",
                    flush=True,
                )

    if progress_handle is not None:
        progress_handle.close()

    if progress_bar_enabled and total_candidates > 0:
        avg_time = sum(t for t, _ in layer_timings) / float(total_candidates)
        slowest = sorted(layer_timings, key=lambda x: x[0], reverse=True)[:3]
        slow_text = ", ".join([f"{name}={sec:.2f}s" for sec, name in slowest])
        print(
            f"[{progress_desc}] done {total_candidates} layers | avg={avg_time:.2f}s | "
            f"cache hits={cache_hits}/{total_candidates} | slowest: {slow_text}",
            flush=True,
        )

    return tuple(wrapped)


def apply_quantvla_wrappers_to_llm(llm_module: nn.Module, cfg: QuantVLAConfig) -> Tuple[str, ...]:
    include_pattern = re.compile(cfg.llm_include_regex)
    exclude_pattern = re.compile(cfg.llm_exclude_regex)

    return _wrap_linears(
        llm_module,
        predicate=lambda name, _module: (
            bool(include_pattern.search(name))
            and not bool(exclude_pattern.search(name))
            and (not _is_attention_qkvo_projection(name))
        ),
        weight_bits=cfg.llm_weight_bits,
        act_bits=cfg.llm_act_bits,
        weight_scale_mode=cfg.weight_scale_mode,
        weight_mse_chunk_rows=cfg.weight_mse_chunk_rows,
        act_percentile=cfg.act_percentile,
        act_calib_batches=cfg.act_calib_batches,
        pre_rotate_enable=cfg.pre_rotate_enable,
        pre_rotate_permute=cfg.pre_rotate_permute,
        pre_rotate_rin=cfg.pre_rotate_rin,
        pre_rotate_rout=cfg.pre_rotate_rout,
        pre_rotate_rout_mode=cfg.pre_rotate_rout_mode,
        pre_rotate_block_size=cfg.pre_rotate_block_size,
        pre_rotate_block_out_size=cfg.pre_rotate_block_out_size,
        pre_rotate_lambda_smooth=cfg.pre_rotate_lambda_smooth,
        pre_rotate_svd_device=cfg.pre_rotate_svd_device,
        pre_rotate_cache_enable=cfg.pre_rotate_cache_enable,
        pre_rotate_cache_dir=cfg.pre_rotate_cache_dir,
        progress_bar_enabled=bool(cfg.progress_bar),
        progress_desc="QuantVLA wrap LLM linears",
        module_name_prefix="llm.",
    )


def apply_quantvla_wrappers_to_dit(dit_module: nn.Module, cfg: QuantVLAConfig) -> Tuple[str, ...]:
    skip_first = max(0, int(getattr(cfg, "dit_skip_first_blocks", 0)))
    skip_last = max(0, int(getattr(cfg, "dit_skip_last_blocks", 0)))
    total_blocks = _infer_dit_mlp_block_count(dit_module)

    def _dit_mlp_predicate(name: str, _module: nn.Module) -> bool:
        if not (name.endswith(".mlp.fc1") or name.endswith(".mlp.fc2")):
            return False

        if skip_first == 0 and skip_last == 0:
            return True

        block_index = _extract_dit_block_index(name)
        if block_index is None:
            return True

        if block_index < skip_first:
            return False

        if total_blocks is not None and skip_last > 0:
            tail_start = max(0, int(total_blocks) - skip_last)
            if block_index >= tail_start:
                return False

        return True

    return _wrap_linears(
        dit_module,
        predicate=_dit_mlp_predicate,
        weight_bits=cfg.dit_mlp_weight_bits,
        act_bits=cfg.dit_mlp_act_bits,
        weight_scale_mode=cfg.weight_scale_mode,
        weight_mse_chunk_rows=cfg.weight_mse_chunk_rows,
        act_percentile=cfg.act_percentile,
        act_calib_batches=cfg.act_calib_batches,
        pre_rotate_enable=cfg.pre_rotate_enable,
        pre_rotate_permute=cfg.pre_rotate_permute,
        pre_rotate_rin=cfg.pre_rotate_rin,
        pre_rotate_rout=cfg.pre_rotate_rout,
        pre_rotate_rout_mode=cfg.pre_rotate_rout_mode,
        pre_rotate_block_size=cfg.pre_rotate_block_size,
        pre_rotate_block_out_size=cfg.pre_rotate_block_out_size,
        pre_rotate_lambda_smooth=cfg.pre_rotate_lambda_smooth,
        pre_rotate_svd_device=cfg.pre_rotate_svd_device,
        pre_rotate_cache_enable=cfg.pre_rotate_cache_enable,
        pre_rotate_cache_dir=cfg.pre_rotate_cache_dir,
        progress_bar_enabled=bool(cfg.progress_bar),
        progress_desc="QuantVLA wrap DiT MLP linears",
        module_name_prefix="action_model.net.",
    )


def apply_quantvla_wrappers_to_cogact(cogact_model: nn.Module, cfg: QuantVLAConfig) -> Dict[str, Tuple[str, ...]]:
    llm_wrapped = apply_quantvla_wrappers_to_llm(cogact_model.vlm.llm_backbone.llm, cfg)
    dit_wrapped = apply_quantvla_wrappers_to_dit(cogact_model.action_model.net, cfg)
    return {"llm": llm_wrapped, "dit_mlp": dit_wrapped}


def iter_ptq_linears(root_module: nn.Module) -> Iterator[PTQLinear]:
    for module in root_module.modules():
        if isinstance(module, PTQLinear):
            yield module


def iter_named_ptq_linears(root_module: nn.Module) -> Iterator[Tuple[str, PTQLinear]]:
    for name, module in root_module.named_modules():
        if isinstance(module, PTQLinear):
            yield name, module


def iter_named_ptq_linears(root_module: nn.Module) -> Iterator[Tuple[str, PTQLinear]]:
    for name, module in root_module.named_modules():
        if isinstance(module, PTQLinear):
            yield name, module


def set_ptq_observers(
    root_module: nn.Module,
    enabled: bool,
    reset: bool = False,
    runtime_activation_quant: Optional[bool] = None,
) -> None:
    for module in iter_ptq_linears(root_module):
        if reset:
            module.reset_activation_observer_()
        module.set_activation_observer(enabled)
        if runtime_activation_quant is not None:
            module.set_runtime_act_quantization(runtime_activation_quant)


def count_ptq_linears(root_module: nn.Module) -> int:
    return sum(1 for _ in iter_ptq_linears(root_module))


def summarize_pre_rotate_cache(root_module: nn.Module) -> Dict[str, int]:
    total = 0
    hits = 0
    for module in iter_ptq_linears(root_module):
        if not bool(getattr(module, "pre_rotate_enable", False)):
            continue
        if not bool(getattr(module, "pre_rotate_cache_enable", False)):
            continue
        total += 1
        if bool(getattr(module, "pre_rotate_cache_hit", False)):
            hits += 1
    return {"total": total, "hits": hits, "misses": max(0, total - hits)}


def _iter_dit_attention_modules(cogact_model: nn.Module) -> Iterator[Tuple[str, nn.Module]]:
    blocks = getattr(getattr(cogact_model.action_model, "net", None), "blocks", None)
    if blocks is None:
        return
    for idx, block in enumerate(blocks):
        attn = getattr(block, "attn", None)
        if attn is None:
            continue
        yield f"blocks.{idx}.attn", attn


def _compute_logits_std_per_head(query: torch.Tensor, key: torch.Tensor, scale: float) -> torch.Tensor:
    logits = (query.to(torch.float32) * float(scale)) @ key.to(torch.float32).transpose(-2, -1)
    std_per_head = logits.std(dim=(-1, -2), unbiased=False).mean(dim=0)
    return std_per_head


def _compute_rms_scalar(hidden_states: torch.Tensor) -> torch.Tensor:
    return hidden_states.to(torch.float32).pow(2).mean().sqrt()


def _patch_dit_attention_forward(attn_module: nn.Module) -> None:
    if bool(getattr(attn_module, "_quantvla_atmohb_patched", False)):
        return

    if not hasattr(attn_module, "qkv") or not hasattr(attn_module, "proj"):
        return

    def _forward_with_quantvla_atm_ohb(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, channels = x.shape
        qkv = self.qkv(x).reshape(bsz, seq_len, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        query, key, value = qkv.unbind(0)
        query, key = self.q_norm(query), self.k_norm(key)

        attn_capture_cb = getattr(self, "_quantvla_atm_capture_callback", None)
        if attn_capture_cb is not None:
            with torch.no_grad():
                attn_capture_cb(_compute_logits_std_per_head(query, key, float(self.scale)))

        if self.fused_attn:
            attn_out = F.scaled_dot_product_attention(
                query,
                key,
                value,
                dropout_p=self.attn_drop.p if self.training else 0.0,
            )
        else:
            q_for_attn = query * self.scale
            attn = q_for_attn @ key.transpose(-2, -1)
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            attn_out = attn @ value

        out = attn_out.transpose(1, 2).reshape(bsz, seq_len, channels)
        out = self.proj(out)
        out = self.proj_drop(out)

        ohb_capture_cb = getattr(self, "_quantvla_ohb_capture_callback", None)
        if ohb_capture_cb is not None:
            with torch.no_grad():
                ohb_capture_cb(_compute_rms_scalar(out))

        return out

    attn_module._quantvla_original_forward = attn_module.forward
    attn_module.forward = MethodType(_forward_with_quantvla_atm_ohb, attn_module)
    attn_module._quantvla_atmohb_patched = True


def ensure_dit_attention_patch(cogact_model: nn.Module) -> None:
    for _, attn_module in _iter_dit_attention_modules(cogact_model):
        _patch_dit_attention_forward(attn_module)


def clear_runtime_atm_ohb_scaling(cogact_model: nn.Module) -> None:
    # Backward-compatibility shim: runtime ATM/OHB scaling is no longer used.
    for _, attn_module in _iter_dit_attention_modules(cogact_model):
        for attr_name in (
            "_quantvla_atm_alpha",
            "_quantvla_ohb_beta_perhead",
            "_quantvla_ohb_beta_scalar",
        ):
            if hasattr(attn_module, attr_name):
                delattr(attn_module, attr_name)


def fold_atm_alpha_into_attention_qkv(cogact_model: nn.Module, alpha_map: Dict[str, Sequence[float]]) -> int:
    if not alpha_map:
        return 0

    applied = 0
    for name, attn_module in _iter_dit_attention_modules(cogact_model):
        alpha_values = alpha_map.get(name)
        if alpha_values is None:
            continue

        qkv = getattr(attn_module, "qkv", None)
        num_heads = int(getattr(attn_module, "num_heads", 0))
        head_dim = int(getattr(attn_module, "head_dim", 0))
        if not isinstance(qkv, nn.Linear) or num_heads <= 0 or head_dim <= 0:
            continue

        q_dim = num_heads * head_dim
        if qkv.weight.shape[0] < (3 * q_dim):
            continue

        alpha_tensor = torch.as_tensor(alpha_values, dtype=torch.float32).flatten()
        if alpha_tensor.numel() == 1:
            alpha_tensor = alpha_tensor.repeat(num_heads)
        if alpha_tensor.numel() != num_heads:
            continue

        # Apply ATM on both Q and K paths so their dot-product logits get scaled by alpha per head.
        qk_scale = torch.sqrt(alpha_tensor.clamp(min=1e-12)).repeat_interleave(head_dim)
        row_scale_w = qk_scale.to(device=qkv.weight.device, dtype=qkv.weight.dtype).view(-1, 1)
        with torch.no_grad():
            qkv.weight[:q_dim, :].mul_(row_scale_w)
            qkv.weight[q_dim : 2 * q_dim, :].mul_(row_scale_w)
            if qkv.bias is not None:
                row_scale_b = qk_scale.to(device=qkv.bias.device, dtype=qkv.bias.dtype)
                qkv.bias[:q_dim].mul_(row_scale_b)
                qkv.bias[q_dim : 2 * q_dim].mul_(row_scale_b)

        applied += 1
    return applied


def fold_ohb_beta_perhead_into_attention_proj_input(
    cogact_model: nn.Module, beta_map: Dict[str, Sequence[float]]
) -> int:
    if not beta_map:
        return 0

    applied = 0
    for name, attn_module in _iter_dit_attention_modules(cogact_model):
        beta_values = beta_map.get(name)
        if beta_values is None:
            continue

        proj = getattr(attn_module, "proj", None)
        num_heads = int(getattr(attn_module, "num_heads", 0))
        head_dim = int(getattr(attn_module, "head_dim", 0))
        if not isinstance(proj, nn.Linear) or num_heads <= 0 or head_dim <= 0:
            continue

        beta_tensor = torch.as_tensor(beta_values, dtype=torch.float32).flatten()
        if beta_tensor.numel() == 1:
            beta_tensor = beta_tensor.repeat(num_heads)
        if beta_tensor.numel() != num_heads:
            continue

        col_scale = beta_tensor.repeat_interleave(head_dim)
        if col_scale.numel() != proj.weight.shape[1]:
            continue

        col_scale_w = col_scale.to(device=proj.weight.device, dtype=proj.weight.dtype).view(1, -1)
        with torch.no_grad():
            proj.weight.mul_(col_scale_w)

        applied += 1
    return applied


def fold_ohb_beta_scalar_into_attention_proj(cogact_model: nn.Module, beta_map: Dict[str, float]) -> int:
    if not beta_map:
        return 0

    applied = 0
    for name, attn_module in _iter_dit_attention_modules(cogact_model):
        beta_value = beta_map.get(name)
        if beta_value is None:
            continue

        proj = getattr(attn_module, "proj", None)
        if not isinstance(proj, nn.Linear):
            continue

        beta = float(beta_value)
        if (not math.isfinite(beta)) or beta <= 0.0:
            continue

        inv_beta = 1.0 / beta
        with torch.no_grad():
            proj.weight.mul_(inv_beta)
            if proj.bias is not None:
                proj.bias.mul_(inv_beta)

        applied += 1
    return applied


def apply_runtime_atm_ohb_from_report(cogact_model: nn.Module, report: Optional[Dict[str, Any]]) -> Dict[str, int]:
    if not isinstance(report, dict):
        return {"atm_layers": 0, "ohb_layers": 0}

    if bool(report.get("folded_into_weights", False)):
        return {"atm_layers": 0, "ohb_layers": 0}

    atm_map = report.get("atm_alpha") or {}
    ohb_perhead_map = report.get("ohb_beta_perhead") or {}
    ohb_scalar_map = report.get("ohb_beta") or {}

    atm_layers = fold_atm_alpha_into_attention_qkv(cogact_model, atm_map)
    if ohb_scalar_map:
        ohb_layers = fold_ohb_beta_scalar_into_attention_proj(cogact_model, ohb_scalar_map)
    else:
        # Backward compatibility for older reports that stored per-head OHB factors.
        ohb_layers = fold_ohb_beta_perhead_into_attention_proj_input(cogact_model, ohb_perhead_map)

    return {"atm_layers": atm_layers, "ohb_layers": ohb_layers}


def clone_batch_to_cpu(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: clone_batch_to_cpu(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clone_batch_to_cpu(v) for v in value]
    if isinstance(value, tuple):
        return tuple(clone_batch_to_cpu(v) for v in value)
    return copy.deepcopy(value)


def move_batch_to_device(value: Any, device: torch.device) -> Any:
    if torch.is_tensor(value):
        return value.to(device=device, non_blocking=True)
    if isinstance(value, dict):
        return {k: move_batch_to_device(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [move_batch_to_device(v, device) for v in value]
    if isinstance(value, tuple):
        return tuple(move_batch_to_device(v, device) for v in value)
    return value


class QuantVLAStatsCollector:
    def __init__(self, cogact_model: nn.Module, cfg: Optional[QuantVLAConfig] = None) -> None:
        self.model = cogact_model
        self.cfg = cfg if cfg is not None else QuantVLAConfig()
        self._registered_attn: List[nn.Module] = []
        self._attn_std_sum: Dict[str, torch.Tensor] = {}
        self._attn_count: Dict[str, int] = {}
        self._ohb_rms_sum: Dict[str, float] = {}
        self._ohb_count: Dict[str, int] = {}
        self._lvc_moment_hooks: List[Any] = []
        self._lvc_sum: Dict[str, torch.Tensor] = {}
        self._lvc_sq_sum: Dict[str, torch.Tensor] = {}
        self._lvc_count: Dict[str, int] = {}
        self._lvc_xtx_sum: Dict[str, torch.Tensor] = {}
        self._lvc_dense_enabled = bool(getattr(self.cfg, "lvc_affine_dense_enable", False))

    def register(self) -> None:
        ensure_dit_attention_patch(self.model)

        for layer_name, attn_module in _iter_dit_attention_modules(self.model):
            def _attn_capture(std: torch.Tensor, key: str = layer_name) -> None:
                std_cpu = std.detach().to(torch.float32).cpu()
                if key not in self._attn_std_sum:
                    self._attn_std_sum[key] = torch.zeros_like(std_cpu)
                    self._attn_count[key] = 0
                self._attn_std_sum[key] += std_cpu
                self._attn_count[key] += 1

            def _ohb_capture(rms: torch.Tensor, key: str = layer_name) -> None:
                rms_value = float(rms.detach().to(torch.float32).mean().item())
                if key not in self._ohb_rms_sum:
                    self._ohb_rms_sum[key] = 0.0
                    self._ohb_count[key] = 0
                self._ohb_rms_sum[key] += rms_value
                self._ohb_count[key] += 1

            setattr(attn_module, "_quantvla_atm_capture_callback", _attn_capture)
            setattr(attn_module, "_quantvla_ohb_capture_callback", _ohb_capture)
            self._registered_attn.append(attn_module)

        if bool(getattr(self.cfg, "lvc_affine_enable", False)):
            include_regex = str(getattr(self.cfg, "lvc_affine_include_regex", ""))
            for module_name, module in _iter_lvc_affine_target_modules(self.model, include_regex):

                def _lvc_capture(_module, _inputs, output, key: str = module_name):
                    if not torch.is_tensor(output) or output.numel() == 0:
                        return
                    data = output.detach().to(torch.float32)
                    if data.ndim == 0 or data.shape[-1] <= 0:
                        return
                    data_2d = data.reshape(-1, data.shape[-1]).cpu()
                    count = int(data_2d.shape[0])
                    if count <= 0:
                        return

                    sum_vec = data_2d.sum(dim=0)
                    sq_sum_vec = (data_2d * data_2d).sum(dim=0)
                    xtx = data_2d.transpose(0, 1) @ data_2d if self._lvc_dense_enabled else None

                    if key not in self._lvc_sum:
                        self._lvc_sum[key] = torch.zeros_like(sum_vec)
                        self._lvc_sq_sum[key] = torch.zeros_like(sq_sum_vec)
                        self._lvc_count[key] = 0
                        if self._lvc_dense_enabled and xtx is not None:
                            self._lvc_xtx_sum[key] = torch.zeros_like(xtx)

                    self._lvc_sum[key] += sum_vec
                    self._lvc_sq_sum[key] += sq_sum_vec
                    self._lvc_count[key] += count
                    if self._lvc_dense_enabled and xtx is not None:
                        self._lvc_xtx_sum[key] += xtx

                hook = module.register_forward_hook(_lvc_capture)
                self._lvc_moment_hooks.append(hook)

    def finalize(self) -> Dict[str, Dict[str, Any]]:
        attn_stats: Dict[str, List[float]] = {}
        for name, std_sum in self._attn_std_sum.items():
            count = max(1, self._attn_count.get(name, 1))
            attn_stats[name] = (std_sum / count).tolist()

        ohb_rms_stats: Dict[str, float] = {}
        for name, rms_sum in self._ohb_rms_sum.items():
            count = max(1, self._ohb_count.get(name, 1))
            ohb_rms_stats[name] = float(rms_sum) / float(count)

        lvc_proj_moments: Dict[str, Dict[str, Any]] = {}
        lvc_proj_second_order: Dict[str, Dict[str, Any]] = {}
        for name, sum_vec in self._lvc_sum.items():
            count = max(1, int(self._lvc_count.get(name, 1)))
            mean_vec = sum_vec / float(count)
            sq_mean_vec = self._lvc_sq_sum[name] / float(count)
            var_vec = (sq_mean_vec - mean_vec.pow(2)).clamp(min=0.0)
            std_vec = var_vec.sqrt()
            lvc_proj_moments[name] = {
                "mean": mean_vec.tolist(),
                "std": std_vec.tolist(),
                "count": int(count),
            }

            if self._lvc_dense_enabled and name in self._lvc_xtx_sum:
                lvc_proj_second_order[name] = {
                    "sum": sum_vec.clone(),
                    "xtx": self._lvc_xtx_sum[name].clone(),
                    "count": int(count),
                }

        return {
            "attn_logit_std": attn_stats,
            "ohb_rms": ohb_rms_stats,
            "lvc_proj_moments": lvc_proj_moments,
            "lvc_proj_second_order": lvc_proj_second_order,
        }

    def close(self) -> None:
        for attn_module in self._registered_attn:
            for attr_name in (
                "_quantvla_atm_capture_callback",
                "_quantvla_ohb_capture_callback",
                "_quantvla_ohb_perhead_capture_callback",
            ):
                if hasattr(attn_module, attr_name):
                    delattr(attn_module, attr_name)
        self._registered_attn.clear()

        for hook in self._lvc_moment_hooks:
            try:
                hook.remove()
            except Exception:
                pass
        self._lvc_moment_hooks.clear()


def compute_cogact_loss_for_calibration(
    cogact_model: nn.Module,
    batch: Dict[str, Any],
    repeated_diffusion_steps: int,
) -> torch.Tensor:
    labels = batch.get("labels", batch["input_ids"])
    action_masks = batch.get("action_masks", None)

    loss, _ = cogact_model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        pixel_values=batch["pixel_values"],
        labels=labels,
        actions=batch["actions"],
        action_masks=action_masks,
        output_hidden_states=True,
        repeated_diffusion_steps=repeated_diffusion_steps,
    )
    return loss


def run_cogact_forward_for_calibration(cogact_model: nn.Module, batch: Dict[str, Any], repeated_diffusion_steps: int) -> None:
    _ = compute_cogact_loss_for_calibration(cogact_model, batch, repeated_diffusion_steps)


def run_quantvla_stat_pass(
    cogact_model: nn.Module,
    calibration_batches: Sequence[Dict[str, Any]],
    device: torch.device,
    cfg: QuantVLAConfig,
    collect_stats: bool,
    observe_activations: bool,
    reset_observers: bool,
    seed_base: int,
    progress_desc: str = "QuantVLA pass",
) -> Dict[str, Dict[str, Any]]:
    set_ptq_observers(
        cogact_model,
        enabled=observe_activations,
        reset=reset_observers,
        runtime_activation_quant=observe_activations,
    )

    model_float_dtype = torch.float32
    for param in cogact_model.parameters():
        if torch.is_floating_point(param):
            model_float_dtype = param.dtype
            break

    use_cuda_autocast = device.type == "cuda" and model_float_dtype in (torch.float16, torch.bfloat16)

    collector = QuantVLAStatsCollector(cogact_model, cfg=cfg) if collect_stats else None
    if collector is not None:
        collector.register()

    total_steps = len(calibration_batches)
    progress_iter: Iterable[Tuple[int, Dict[str, Any]]] = enumerate(calibration_batches)
    progress_handle = None
    if bool(getattr(cfg, "progress_bar", True)) and total_steps > 0:
        if tqdm is not None:
            progress_handle = tqdm(
                progress_iter,
                total=total_steps,
                desc=progress_desc,
                leave=True,
                dynamic_ncols=True,
            )
            progress_iter = progress_handle

    cogact_model.eval()
    with torch.no_grad():
        fallback_every = max(1, total_steps // 20) if total_steps > 0 else 1
        for step, batch_cpu in progress_iter:
            seed = int(seed_base) + int(step)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

            batch = move_batch_to_device(batch_cpu, device)
            with torch.autocast(device_type="cuda", dtype=model_float_dtype, enabled=use_cuda_autocast):
                run_cogact_forward_for_calibration(
                    cogact_model,
                    batch,
                    repeated_diffusion_steps=cfg.repeated_diffusion_steps,
                )

            if progress_handle is None and bool(getattr(cfg, "progress_bar", True)):
                if ((step + 1) % fallback_every == 0) or ((step + 1) == total_steps):
                    print(f"[{progress_desc}] {step + 1}/{total_steps}", flush=True)

    if progress_handle is not None:
        progress_handle.close()

    stats = collector.finalize() if collector is not None else {}
    if collector is not None:
        collector.close()

    set_ptq_observers(cogact_model, enabled=False, reset=False, runtime_activation_quant=False)
    return stats


def apply_atm_calibration(
    cogact_model: nn.Module,
    teacher_stats: Dict[str, Dict[str, Any]],
    quant_stats: Dict[str, Dict[str, Any]],
    cfg: QuantVLAConfig,
) -> Dict[str, List[float]]:
    if not cfg.atm_enable:
        return {}

    teacher_attn = teacher_stats.get("attn_logit_std", {})
    quant_attn = quant_stats.get("attn_logit_std", {})
    if not teacher_attn or not quant_attn:
        return {}

    folded_alphas: Dict[str, List[float]] = {}
    for key in sorted(teacher_attn.keys()):
        if key not in teacher_attn or key not in quant_attn:
            continue

        teacher_std = torch.tensor(teacher_attn[key], dtype=torch.float32)
        quant_std = torch.tensor(quant_attn[key], dtype=torch.float32)
        if teacher_std.numel() == 0 or quant_std.numel() == 0:
            continue

        if teacher_std.shape != quant_std.shape:
            continue

        # Raw ATM ratio follows QuantVLA definition: Std(teacher logits) / (Std(quant logits) + eps)
        alpha = teacher_std / (quant_std + float(cfg.eps))
        alpha = alpha.clamp(min=cfg.atm_alpha_min, max=cfg.atm_alpha_max)
        alpha = torch.where(
            (alpha - 1.0).abs() < float(cfg.atm_neutral_threshold),
            torch.ones_like(alpha),
            alpha,
        )
        folded_alphas[key] = alpha.tolist()

    return folded_alphas


def _reduce_rms_stat_to_scalar(value: Any) -> Optional[float]:
    if torch.is_tensor(value):
        data = value.detach().to(torch.float32).flatten()
        if data.numel() == 0:
            return None
        return float(data.pow(2).mean().sqrt().item())

    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            return None
        data = torch.tensor(value, dtype=torch.float32).flatten()
        if data.numel() == 0:
            return None
        return float(data.pow(2).mean().sqrt().item())

    if isinstance(value, (int, float)):
        scalar = float(value)
        if not math.isfinite(scalar):
            return None
        return abs(scalar)

    return None


def apply_ohb_calibration(
    cogact_model: nn.Module,
    teacher_stats: Dict[str, Dict[str, Any]],
    quant_stats: Dict[str, Dict[str, Any]],
    cfg: QuantVLAConfig,
) -> Dict[str, float]:
    if not cfg.ohb_enable:
        return {}

    teacher_rms = teacher_stats.get("ohb_rms", teacher_stats.get("ohb_rms_perhead", {}))
    quant_rms = quant_stats.get("ohb_rms", quant_stats.get("ohb_rms_perhead", {}))
    if not teacher_rms or not quant_rms:
        return {}

    beta_map: Dict[str, float] = {}
    log_clamp = float(cfg.ohb_log_clamp)
    neutral_threshold = float(cfg.ohb_neutral_threshold)

    for key, teacher_values in teacher_rms.items():
        if key not in quant_rms:
            continue

        t = _reduce_rms_stat_to_scalar(teacher_values)
        q = _reduce_rms_stat_to_scalar(quant_rms[key])
        if t is None or q is None:
            continue

        # Raw OHB ratio follows QuantVLA definition: RMS(teacher Z_l) / (RMS(quant Z_l) + eps)
        beta_raw = t / (q + float(cfg.eps))
        if not math.isfinite(beta_raw):
            beta_raw = 1.0

        log_beta = math.log(max(beta_raw, float(cfg.eps)))
        log_beta = max(-log_clamp, min(log_clamp, log_beta))

        if abs(log_beta) < neutral_threshold:
            beta = 1.0
        else:
            beta = math.exp(log_beta)

        beta = max(float(cfg.ohb_beta_min), min(float(cfg.ohb_beta_max), float(beta)))
        beta_map[key] = float(beta)

    return beta_map


def apply_lvc_affine_calibration(
    cogact_model: nn.Module,
    teacher_stats: Dict[str, Dict[str, Any]],
    quant_stats: Dict[str, Dict[str, Any]],
    cfg: QuantVLAConfig,
) -> Dict[str, Any]:
    if not bool(getattr(cfg, "lvc_affine_enable", False)):
        return {
            "enabled": False,
            "modules_available": 0,
            "modules_applied": 0,
        }

    teacher_moments = teacher_stats.get("lvc_proj_moments", {})
    quant_moments = quant_stats.get("lvc_proj_moments", {})
    if not isinstance(teacher_moments, dict) or not isinstance(quant_moments, dict):
        return {
            "enabled": True,
            "modules_available": 0,
            "modules_applied": 0,
            "reason": "missing_moment_stats",
        }

    scale_min = float(getattr(cfg, "lvc_affine_scale_min", 0.5))
    scale_max = float(getattr(cfg, "lvc_affine_scale_max", 2.0))
    if scale_max < scale_min:
        scale_min, scale_max = scale_max, scale_min
    shift_max = max(0.0, float(getattr(cfg, "lvc_affine_shift_max", 3.0)))
    neutral_thr = max(0.0, float(getattr(cfg, "lvc_affine_neutral_scale_threshold", 0.0)))
    group_size = max(1, int(getattr(cfg, "lvc_affine_group_size", 1)))
    group_shrink = max(0.0, min(1.0, float(getattr(cfg, "lvc_affine_group_shrink", 1.0))))
    eps = max(1e-8, float(cfg.eps))

    modules_available = 0
    modules_applied = 0
    applied_names: List[str] = []

    for module_name, quant_entry in quant_moments.items():
        teacher_entry = teacher_moments.get(module_name)
        if teacher_entry is None:
            continue

        q_mean = torch.as_tensor(quant_entry.get("mean", []), dtype=torch.float32).flatten()
        q_std = torch.as_tensor(quant_entry.get("std", []), dtype=torch.float32).flatten()
        t_mean = torch.as_tensor(teacher_entry.get("mean", []), dtype=torch.float32).flatten()
        t_std = torch.as_tensor(teacher_entry.get("std", []), dtype=torch.float32).flatten()

        if q_mean.numel() == 0 or q_std.numel() == 0 or t_mean.numel() == 0 or t_std.numel() == 0:
            continue
        if q_mean.numel() != q_std.numel() or t_mean.numel() != t_std.numel():
            continue
        if q_mean.numel() != t_mean.numel():
            continue
        if not bool(torch.isfinite(q_mean).all() and torch.isfinite(q_std).all() and torch.isfinite(t_mean).all() and torch.isfinite(t_std).all()):
            continue

        modules_available += 1
        dim = int(q_mean.numel())
        scale = torch.ones_like(q_mean)
        shift = torch.zeros_like(q_mean)

        if group_size > 1:
            # Group-level moments reduce variance of calibration estimates in low-data PTQ.
            for start in range(0, dim, group_size):
                end = min(dim, start + group_size)
                q_mean_g = q_mean[start:end].mean()
                t_mean_g = t_mean[start:end].mean()
                q_std_g = q_std[start:end].pow(2).mean().clamp(min=eps).sqrt()
                t_std_g = t_std[start:end].pow(2).mean().clamp(min=eps).sqrt()

                raw_scale = (t_std_g / q_std_g).clamp(min=scale_min, max=scale_max)
                if neutral_thr > 0.0 and float((raw_scale - 1.0).abs().item()) < neutral_thr:
                    raw_scale = raw_scale.new_tensor(1.0)
                raw_shift = t_mean_g - raw_scale * q_mean_g

                scale_g = 1.0 + group_shrink * (raw_scale - 1.0)
                shift_g = group_shrink * raw_shift
                if shift_max > 0.0:
                    shift_lim = t_std_g * shift_max
                    shift_g = torch.minimum(torch.maximum(shift_g, -shift_lim), shift_lim)

                scale[start:end] = scale_g
                shift[start:end] = shift_g
        else:
            raw_scale = (t_std.clamp(min=eps) / q_std.clamp(min=eps)).clamp(min=scale_min, max=scale_max)
            if neutral_thr > 0.0:
                neutral_mask = (raw_scale - 1.0).abs() < neutral_thr
                raw_scale = torch.where(neutral_mask, torch.ones_like(raw_scale), raw_scale)
            raw_shift = t_mean - raw_scale * q_mean

            scale = 1.0 + group_shrink * (raw_scale - 1.0)
            shift = group_shrink * raw_shift
            if shift_max > 0.0:
                shift_limit = (t_std.clamp(min=eps) * shift_max)
                shift = torch.minimum(torch.maximum(shift, -shift_limit), shift_limit)

        try:
            module = cogact_model.get_submodule(module_name)
        except Exception:
            continue

        ok = _fold_output_affine_into_linear_(module, scale=scale, shift=shift)
        if ok:
            modules_applied += 1
            applied_names.append(module_name)

    return {
        "enabled": True,
        "modules_available": int(modules_available),
        "modules_applied": int(modules_applied),
        "module_names": applied_names,
        "scale_min": float(scale_min),
        "scale_max": float(scale_max),
        "shift_max": float(shift_max),
        "group_size": int(group_size),
        "group_shrink": float(group_shrink),
        "grouped_mode": bool(group_size > 1),
    }


def _extract_lvc_second_order_entry(entry: Dict[str, Any]) -> Optional[Tuple[torch.Tensor, torch.Tensor, int]]:
    sum_vec = torch.as_tensor(entry.get("sum", []), dtype=torch.float32).flatten()
    xtx = torch.as_tensor(entry.get("xtx", []), dtype=torch.float32)
    count = int(entry.get("count", 0))
    if count <= 0 or sum_vec.numel() == 0:
        return None
    if xtx.ndim != 2 or xtx.shape[0] != xtx.shape[1] or xtx.shape[0] != sum_vec.numel():
        return None
    if not bool(torch.isfinite(sum_vec).all()) or not bool(torch.isfinite(xtx).all()):
        return None
    return sum_vec, xtx, count


def _compute_covariance_from_second_order(sum_vec: torch.Tensor, xtx: torch.Tensor, count: int) -> Tuple[torch.Tensor, torch.Tensor]:
    denom = max(1, int(count))
    mean_vec = sum_vec / float(denom)
    second_moment = xtx / float(denom)
    cov = _symmetrize_matrix(second_moment - torch.outer(mean_vec, mean_vec))
    return mean_vec, cov


def apply_lvc_dense_calibration(
    cogact_model: nn.Module,
    teacher_stats: Dict[str, Dict[str, Any]],
    quant_stats: Dict[str, Dict[str, Any]],
    cfg: QuantVLAConfig,
) -> Dict[str, Any]:
    if not bool(getattr(cfg, "lvc_affine_enable", False)):
        return {
            "enabled": False,
            "dense": False,
            "modules_available": 0,
            "modules_applied": 0,
        }

    teacher_second = teacher_stats.get("lvc_proj_second_order", {})
    quant_second = quant_stats.get("lvc_proj_second_order", {})
    if not isinstance(teacher_second, dict) or not isinstance(quant_second, dict):
        return {
            "enabled": True,
            "dense": True,
            "modules_available": 0,
            "modules_applied": 0,
            "reason": "missing_second_order_stats",
        }

    ridge = max(0.0, float(getattr(cfg, "lvc_affine_dense_ridge", 1e-4)))
    min_eig = max(1e-8, float(getattr(cfg, "lvc_affine_dense_min_eig", 1e-6)))
    max_dim = max(1, int(getattr(cfg, "lvc_affine_dense_max_dim", 2048)))
    weight_gain = max(0.0, float(getattr(cfg, "lvc_affine_dense_weight_gain", 1.0)))
    feature_lambda = max(0.0, float(getattr(cfg, "lvc_affine_dense_feature_lambda", 1.0)))
    identity_lambda = max(0.0, float(getattr(cfg, "lvc_affine_dense_identity_lambda", 8.0)))
    solver_rcond = max(1e-8, float(getattr(cfg, "lvc_affine_dense_solver_rcond", 1e-3)))
    structure_mode = str(getattr(cfg, "lvc_affine_dense_structure", "lowrank")).strip().lower()
    block_size = max(1, int(getattr(cfg, "lvc_affine_dense_block_size", 64)))
    low_rank = max(0, int(getattr(cfg, "lvc_affine_dense_rank", 8)))
    delta_clip = max(0.0, float(getattr(cfg, "lvc_affine_dense_delta_clip", 0.25)))
    bypass_enable = bool(getattr(cfg, "lvc_affine_dense_fp16_bypass_enable", True))
    bypass_rank = max(0, int(getattr(cfg, "lvc_affine_dense_fp16_bypass_rank", 8)))
    bypass_dtype = str(getattr(cfg, "lvc_affine_dense_fp16_bypass_dtype", "float16"))
    shift_max = max(0.0, float(getattr(cfg, "lvc_affine_shift_max", 3.0)))
    scale_min = float(getattr(cfg, "lvc_affine_scale_min", 0.5))
    scale_max = float(getattr(cfg, "lvc_affine_scale_max", 2.0))
    if scale_max < scale_min:
        scale_min, scale_max = scale_max, scale_min
    neutral_thr = max(0.0, float(getattr(cfg, "lvc_affine_neutral_scale_threshold", 0.0)))
    eps = max(1e-8, float(cfg.eps))

    valid_structure_modes = {"full", "blockdiag", "lowrank", "blockdiag_lowrank"}
    if structure_mode not in valid_structure_modes:
        structure_mode = "lowrank"

    modules_available = 0
    modules_applied = 0
    applied_names: List[str] = []
    skipped_large_dim = 0
    skipped_invalid_solution = 0
    bypass_applied = 0

    for module_name, quant_entry in quant_second.items():
        teacher_entry = teacher_second.get(module_name)
        if teacher_entry is None:
            continue

        quant_payload = _extract_lvc_second_order_entry(quant_entry)
        teacher_payload = _extract_lvc_second_order_entry(teacher_entry)
        if quant_payload is None or teacher_payload is None:
            continue

        q_sum, q_xtx, q_count = quant_payload
        t_sum, t_xtx, t_count = teacher_payload
        if q_sum.numel() != t_sum.numel():
            continue

        dim = int(q_sum.numel())
        if dim > max_dim:
            skipped_large_dim += 1
            continue

        modules_available += 1
        q_mean, q_cov = _compute_covariance_from_second_order(q_sum, q_xtx, q_count)
        t_mean, t_cov = _compute_covariance_from_second_order(t_sum, t_xtx, t_count)

        q_cov_reg = _symmetrize_matrix(q_cov)
        t_cov_reg = _symmetrize_matrix(t_cov)

        q_std = q_cov_reg.diag().clamp(min=max(eps, min_eig)).sqrt()
        t_std = t_cov_reg.diag().clamp(min=max(eps, min_eig)).sqrt()
        weight_vec = (t_std / q_std.clamp(min=eps)).clamp(min=0.25, max=4.0)
        if weight_gain > 0.0:
            weight_vec = 1.0 + weight_gain * (weight_vec - 1.0)
        else:
            weight_vec = torch.ones_like(weight_vec)

        anchor_scale = (t_std / q_std.clamp(min=eps)).clamp(min=scale_min, max=scale_max)
        if neutral_thr > 0.0:
            neutral_mask = (anchor_scale - 1.0).abs() < neutral_thr
            anchor_scale = torch.where(neutral_mask, torch.ones_like(anchor_scale), anchor_scale)
        anchor_matrix = torch.diag(anchor_scale)

        dense_matrix = _solve_weighted_identity_prior_dense_affine(
            quant_cov=q_cov_reg,
            teacher_cov=t_cov_reg,
            anchor_matrix=anchor_matrix,
            weight_vec=weight_vec,
            ridge=ridge + min_eig,
            feature_lambda=feature_lambda,
            identity_lambda=identity_lambda,
            solver_rcond=solver_rcond,
        )

        if structure_mode in {"blockdiag", "blockdiag_lowrank"}:
            dense_matrix = _project_block_diagonal(dense_matrix, block_size=block_size)
        if structure_mode in {"lowrank", "blockdiag_lowrank"}:
            dense_matrix = _project_low_rank_identity_delta(dense_matrix, rank=low_rank)

        dense_matrix = _clip_dense_affine_delta(dense_matrix, delta_clip=delta_clip)
        if not bool(torch.isfinite(dense_matrix).all()):
            skipped_invalid_solution += 1
            continue

        shift = t_mean - (q_mean @ dense_matrix)
        if shift_max > 0.0:
            shift_limit = t_std.clamp(min=eps) * shift_max
            shift = torch.minimum(torch.maximum(shift, -shift_limit), shift_limit)

        try:
            module = cogact_model.get_submodule(module_name)
        except Exception:
            continue

        if isinstance(module, PTQLinear):
            module.lvc_dense_bypass_request_enable = bool(bypass_enable)
            module.lvc_dense_bypass_request_rank = int(bypass_rank)
            module.lvc_dense_bypass_request_dtype = str(bypass_dtype)

        ok = _fold_output_dense_affine_into_linear_(module, matrix=dense_matrix, shift=shift)
        if ok:
            modules_applied += 1
            applied_names.append(module_name)
            if isinstance(module, PTQLinear) and hasattr(module, "lvc_bypass_enabled"):
                try:
                    if bool(module.lvc_bypass_enabled.item()):
                        bypass_applied += 1
                except Exception:
                    pass

    return {
        "enabled": True,
        "dense": True,
        "modules_available": int(modules_available),
        "modules_applied": int(modules_applied),
        "module_names": applied_names,
        "ridge": float(ridge),
        "min_eig": float(min_eig),
        "max_dim": int(max_dim),
        "weight_gain": float(weight_gain),
        "feature_lambda": float(feature_lambda),
        "identity_lambda": float(identity_lambda),
        "solver_rcond": float(solver_rcond),
        "structure_mode": str(structure_mode),
        "block_size": int(block_size),
        "rank": int(low_rank),
        "delta_clip": float(delta_clip),
        "fp16_bypass_enabled": bool(bypass_enable),
        "fp16_bypass_rank": int(bypass_rank),
        "fp16_bypass_dtype": str(bypass_dtype),
        "fp16_bypass_applied": int(bypass_applied),
        "skipped_large_dim": int(skipped_large_dim),
        "skipped_invalid_solution": int(skipped_invalid_solution),
    }


def _strip_heavy_lvc_second_order(stats: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    if not isinstance(stats, dict):
        return {}
    output: Dict[str, Dict[str, Any]] = {}
    for key, value in stats.items():
        if key == "lvc_proj_second_order":
            continue
        output[key] = value
    return output


def _parse_link_lengths_csv(link_lengths_csv: str) -> List[float]:
    values: List[float] = []
    for token in str(link_lengths_csv).split(","):
        text = token.strip()
        if not text:
            continue
        try:
            value = float(text)
        except Exception:
            continue
        if math.isfinite(value) and value > 0.0:
            values.append(value)
    return values


def _extract_action_slice_for_physics(batch_cpu: Dict[str, Any], timestep: int) -> Optional[torch.Tensor]:
    actions = batch_cpu.get("actions", None)
    if not torch.is_tensor(actions):
        return None

    data = actions.detach().to(torch.float32)
    if data.ndim == 3:
        t = max(0, min(int(timestep), int(data.shape[1]) - 1))
        return data[:, t, :]
    if data.ndim == 2:
        return data
    return None


def _compute_planar_inverse_jacobian_joint_weights(
    joint_batch: torch.Tensor,
    link_lengths: torch.Tensor,
    damping: float,
    translation_weight: float,
    rotation_weight: float,
) -> torch.Tensor:
    if joint_batch.ndim != 2 or joint_batch.numel() == 0:
        return torch.ones((0,), dtype=torch.float32)

    batch_size, joint_dims = joint_batch.shape
    if joint_dims <= 0:
        return torch.ones((0,), dtype=torch.float32)

    q = joint_batch.to(torch.float32)
    theta = torch.cumsum(q, dim=1)
    sin_theta = torch.sin(theta)
    cos_theta = torch.cos(theta)

    lengths = link_lengths.to(device=q.device, dtype=torch.float32)
    if lengths.numel() < joint_dims:
        pad_value = lengths[-1] if lengths.numel() > 0 else torch.tensor(0.20, device=q.device)
        lengths = torch.cat([lengths, pad_value.repeat(joint_dims - lengths.numel())], dim=0)
    lengths = lengths[:joint_dims]

    jx = torch.zeros((batch_size, joint_dims), dtype=torch.float32, device=q.device)
    jy = torch.zeros((batch_size, joint_dims), dtype=torch.float32, device=q.device)
    jtheta = torch.ones((batch_size, joint_dims), dtype=torch.float32, device=q.device)

    for j in range(joint_dims):
        seg_lengths = lengths[j:].view(1, -1)
        jx[:, j] = -(sin_theta[:, j:] * seg_lengths).sum(dim=1)
        jy[:, j] = (cos_theta[:, j:] * seg_lengths).sum(dim=1)

    jacobian = torch.stack([jx, jy, jtheta], dim=1)  # [B, 3, N]
    jjt = jacobian @ jacobian.transpose(1, 2)
    eye = torch.eye(3, dtype=torch.float32, device=q.device).unsqueeze(0).expand(batch_size, -1, -1)
    damping_value = max(1e-8, float(damping))

    try:
        inv_term = torch.linalg.inv(jjt + damping_value * eye)
    except Exception:
        inv_term = torch.linalg.pinv(jjt + damping_value * eye)

    pinv = jacobian.transpose(1, 2) @ inv_term  # [B, N, 3]
    axis_weights = torch.tensor(
        [float(translation_weight), float(translation_weight), float(rotation_weight)],
        dtype=torch.float32,
        device=q.device,
    ).view(1, 1, 3)
    weighted = pinv.abs() * axis_weights
    joint_scores = weighted.mean(dim=2).mean(dim=0)

    if joint_scores.numel() == 0:
        return joint_scores
    if not bool(torch.isfinite(joint_scores).all()):
        return torch.ones_like(joint_scores)

    joint_scores = joint_scores.clamp(min=1e-8)
    return joint_scores / joint_scores.mean().clamp(min=1e-8)


def _build_physical_channel_weights(batch_cpu: Dict[str, Any], cfg: QuantVLAConfig) -> Optional[torch.Tensor]:
    action_slice = _extract_action_slice_for_physics(batch_cpu, int(cfg.physical_sensitivity_action_timestep))
    if action_slice is None or action_slice.ndim != 2 or action_slice.numel() == 0:
        return None

    action_dim = int(action_slice.shape[1])
    if action_dim <= 0:
        return None

    weights = torch.ones(action_dim, dtype=torch.float32)

    joint_dims = max(1, min(int(cfg.physical_sensitivity_joint_dims), action_dim))
    joint_indices = list(range(joint_dims))
    joint_index_tensor = torch.as_tensor(joint_indices, dtype=torch.long)

    links = _parse_link_lengths_csv(cfg.physical_sensitivity_fk_link_lengths)
    if len(links) == 0:
        links = [0.20] * joint_dims
    link_tensor = torch.tensor(links, dtype=torch.float32)

    joint_slice = action_slice.index_select(dim=1, index=joint_index_tensor)
    joint_scores = _compute_planar_inverse_jacobian_joint_weights(
        joint_batch=joint_slice,
        link_lengths=link_tensor,
        damping=float(cfg.physical_sensitivity_damping),
        translation_weight=float(cfg.physical_sensitivity_translation_weight),
        rotation_weight=float(cfg.physical_sensitivity_rotation_weight),
    )

    if joint_scores.numel() == joint_dims:
        gain = max(0.0, float(cfg.physical_sensitivity_gain))
        scaled_joint = 1.0 + gain * (joint_scores - 1.0)
        clamped_joint = scaled_joint.clamp(min=0.05, max=20.0)
        for idx, score in zip(joint_indices, clamped_joint.tolist()):
            weights[int(idx)] = float(score)

    return weights


def _is_module_in_physical_scope(module_name: str, scope: str) -> bool:
    name = str(module_name)
    mode = str(scope).strip().lower()
    if mode in {"", "all"}:
        return True
    if mode in {"llm"}:
        return name.startswith("llm.") or ("vlm.llm_backbone.llm" in name)
    if mode in {"dit", "dit_mlp", "action", "action_model"}:
        return name.startswith("action_model.net.") or ("action_model.net" in name)
    return True


def collect_physical_sensitivity_scores(
    cogact_model: nn.Module,
    calibration_batches: Sequence[Dict[str, Any]],
    device: torch.device,
    cfg: QuantVLAConfig,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    probe_steps = min(max(1, int(cfg.physical_sensitivity_probe_steps)), len(calibration_batches))
    if probe_steps <= 0:
        return {}, {"probe_steps": 0, "scored_modules": 0}

    scoped_modules: List[Tuple[str, PTQLinear]] = []
    for name, module in iter_named_ptq_linears(cogact_model):
        module_key = str(getattr(module, "module_name", name))
        if _is_module_in_physical_scope(module_key, str(cfg.physical_sensitivity_scope)):
            scoped_modules.append((name, module))

    if len(scoped_modules) == 0:
        return {}, {"probe_steps": 0, "scored_modules": 0}

    action_model = getattr(cogact_model, "action_model", None)
    if action_model is None or not hasattr(action_model, "loss"):
        return {}, {"probe_steps": 0, "scored_modules": 0, "reason": "missing_action_model"}

    score_sum: Dict[str, torch.Tensor] = {
        name: torch.zeros(module.out_features, dtype=torch.float32) for name, module in scoped_modules
    }
    score_count: Dict[str, int] = {name: 0 for name, _ in scoped_modules}

    param_states: List[Tuple[torch.nn.Parameter, bool]] = []
    for param in cogact_model.parameters():
        param_states.append((param, bool(param.requires_grad)))
        param.requires_grad_(False)

    for _, module in scoped_modules:
        module.weight.requires_grad_(True)
        if module.bias is not None:
            module.bias.requires_grad_(True)

    original_loss = action_model.loss

    def _physics_weighted_loss(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        noise = torch.randn_like(x)
        timestep = torch.randint(0, self.diffusion.num_timesteps, (x.size(0),), device=x.device)
        x_t = self.diffusion.q_sample(x, timestep, noise)
        noise_pred = self.net(x_t, timestep, z)

        diff_sq = (noise_pred - noise).pow(2)
        channel_weights = getattr(self, "_quantvla_phys_channel_weights", None)
        if torch.is_tensor(channel_weights) and channel_weights.numel() == diff_sq.shape[-1]:
            weights = channel_weights.to(device=diff_sq.device, dtype=diff_sq.dtype).view(1, 1, -1)
            diff_sq = diff_sq * weights
        return diff_sq.mean()

    action_model.loss = MethodType(_physics_weighted_loss, action_model)

    model_float_dtype = torch.float32
    for param in cogact_model.parameters():
        if torch.is_floating_point(param):
            model_float_dtype = param.dtype
            break
    use_cuda_autocast = device.type == "cuda" and model_float_dtype in (torch.float16, torch.bfloat16)

    try:
        cogact_model.eval()
        for step in range(probe_steps):
            batch_cpu = calibration_batches[step]
            seed = int(cfg.calibration_seed) + 200000 + int(step)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

            channel_weights = _build_physical_channel_weights(batch_cpu, cfg)
            if channel_weights is not None:
                setattr(action_model, "_quantvla_phys_channel_weights", channel_weights.to(device=device, dtype=torch.float32))
            elif hasattr(action_model, "_quantvla_phys_channel_weights"):
                delattr(action_model, "_quantvla_phys_channel_weights")

            cogact_model.zero_grad(set_to_none=True)
            batch = move_batch_to_device(batch_cpu, device)
            with torch.autocast(device_type="cuda", dtype=model_float_dtype, enabled=use_cuda_autocast):
                loss = compute_cogact_loss_for_calibration(
                    cogact_model,
                    batch,
                    repeated_diffusion_steps=cfg.repeated_diffusion_steps,
                )
            loss.backward()

            for name, module in scoped_modules:
                grad = module.weight.grad
                if grad is None:
                    continue
                row_score = grad.detach().abs().to(torch.float32).mean(dim=1).cpu()
                if row_score.numel() != score_sum[name].numel():
                    continue
                score_sum[name] += row_score
                score_count[name] += 1
    finally:
        if hasattr(action_model, "_quantvla_phys_channel_weights"):
            delattr(action_model, "_quantvla_phys_channel_weights")
        action_model.loss = original_loss

        cogact_model.zero_grad(set_to_none=True)
        for _, module in scoped_modules:
            if module.weight.grad is not None:
                module.weight.grad = None
            if module.bias is not None and module.bias.grad is not None:
                module.bias.grad = None

        for param, requires_grad in param_states:
            param.requires_grad_(requires_grad)

    averaged_scores: Dict[str, torch.Tensor] = {}
    valid_modules = 0
    for name, scores in score_sum.items():
        count = max(1, int(score_count.get(name, 0)))
        mean_scores = (scores / float(count)).clamp(min=0.0)
        if bool(torch.isfinite(mean_scores).all()) and mean_scores.numel() > 0:
            averaged_scores[name] = mean_scores
            valid_modules += 1

    probe_meta = {
        "probe_steps": probe_steps,
        "scored_modules": valid_modules,
        "scope": str(cfg.physical_sensitivity_scope),
    }
    return averaged_scores, probe_meta


def apply_physical_sensitivity_mixed_precision(
    cogact_model: nn.Module,
    sensitivity_scores: Dict[str, torch.Tensor],
    cfg: QuantVLAConfig,
) -> Dict[str, Any]:
    ratio = max(0.0, min(1.0, float(cfg.physical_sensitivity_high_bit_ratio)))
    high_bits = max(2, min(16, int(cfg.physical_sensitivity_high_weight_bits)))
    low_bits = max(2, min(16, int(cfg.physical_sensitivity_low_weight_bits)))
    if high_bits < low_bits:
        high_bits, low_bits = low_bits, high_bits

    scoped_modules: List[Tuple[str, PTQLinear]] = []
    for name, module in iter_named_ptq_linears(cogact_model):
        module_key = str(getattr(module, "module_name", name))
        if _is_module_in_physical_scope(module_key, str(cfg.physical_sensitivity_scope)):
            scoped_modules.append((name, module))

    if len(scoped_modules) == 0:
        return {
            "modules_assigned": 0,
            "high_bit_channels": 0,
            "low_bit_channels": 0,
            "high_bits": high_bits,
            "low_bits": low_bits,
            "scope": str(cfg.physical_sensitivity_scope),
        }

    entries: List[Tuple[str, PTQLinear, torch.Tensor]] = []
    for name, module in scoped_modules:
        score = sensitivity_scores.get(name, None)
        if score is None:
            continue
        score_tensor = torch.as_tensor(score, dtype=torch.float32).flatten()
        if score_tensor.numel() != module.out_features:
            continue
        if not bool(torch.isfinite(score_tensor).all()):
            continue
        entries.append((name, module, score_tensor))

    if len(entries) == 0:
        for _, module in scoped_modules:
            module.set_adaptive_weight_bits_(
                torch.full((module.out_features,), low_bits, dtype=torch.int16, device=module.weight.device)
            )
        total_low = int(sum(module.out_features for _, module in scoped_modules))
        return {
            "modules_assigned": len(scoped_modules),
            "high_bit_channels": 0,
            "low_bit_channels": total_low,
            "high_bits": high_bits,
            "low_bits": low_bits,
            "scope": str(cfg.physical_sensitivity_scope),
            "reason": "no_valid_scores",
        }

    all_scores = torch.cat([score for _, _, score in entries], dim=0)
    total_channels = int(all_scores.numel())
    high_count = int(math.ceil(total_channels * ratio))
    high_count = max(0, min(total_channels, high_count))

    threshold = None
    if high_count > 0:
        top_values = torch.topk(all_scores, k=high_count, largest=True, sorted=True).values
        threshold = float(top_values[-1].item())

    high_assigned = 0
    low_assigned = 0
    for _, module, score in entries:
        bits = torch.full((module.out_features,), low_bits, dtype=torch.int16)
        if threshold is not None:
            high_mask = score >= float(threshold)
            bits[high_mask] = int(high_bits)
        high_assigned += int((bits == int(high_bits)).sum().item())
        low_assigned += int((bits == int(low_bits)).sum().item())
        module.set_adaptive_weight_bits_(bits.to(device=module.weight.device))

    # Modules in scope but without a valid score fall back to low-bit assignment.
    scored_module_names = {name for name, _, _ in entries}
    for name, module in scoped_modules:
        if name in scored_module_names:
            continue
        bits = torch.full((module.out_features,), low_bits, dtype=torch.int16, device=module.weight.device)
        module.set_adaptive_weight_bits_(bits)
        low_assigned += int(module.out_features)

    return {
        "modules_assigned": len(scoped_modules),
        "high_bit_channels": int(high_assigned),
        "low_bit_channels": int(low_assigned),
        "high_bits": int(high_bits),
        "low_bits": int(low_bits),
        "high_ratio_target": float(ratio),
        "high_ratio_actual": float(high_assigned) / max(1.0, float(high_assigned + low_assigned)),
        "scope": str(cfg.physical_sensitivity_scope),
    }


def quantvla_calibrate(
    cogact_model: nn.Module,
    calibration_batches: Sequence[Dict[str, Any]],
    device: torch.device,
    cfg: QuantVLAConfig,
) -> Dict[str, Any]:
    if bool(cfg.progress_bar):
        print("[QuantVLA] Stage 1/4: teacher statistics", flush=True)

    teacher_stats = run_quantvla_stat_pass(
        cogact_model=cogact_model,
        calibration_batches=calibration_batches,
        device=device,
        cfg=cfg,
        collect_stats=True,
        observe_activations=False,
        reset_observers=False,
        seed_base=cfg.calibration_seed,
        progress_desc="QuantVLA teacher pass",
    )

    if bool(cfg.progress_bar):
        print("[QuantVLA] Stage 2/4: wrapping PTQ layers (pre-rotate/cache)", flush=True)

    wrapped_modules = apply_quantvla_wrappers_to_cogact(cogact_model, cfg)
    cache_summary = summarize_pre_rotate_cache(cogact_model)

    physical_probe_meta: Dict[str, Any] = {}
    physical_allocation_meta: Dict[str, Any] = {}
    if bool(getattr(cfg, "physical_sensitivity_enable", False)):
        if bool(cfg.progress_bar):
            print("[QuantVLA] Stage 2.5/4: Jacobian-guided physical sensitivity probing", flush=True)

        sensitivity_scores, physical_probe_meta = collect_physical_sensitivity_scores(
            cogact_model=cogact_model,
            calibration_batches=calibration_batches,
            device=device,
            cfg=cfg,
        )
        physical_allocation_meta = apply_physical_sensitivity_mixed_precision(
            cogact_model=cogact_model,
            sensitivity_scores=sensitivity_scores,
            cfg=cfg,
        )

        if bool(cfg.progress_bar):
            print(
                "[QuantVLA] Physical sensitivity allocation: "
                f"modules={physical_allocation_meta.get('modules_assigned', 0)}, "
                f"high={physical_allocation_meta.get('high_bit_channels', 0)}, "
                f"low={physical_allocation_meta.get('low_bit_channels', 0)}, "
                f"bits=({physical_allocation_meta.get('low_bits', 0)}->{physical_allocation_meta.get('high_bits', 0)})",
                flush=True,
            )

    if bool(cfg.progress_bar):
        print(
            "[QuantVLA] Pre-rotate cache summary: "
            f"hits={cache_summary.get('hits', 0)}, "
            f"misses={cache_summary.get('misses', 0)}",
            flush=True,
        )

    if bool(cfg.progress_bar):
        print("[QuantVLA] Stage 3/4: quantized statistics", flush=True)

    quant_stats = run_quantvla_stat_pass(
        cogact_model=cogact_model,
        calibration_batches=calibration_batches,
        device=device,
        cfg=cfg,
        collect_stats=True,
        observe_activations=True,
        reset_observers=True,
        seed_base=cfg.calibration_seed,
        progress_desc="QuantVLA quant pass",
    )

    atm_alphas = apply_atm_calibration(cogact_model, teacher_stats, quant_stats, cfg)
    ohb_betas = apply_ohb_calibration(cogact_model, teacher_stats, quant_stats, cfg)

    atm_layers = fold_atm_alpha_into_attention_qkv(cogact_model, atm_alphas)
    ohb_layers = fold_ohb_beta_scalar_into_attention_proj(cogact_model, ohb_betas)

    lvc_affine_meta: Dict[str, Any] = {}
    if bool(getattr(cfg, "lvc_affine_enable", False)):
        dense_enabled = bool(getattr(cfg, "lvc_affine_dense_enable", False))
        if bool(cfg.progress_bar):
            if dense_enabled:
                print("[QuantVLA] Stage 3.5/4: LV->Action dense covariance compensation", flush=True)
            else:
                print("[QuantVLA] Stage 3.5/4: LV->Action affine moment compensation", flush=True)

        if dense_enabled:
            lvc_affine_meta = apply_lvc_dense_calibration(cogact_model, teacher_stats, quant_stats, cfg)
        else:
            lvc_affine_meta = apply_lvc_affine_calibration(cogact_model, teacher_stats, quant_stats, cfg)

        if bool(cfg.progress_bar):
            dense_tag = " dense" if bool(lvc_affine_meta.get("dense", False)) else ""
            print(
                f"[QuantVLA] LV->Action{dense_tag} affine: "
                f"available={lvc_affine_meta.get('modules_available', 0)}, "
                f"applied={lvc_affine_meta.get('modules_applied', 0)}",
                flush=True,
            )

    if bool(cfg.progress_bar):
        print("[QuantVLA] Stage 4/4: finalize activation scales", flush=True)

    run_quantvla_stat_pass(
        cogact_model=cogact_model,
        calibration_batches=calibration_batches,
        device=device,
        cfg=cfg,
        collect_stats=False,
        observe_activations=True,
        reset_observers=True,
        seed_base=cfg.calibration_seed + 100000,
        progress_desc="QuantVLA finalize act scales",
    )

    set_ptq_observers(
        cogact_model,
        enabled=False,
        reset=False,
        runtime_activation_quant=bool(cfg.enable_runtime_act_quant_inference),
    )

    teacher_stats_report = _strip_heavy_lvc_second_order(teacher_stats)
    quant_stats_report = _strip_heavy_lvc_second_order(quant_stats)

    summary = {
        "calibration_steps": len(calibration_batches),
        "llm_wrapped_count": len(wrapped_modules.get("llm", ())),
        "dit_mlp_wrapped_count": len(wrapped_modules.get("dit_mlp", ())),
        "ptq_linear_count": count_ptq_linears(cogact_model),
        "atm_layers": atm_layers,
        "ohb_layers": ohb_layers,
        "pre_rotate_enable": bool(cfg.pre_rotate_enable),
        "pre_rotate_permute": bool(cfg.pre_rotate_permute),
        "pre_rotate_rin": bool(cfg.pre_rotate_rin),
        "pre_rotate_rout": bool(cfg.pre_rotate_rout),
        "pre_rotate_rout_mode": str(cfg.pre_rotate_rout_mode),
        "pre_rotate_block_size": int(cfg.pre_rotate_block_size),
        "pre_rotate_block_out_size": int(cfg.pre_rotate_block_out_size),
        "pre_rotate_svd_device": str(cfg.pre_rotate_svd_device),
        "pre_rotate_cache_enabled": bool(cfg.pre_rotate_cache_enable),
        "pre_rotate_cache_hits": int(cache_summary.get("hits", 0)),
        "pre_rotate_cache_misses": int(cache_summary.get("misses", 0)),
        "lvc_affine_enabled": bool(getattr(cfg, "lvc_affine_enable", False)),
        "lvc_affine_dense_enabled": bool(getattr(cfg, "lvc_affine_dense_enable", False)),
        "lvc_affine_dense_mode": bool(lvc_affine_meta.get("dense", False)),
        "lvc_affine_modules_available": int(lvc_affine_meta.get("modules_available", 0)),
        "lvc_affine_modules_applied": int(lvc_affine_meta.get("modules_applied", 0)),
        "lvc_affine_fp16_bypass_applied": int(lvc_affine_meta.get("fp16_bypass_applied", 0)),
        "lvc_affine_skipped_large_dim": int(lvc_affine_meta.get("skipped_large_dim", 0)),
        "physical_sensitivity_enabled": bool(getattr(cfg, "physical_sensitivity_enable", False)),
        "physical_sensitivity_probe_steps": int(physical_probe_meta.get("probe_steps", 0)),
        "physical_sensitivity_scored_modules": int(physical_probe_meta.get("scored_modules", 0)),
        "physical_sensitivity_modules_assigned": int(physical_allocation_meta.get("modules_assigned", 0)),
        "physical_sensitivity_high_channels": int(physical_allocation_meta.get("high_bit_channels", 0)),
        "physical_sensitivity_low_channels": int(physical_allocation_meta.get("low_bit_channels", 0)),
        "physical_sensitivity_high_bits": int(physical_allocation_meta.get("high_bits", 0)),
        "physical_sensitivity_low_bits": int(physical_allocation_meta.get("low_bits", 0)),
    }

    return {
        "wrapped_modules": {
            "llm": list(wrapped_modules.get("llm", ())),
            "dit_mlp": list(wrapped_modules.get("dit_mlp", ())),
        },
        "teacher_stats": teacher_stats_report,
        "quantized_stats": quant_stats_report,
        "folded_into_weights": True,
        "atm_alpha": atm_alphas,
        "ohb_beta": ohb_betas,
        "ohb_beta_perhead": {},
        "lvc_affine": lvc_affine_meta,
        "physical_sensitivity": {
            "probe": physical_probe_meta,
            "allocation": physical_allocation_meta,
        },
        "summary": summary,
    }

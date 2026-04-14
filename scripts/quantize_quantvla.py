"""
quantize_quantvla.py

QuantVLA-style post-training quantization entrypoint for CogACT.
"""

import os
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import draccus
import torch
from torch.utils.data import DataLoader

try:
    from tqdm.auto import tqdm
except Exception:
    tqdm = None

from prismatic.overwatch import initialize_overwatch
from prismatic.vla import get_vla_dataset_and_collator

from vla import load_vla
from vla.quantvla_ptq import QuantVLAConfig, clone_batch_to_cpu, quantvla_calibrate

os.environ["TOKENIZERS_PARALLELISM"] = "false"

overwatch = initialize_overwatch(__name__)


def _create_stage_bar(enabled: bool, total: int):
    if (not enabled) or total <= 0 or tqdm is None:
        return None
    return tqdm(total=total, desc="QuantVLA CKPT", dynamic_ncols=True)


def _stage_update(stage_bar, message: str) -> None:
    if stage_bar is not None:
        stage_bar.set_postfix_str(message)
        stage_bar.update(1)
    else:
        overwatch.info(f"[Stage] {message}")


@dataclass
class QuantizeConfig:
    pretrained_checkpoint: Path
    output_checkpoint: Path = Path("runs/quantized/cogact-quantvla.pt")
    data_root_dir: Path = Path("/home/xusiyuan/BridgeData")
    data_mix: str = "bridge"
    hf_token: Union[str, Path] = Path(".hf_token")
    action_model_type: str = "DiT-B"
    action_dim: int = 7
    future_action_window_size: int = 15
    past_action_window_size: int = 0
    use_ema: bool = False
    calibration_batch_size: int = 1
    load_all_data_for_training: bool = True
    shuffle_buffer_size: int = 100_000
    device: str = "cuda"
    use_bf16: bool = True
    quantvla: QuantVLAConfig = field(default_factory=lambda: QuantVLAConfig(enable=True))

    def __post_init__(self) -> None:
        self.quantvla.enable = True
        self.quantvla.calibrate_steps = max(1, int(self.quantvla.calibrate_steps))
        # Keep dense LV->A compensation disabled by default in this entrypoint.
        self.quantvla.lvc_affine_dense_enable = False
        self.quantvla.lvc_affine_dense_fp16_bypass_enable = False


def _resolve_hf_token(hf_token_cfg: Union[str, Path]) -> Optional[str]:
    if isinstance(hf_token_cfg, Path):
        if hf_token_cfg.exists():
            return hf_token_cfg.read_text().strip()
        return None

    token_name = str(hf_token_cfg)
    if token_name in os.environ:
        return os.environ[token_name]
    return None


def _cpu_state_dict(module: torch.nn.Module) -> Dict[str, Any]:
    state = module.state_dict()
    output: Dict[str, Any] = {}
    for key, value in state.items():
        if key.endswith("weight_master") or key.endswith("bias_master"):
            continue
        if torch.is_tensor(value):
            output[key] = value.detach().cpu()
        else:
            output[key] = value
    return output


def _extract_action_xy_from_batch(batch_cpu: Dict[str, Any], action_timestep: int) -> Optional[Tuple[float, float]]:
    actions = batch_cpu.get("actions", None)
    if not torch.is_tensor(actions):
        return None

    data = actions.detach().to(torch.float32)
    if data.ndim == 3:
        timestep = max(0, min(int(action_timestep), int(data.shape[1]) - 1))
        if data.shape[2] < 2:
            return None
        xy = data[:, timestep, :2]
    elif data.ndim == 2:
        if data.shape[1] < 2:
            return None
        xy = data[:, :2]
    else:
        return None

    if xy.numel() == 0:
        return None
    return float(xy[:, 0].mean().item()), float(xy[:, 1].mean().item())


def _build_spatial_edges(coords: Sequence[Tuple[float, float]], bins: int) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    if len(coords) == 0:
        return None

    xs = torch.tensor([c[0] for c in coords], dtype=torch.float32)
    ys = torch.tensor([c[1] for c in coords], dtype=torch.float32)

    x_min, x_max = float(xs.min().item()), float(xs.max().item())
    y_min, y_max = float(ys.min().item()), float(ys.max().item())

    if abs(x_max - x_min) < 1e-8:
        x_min -= 1e-3
        x_max += 1e-3
    if abs(y_max - y_min) < 1e-8:
        y_min -= 1e-3
        y_max += 1e-3

    x_edges = torch.linspace(x_min, x_max, int(bins) + 1, dtype=torch.float32)
    y_edges = torch.linspace(y_min, y_max, int(bins) + 1, dtype=torch.float32)
    return x_edges, y_edges


def _spatial_bin_index(
    coord: Optional[Tuple[float, float]],
    edges: Optional[Tuple[torch.Tensor, torch.Tensor]],
    bins: int,
) -> Optional[int]:
    if coord is None or edges is None:
        return None

    x_edges, y_edges = edges
    x, y = coord
    x_bin = int(torch.bucketize(torch.tensor(x, dtype=torch.float32), x_edges[1:-1], right=False).item())
    y_bin = int(torch.bucketize(torch.tensor(y, dtype=torch.float32), y_edges[1:-1], right=False).item())

    x_bin = max(0, min(int(bins) - 1, x_bin))
    y_bin = max(0, min(int(bins) - 1, y_bin))
    return x_bin * int(bins) + y_bin


def _collect_spatial_balanced_calibration_batches(
    dataloader: DataLoader,
    calibrate_steps: int,
    bins: int,
    warmup_steps: int,
    action_timestep: int,
    calib_bar,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    target = max(1, int(calibrate_steps))
    bins = max(1, int(bins))
    warmup_steps = max(1, int(warmup_steps))
    per_bin_quota = max(1, int(math.ceil(float(target) / float(bins * bins))))

    iterator = iter(dataloader)
    warmup_payload: List[Tuple[Dict[str, Any], Optional[Tuple[float, float]]]] = []
    for _ in range(warmup_steps):
        try:
            batch = next(iterator)
        except StopIteration:
            break
        batch_cpu = clone_batch_to_cpu(batch)
        coord = _extract_action_xy_from_batch(batch_cpu, action_timestep=action_timestep)
        warmup_payload.append((batch_cpu, coord))

    if len(warmup_payload) == 0:
        return [], {
            "strategy": "spatial-balanced",
            "bins": bins,
            "quota": per_bin_quota,
            "warmup_steps": 0,
            "coords_found": 0,
            "selected_by_bin": {},
            "fallback_selected": 0,
        }

    warmup_coords = [coord for _, coord in warmup_payload if coord is not None]
    edges = _build_spatial_edges(warmup_coords, bins=bins)

    calibration_batches: List[Dict[str, Any]] = []
    fallback_batches: List[Dict[str, Any]] = []
    bin_counts: Dict[int, int] = defaultdict(int)

    def _try_select(batch_cpu: Dict[str, Any], coord: Optional[Tuple[float, float]]) -> None:
        if len(calibration_batches) >= target:
            return

        selected = False
        bin_idx = _spatial_bin_index(coord, edges=edges, bins=bins)
        if bin_idx is not None and bin_counts[bin_idx] < per_bin_quota:
            calibration_batches.append(batch_cpu)
            bin_counts[bin_idx] += 1
            selected = True
            if calib_bar is not None:
                calib_bar.update(1)

        if (not selected) and len(fallback_batches) < target:
            fallback_batches.append(batch_cpu)

    for batch_cpu, coord in warmup_payload:
        _try_select(batch_cpu, coord)

    while len(calibration_batches) < target:
        try:
            batch = next(iterator)
        except StopIteration:
            break
        batch_cpu = clone_batch_to_cpu(batch)
        coord = _extract_action_xy_from_batch(batch_cpu, action_timestep=action_timestep)
        _try_select(batch_cpu, coord)

    if len(calibration_batches) < target:
        needed = target - len(calibration_batches)
        for batch_cpu in fallback_batches[:needed]:
            calibration_batches.append(batch_cpu)
            if calib_bar is not None:
                calib_bar.update(1)

    selected_by_bin = {str(k): int(v) for k, v in sorted(bin_counts.items())}
    stats = {
        "strategy": "spatial-balanced",
        "bins": bins,
        "quota": per_bin_quota,
        "warmup_steps": len(warmup_payload),
        "coords_found": len(warmup_coords),
        "selected_by_bin": selected_by_bin,
        "fallback_selected": max(0, len(calibration_batches) - int(sum(bin_counts.values()))),
    }
    return calibration_batches, stats


@draccus.wrap()
def quantize(cfg: QuantizeConfig) -> None:
    if not cfg.pretrained_checkpoint.exists():
        raise FileNotFoundError(f"Missing checkpoint: {cfg.pretrained_checkpoint}")

    stage_bar = _create_stage_bar(bool(cfg.quantvla.progress_bar), total=8)

    hf_token = _resolve_hf_token(cfg.hf_token)
    _stage_update(stage_bar, "Resolve HF token")

    overwatch.info(f"Loading CogACT checkpoint from `{cfg.pretrained_checkpoint}`")
    cogact = load_vla(
        cfg.pretrained_checkpoint,
        hf_token=hf_token,
        load_for_training=False,
        action_model_type=cfg.action_model_type,
        action_dim=cfg.action_dim,
        future_action_window_size=cfg.future_action_window_size,
        past_action_window_size=cfg.past_action_window_size,
        use_ema=cfg.use_ema,
    )
    _stage_update(stage_bar, "Load pretrained model")

    if cfg.device.startswith("cuda") and not torch.cuda.is_available():
        overwatch.warning("CUDA is unavailable; falling back to CPU for QuantVLA calibration.")
    device = torch.device(cfg.device if (not cfg.device.startswith("cuda") or torch.cuda.is_available()) else "cpu")

    cogact = cogact.to(device=device)
    if cfg.use_bf16 and device.type == "cuda":
        cogact = cogact.to(dtype=torch.bfloat16)

    cogact.eval()
    _stage_update(stage_bar, f"Move model to {device}")

    overwatch.info(f"Building calibration dataset from mix `{cfg.data_mix}`")
    vla_dataset, _, collator = get_vla_dataset_and_collator(
        cfg.data_root_dir,
        cfg.data_mix,
        image_transform=cogact.vision_backbone.get_image_transform(),
        tokenizer=cogact.llm_backbone.get_tokenizer(),
        prompt_builder_fn=cogact.llm_backbone.prompt_builder_fn,
        default_image_resolution=cogact.vision_backbone.default_image_resolution,
        shuffle_buffer_size=cfg.shuffle_buffer_size,
        image_aug=False,
        load_all_data_for_training=cfg.load_all_data_for_training,
        future_action_window_size=cogact.future_action_window_size,
        past_action_window_size=cogact.past_action_window_size,
    )
    _stage_update(stage_bar, "Build calibration dataset")

    dataloader = DataLoader(
        vla_dataset,
        batch_size=cfg.calibration_batch_size,
        sampler=None,
        collate_fn=collator,
        num_workers=0,
    )

    calibration_batches = []
    calib_bar = None
    if bool(cfg.quantvla.progress_bar) and tqdm is not None:
        calib_bar = tqdm(
            total=int(cfg.quantvla.calibrate_steps),
            desc="Collect calibration batches",
            leave=False,
            dynamic_ncols=True,
        )

    if bool(getattr(cfg.quantvla, "spatial_balanced_calibration", False)):
        bins = int(getattr(cfg.quantvla, "spatial_balance_bins", 4))
        warmup_steps = int(getattr(cfg.quantvla, "spatial_balance_warmup_steps", 64))
        action_timestep = int(getattr(cfg.quantvla, "spatial_balance_action_timestep", 0))
        calibration_batches, spatial_stats = _collect_spatial_balanced_calibration_batches(
            dataloader=dataloader,
            calibrate_steps=int(cfg.quantvla.calibrate_steps),
            bins=bins,
            warmup_steps=warmup_steps,
            action_timestep=action_timestep,
            calib_bar=calib_bar,
        )
        overwatch.info(
            "Spatial-balanced calibration enabled: "
            f"bins={spatial_stats.get('bins')}x{spatial_stats.get('bins')}, "
            f"quota={spatial_stats.get('quota')}, "
            f"warmup={spatial_stats.get('warmup_steps')}, "
            f"coords_found={spatial_stats.get('coords_found')}, "
            f"fallback_selected={spatial_stats.get('fallback_selected')}, "
            f"selected_by_bin={spatial_stats.get('selected_by_bin')}"
        )
    else:
        for step, batch in enumerate(dataloader):
            if step >= cfg.quantvla.calibrate_steps:
                break
            calibration_batches.append(clone_batch_to_cpu(batch))
            if calib_bar is not None:
                calib_bar.update(1)

    if calib_bar is not None:
        calib_bar.close()

    if len(calibration_batches) == 0:
        raise RuntimeError("No calibration batches were collected; please verify dataset config and paths.")

    _stage_update(stage_bar, f"Collected {len(calibration_batches)} batches")

    overwatch.info(
        f"Running QuantVLA calibration with {len(calibration_batches)} batches "
        f"(W{cfg.quantvla.llm_weight_bits}A{cfg.quantvla.llm_act_bits} for LLM; "
        f"W{cfg.quantvla.dit_mlp_weight_bits}A{cfg.quantvla.dit_mlp_act_bits} for DiT MLP; "
        f"weight_scale_mode={cfg.quantvla.weight_scale_mode}; "
        f"pre_rotate={cfg.quantvla.pre_rotate_enable}, "
        f"permute={cfg.quantvla.pre_rotate_permute}, "
        f"R_in={cfg.quantvla.pre_rotate_rin}, "
        f"R_out={cfg.quantvla.pre_rotate_rout}, "
        f"R_out_mode={cfg.quantvla.pre_rotate_rout_mode}, "
        f"svd_device={cfg.quantvla.pre_rotate_svd_device}, "
        f"cache={cfg.quantvla.pre_rotate_cache_enable}, "
        f"cache_dir={cfg.quantvla.pre_rotate_cache_dir})"
    )

    report = quantvla_calibrate(
        cogact_model=cogact,
        calibration_batches=calibration_batches,
        device=device,
        cfg=cfg.quantvla,
    )
    _stage_update(stage_bar, "QuantVLA calibration")

    raw_checkpoint = torch.load(cfg.pretrained_checkpoint, map_location="cpu")
    if "model" not in raw_checkpoint:
        raise KeyError("Checkpoint format error: missing top-level `model` key.")

    _stage_update(stage_bar, "Load base checkpoint")

    raw_checkpoint["model"]["projector"] = _cpu_state_dict(cogact.vlm.projector)
    raw_checkpoint["model"]["llm_backbone"] = _cpu_state_dict(cogact.vlm.llm_backbone)

    if "vision_backbone" in raw_checkpoint["model"]:
        raw_checkpoint["model"]["vision_backbone"] = _cpu_state_dict(cogact.vlm.vision_backbone)

    raw_checkpoint["model"]["action_model"] = _cpu_state_dict(cogact.action_model)

    if cfg.use_ema and hasattr(cogact, "ema_diffusion"):
        raw_checkpoint["model"]["ema_diffusion"] = _cpu_state_dict(cogact.ema_diffusion)

    raw_checkpoint["quantvla"] = {
        "enabled": True,
        "config": cfg.quantvla.to_dict(),
        "report": report,
    }

    cfg.output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if stage_bar is not None:
        stage_bar.set_postfix_str("Saving checkpoint (can take a while)")
    torch.save(raw_checkpoint, cfg.output_checkpoint)
    _stage_update(stage_bar, "Save quantized checkpoint")

    if stage_bar is not None:
        stage_bar.close()

    summary = report.get("summary", {})
    overwatch.info(
        f"Saved QuantVLA checkpoint to `{cfg.output_checkpoint}` | "
        f"LLM wrapped={summary.get('llm_wrapped_count', 0)} | "
        f"DiT MLP wrapped={summary.get('dit_mlp_wrapped_count', 0)} | "
        f"ATM layers={summary.get('atm_layers', 0)} | "
        f"OHB layers={summary.get('ohb_layers', 0)} | "
        f"pre-rotate cache hits={summary.get('pre_rotate_cache_hits', 0)} | "
        f"misses={summary.get('pre_rotate_cache_misses', 0)}"
    )


if __name__ == "__main__":
    quantize()

# DA-PTQ for CogACT

This repository is configured for DA-PTQ (Distribution-Aware Post-Training Quantization) experiments on CogACT.

## Overview
DA-PTQ in this codebase combines:
- PTQLinear-based low-bit quantization for selected LLM and DiT MLP layers
- Pre-rotation (optional) for improved quantization robustness
- Optional LV-to-Action affine compensation
- Optional physical-sensitivity mixed precision (channel-wise high/low bit assignment)

Core implementation files:
- `scripts/quantize_quantvla.py`
- `vla/quantvla_ptq.py`
- `vla/cogactvla.py`

## Environment
Recommended:
- Python 3.10
- PyTorch >= 2.2
- CUDA >= 12.0

Setup:
```bash
conda create -n da-ptq python=3.10 -y
conda activate da-ptq
pip install -e .
```

If you need training dependencies:
```bash
pip install -e .[train]
```

## Quick Start (DA-PTQ)
Run a full DA-PTQ calibration and export a quantized checkpoint:

```bash
cd /home/xusiyuan/CogACT

LVC_AFFINE_ENABLE="${LVC_AFFINE_ENABLE:-False}"
LVC_AFFINE_DENSE_ENABLE="${LVC_AFFINE_DENSE_ENABLE:-False}"
LVC_AFFINE_GROUP_SIZE="${LVC_AFFINE_GROUP_SIZE:-32}"
LVC_AFFINE_GROUP_SHRINK="${LVC_AFFINE_GROUP_SHRINK:-0.55}"

CUDA_VISIBLE_DEVICES=0 python scripts/quantize_quantvla.py \
  --pretrained_checkpoint /path/to/CogACT-Base.pt \
  --output_checkpoint /path/to/cogact_da_ptq.pt \
  --data_root_dir /path/to/Bridge \
  --data_mix bridge \
  --device cuda:0 \
  --use_bf16 True \
  --calibration_batch_size 1 \
  --quantvla.calibrate_steps 512 \
  --quantvla.spatial_balanced_calibration True \
  --quantvla.spatial_balance_bins 6 \
  --quantvla.spatial_balance_warmup_steps 128 \
  --quantvla.pre_rotate_enable True \
  --quantvla.pre_rotate_permute True \
  --quantvla.pre_rotate_rin True \
  --quantvla.pre_rotate_rout True \
  --quantvla.pre_rotate_rout_mode restore \
  --quantvla.pre_rotate_block_size 16 \
  --quantvla.pre_rotate_block_out_size 16 \
  --quantvla.pre_rotate_lambda_smooth 0.15 \
  --quantvla.pre_rotate_svd_device cuda \
  --quantvla.pre_rotate_cache_enable True \
  --quantvla.pre_rotate_cache_dir /home/xusiyuan/CogACT/.cache/quantvla_pre_rotate \
  --quantvla.lvc_affine_enable "${LVC_AFFINE_ENABLE}" \
  --quantvla.lvc_affine_dense_enable "${LVC_AFFINE_DENSE_ENABLE}" \
  --quantvla.lvc_affine_group_size "${LVC_AFFINE_GROUP_SIZE}" \
  --quantvla.lvc_affine_group_shrink "${LVC_AFFINE_GROUP_SHRINK}" \
  --quantvla.progress_bar True \
  --quantvla.weight_scale_mode mse \
  --quantvla.dit_skip_first_blocks 0 \
  --quantvla.dit_skip_last_blocks 2 \
  --quantvla.physical_sensitivity_enable True \
  --quantvla.physical_sensitivity_probe_steps 16 \
  --quantvla.physical_sensitivity_scope dit_mlp \
  --quantvla.physical_sensitivity_high_bit_ratio 0.30 \
  --quantvla.physical_sensitivity_high_weight_bits 16 \
  --quantvla.physical_sensitivity_low_weight_bits 4 \
  --quantvla.physical_sensitivity_action_timestep 0 \
  --quantvla.physical_sensitivity_joint_dims 7 \
  --quantvla.physical_sensitivity_gain 1.6 \
  --quantvla.physical_sensitivity_damping 3e-4 \
  --quantvla.physical_sensitivity_translation_weight 1.8 \
  --quantvla.physical_sensitivity_rotation_weight 0.15
```

## Output
After completion, the output checkpoint stores:
- quantized model weights
- `quantvla.config`
- `quantvla.report`

These metadata are used for restoring DA-PTQ behavior at inference.

## Evaluate in SimplerEnv
Use your SimplerEnv script with explicit normalization settings:
- `--policy-setup google_robot`
- `--unnorm-key fractal20220817_data`

For local quantized checkpoints, set:
- `COGACT_VLA_CONFIG_JSON`
- `COGACT_VLA_DATASET_STATS_JSON`

Then run your selected task script under:
- `sim_cogact/scripts/`

## Notes
- If VRAM is tight, reduce `--quantvla.calibrate_steps`.
- If quality drops, first disable optional components one by one:
  1. physical sensitivity
  2. lvc affine
  3. pre-rotation
- Keep seed and calibration settings fixed when comparing ablations.

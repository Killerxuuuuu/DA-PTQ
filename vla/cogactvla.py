"""
cogactvla.py

"""

from __future__ import annotations

from contextlib import nullcontext
from functools import partial
from pathlib import Path
from typing import Callable, Dict, List, Optional, Type, Union, Tuple
from copy import deepcopy

import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from torch.distributed.fsdp.wrap import _module_wrap_policy, _or_policy
from torch.nn.utils.rnn import pad_sequence
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers import LlamaTokenizerFast

from prismatic.models.backbones.llm import LLMBackbone
from prismatic.models.backbones.llm.prompting import PromptBuilder
from prismatic.models.backbones.vision import VisionBackbone
from prismatic.models.vlms.base_vlm import VLM
from prismatic.models.vlms.prismatic import PrismaticVLM
from prismatic.overwatch import initialize_overwatch
from prismatic.util.nn_utils import FusedMLPProjector, LinearProjector, MLPProjector

from action_model.action_model import ActionModel
from action_model.models import DiT

# Initialize Overwatch =>> Wraps `logging.Logger`
overwatch = initialize_overwatch(__name__)


# HuggingFace Default / LLaMa-2 IGNORE_INDEX (for labels)
IGNORE_INDEX = -100


class CogACT(nn.Module):
    def __init__(
        self,
        vlm: PrismaticVLM,
        action_model_type: str = 'DiT-B',
        token_size: int = 4096,
        action_dim: int = 7,
        future_action_window_size: int = 15,
        past_action_window_size: int = 0,
        use_ema: bool = False,
        norm_stats: Dict[str, Dict[str, Dict[str, Dict[str, List[float]]]]] = None,
        **kwargs,
    ) -> None:
        super().__init__()
        
        self.action_model = ActionModel(model_type = action_model_type, 
                                            token_size = token_size, 
                                            in_channels = action_dim, 
                                            future_action_window_size = future_action_window_size, 
                                            past_action_window_size = past_action_window_size)
        self.vlm = vlm
        self.future_action_window_size = future_action_window_size
        self.past_action_window_size = past_action_window_size
        self.use_ema = use_ema
        if self.use_ema:
            self.ema_diffusion = deepcopy(self.action_model)
            self.ema_diffusion.requires_grad_(False)
            self.all_module_keys = ['action_model', 'ema_diffusion']
        else:
            self.all_module_keys = ['action_model']
        for module_keys in self.vlm.all_module_keys:
            self.all_module_keys.append("vlm." + module_keys)

        # Diffusion head is always trainable
        self._trainable_module_keys = ['action_model']
        self.norm_stats = norm_stats

    @property
    def trainable_module_keys(self) -> List[str]:
        keys = []
        for module_keys in self.vlm.trainable_module_keys:
            keys.append("vlm." + module_keys)
        keys += self._trainable_module_keys
        return keys
    
    @property
    def llm_backbone(self) -> LLMBackbone:
        return self.vlm.llm_backbone
    
    @property
    def vision_backbone(self) -> VisionBackbone:
        return self.vlm.vision_backbone
    
    def freeze_backbones(self, stage):
        self.vlm.freeze_backbones(stage)

    def _align_llm_rotary_buffers_to_device(self, llm_device: torch.device) -> None:
        target_device = torch.device(llm_device)
        cached = getattr(self, "_rotary_aligned_device", None)
        if cached == str(target_device):
            return

        moved_count = 0
        llm_module = self.vlm.llm_backbone.llm

        for module in llm_module.modules():
            rotary_emb = getattr(module, "rotary_emb", None)
            if rotary_emb is None:
                continue

            buffer_dict = getattr(rotary_emb, "_buffers", None)
            if not isinstance(buffer_dict, dict):
                continue

            for buffer_name, buffer_value in list(buffer_dict.items()):
                if not torch.is_tensor(buffer_value):
                    continue
                if buffer_value.device == target_device:
                    continue
                buffer_dict[buffer_name] = buffer_value.to(device=target_device)
                moved_count += 1

        self._rotary_aligned_device = str(target_device)
        if moved_count > 0:
            overwatch.info(f"Aligned {moved_count} rotary buffers to `{target_device}` for stable generation.")

    @staticmethod
    def _resolve_sqap_range(sqap: Optional[Dict[str, torch.Tensor]], key: str) -> Optional[Tuple[float, float]]:
        if not isinstance(sqap, dict):
            return None
        ptqe_ranges = sqap.get("ptqe_ranges")
        if not isinstance(ptqe_ranges, dict):
            return None
        range_value = ptqe_ranges.get(key)
        if isinstance(range_value, (list, tuple)) and len(range_value) == 2:
            try:
                return float(range_value[0]), float(range_value[1])
            except (TypeError, ValueError):
                return None
        return None

    @staticmethod
    def _sqap_fake_quantize_ste(
        tensor: torch.Tensor,
        num_bits: int,
        clip_range: Optional[Tuple[float, float]] = None,
    ) -> torch.Tensor:
        if not torch.is_floating_point(tensor) or num_bits >= 16 or tensor.numel() == 0:
            return tensor

        if clip_range is None:
            clip_abs = tensor.detach().abs().amax().clamp(min=1e-8)
        else:
            clip_abs_value = max(abs(float(clip_range[0])), abs(float(clip_range[1])), 1e-8)
            clip_abs = torch.tensor(clip_abs_value, device=tensor.device, dtype=tensor.dtype)

        qmax = float((1 << (num_bits - 1)) - 1)
        scale = clip_abs / max(qmax, 1.0)
        quant = torch.round((tensor / scale).clamp(min=-qmax, max=qmax)) * scale
        return tensor + (quant - tensor).detach()

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        actions: Optional[torch.FloatTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        repeated_diffusion_steps: int = 4,
        action_masks = None,
        sqap: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple:
        """Run a forward pass through the VLM, returning a CausalLMOutputWithPast instance (contains loss)."""
        
        output: CausalLMOutputWithPast = self.vlm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            labels=labels,
            inputs_embeds=inputs_embeds,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        # extract the last hidden state and the learnable EOS token feature
        last_hidden = output.hidden_states[-1]

        # extract the visual token number
        if self.vlm.vision_backbone.featurizer is not None:
            num_patch = self.vlm.vision_backbone.featurizer.patch_embed.num_patches
        elif hasattr(self.vlm.vision_backbone, 'siglip_featurizer') and self.vlm.vision_backbone.siglip_featurizer is not None:
            num_patch = self.vlm.vision_backbone.siglip_featurizer.patch_embed.num_patches
        else:
            raise ValueError("No vision backbone found")

        vision_hidden = last_hidden[:, :num_patch]
        language_hidden = last_hidden[:, num_patch :]

        # extract the cognition feature
        cumulative_sum = attention_mask.cumsum(dim=1)
        last_true_indices = (cumulative_sum == cumulative_sum.max(dim=1, keepdim=True)[0]).float().argmax(dim=1)  
        expanded_indices = last_true_indices.unsqueeze(-1).expand(-1, language_hidden.size(-1))  
        cognition_features = language_hidden.gather(1, expanded_indices.unsqueeze(1))  # [B, 1, D]

        if isinstance(sqap, dict) and bool(sqap.get("context_fusion", False)):
            token_keep_mask = sqap.get("token_keep_mask")
            if torch.is_tensor(token_keep_mask):
                keep_mask = token_keep_mask.to(device=vision_hidden.device, dtype=vision_hidden.dtype)
                if keep_mask.ndim == 3:
                    keep_mask = keep_mask.flatten(1)
                if keep_mask.ndim == 2 and keep_mask.shape[1] == num_patch:
                    keep_mask = keep_mask.unsqueeze(-1)
                    keep_norm = keep_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
                    preserved_context = (vision_hidden * keep_mask).sum(dim=1, keepdim=True) / keep_norm
                    cognition_features = 0.85 * cognition_features + 0.15 * preserved_context

            robot_patch_mask = sqap.get("robot_patch_mask")
            if torch.is_tensor(robot_patch_mask):
                robot_mask = robot_patch_mask.to(device=vision_hidden.device, dtype=vision_hidden.dtype)
                if robot_mask.ndim == 3:
                    robot_mask = robot_mask.flatten(1)
                if robot_mask.ndim == 2 and robot_mask.shape[1] == num_patch:
                    robot_mask = robot_mask.unsqueeze(-1)
                    robot_norm = robot_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
                    robot_context = (vision_hidden * robot_mask).sum(dim=1, keepdim=True) / robot_norm
                    cognition_features = cognition_features + 0.05 * robot_context

        actions_history = actions[:,0:self.past_action_window_size,:]
        actions_future = actions[:, -(self.future_action_window_size+1):, :]

        if isinstance(sqap, dict) and bool(sqap.get("quantize_action_path", False)):
            act_bits = int(sqap.get("act_bits", 8))
            cognition_features = self._sqap_fake_quantize_ste(
                cognition_features,
                num_bits=act_bits,
                clip_range=self._resolve_sqap_range(sqap, "cognition"),
            )
            actions_history = self._sqap_fake_quantize_ste(
                actions_history,
                num_bits=act_bits,
                clip_range=self._resolve_sqap_range(sqap, "action"),
            )
            actions_future = self._sqap_fake_quantize_ste(
                actions_future,
                num_bits=act_bits,
                clip_range=self._resolve_sqap_range(sqap, "action"),
            )
        
        # Repeat 'actions' 'repeated_diffusion_steps' times, resulting in [repeated_diffusion_steps*B, T, D]
        actions_repeated = actions_future.repeat(repeated_diffusion_steps, 1, 1)
        actions_history_repeated = actions_history.repeat(repeated_diffusion_steps, 1, 1)
        cognition_features_repeated = cognition_features.repeat(repeated_diffusion_steps, 1, 1) # [repeated_diffusion_steps*B, 1, D]

        # Action model forward and compute loss
        loss = self.action_model.loss(actions_repeated, cognition_features_repeated)
        return loss, output

    def get_fsdp_wrapping_policy(self) -> Callable:
        """Return an FSDP _or_policy over the policies returned by each individual backbone (and our VLM policy)."""
        vision_fsdp_wrapping_policy = self.vlm.vision_backbone.get_fsdp_wrapping_policy()
        llm_fsdp_wrapping_policy = self.vlm.llm_backbone.get_fsdp_wrapping_policy()

        # Get Prismatic Wrapping Policy =>> just a module wrapping policy around `self.projector` and DiT
        prismatic_fsdp_wrapping_policy = partial(
            _module_wrap_policy,
            module_classes={LinearProjector, MLPProjector, FusedMLPProjector, DiT},
        )

        # Return union (_or_) over constituent policies
        #   => Note: there is *not* a fall-through policy; any module that isn't covered by the above constituents will
        #            automatically be folded into the root VLM FSDP instance.
        return partial(
            _or_policy,
            policies=[
                vision_fsdp_wrapping_policy,
                llm_fsdp_wrapping_policy,
                prismatic_fsdp_wrapping_policy,
            ],
        )

    def load_ema_to_weights(self):
        """Load the EMA state dict to the weights."""
        if self.use_ema:
            self.action_model.load_state_dict(self.ema_diffusion.state_dict())
            del self.ema_diffusion

    @classmethod
    def from_pretrained(
        cls,
        pretrained_checkpoint: Path,
        model_id: str,
        vision_backbone: VisionBackbone,
        llm_backbone: LLMBackbone,
        enable_mixed_precision_training: bool = True,
        arch_specifier: str = "gelu-mlp",
        freeze_weights: bool = True,
        action_dim: int = 7,
        future_action_window_size: int = 15,
        past_action_window_size: int = 0,
        action_model_type: str = 'DiT-B',
        use_ema: bool = False,
        norm_stats = None,
        **kwargs,
    ) -> CogACT:

        # Load VLM backbone, borrowed from PrismaticVLM
        vlm = PrismaticVLM(
            model_id,
            vision_backbone,
            llm_backbone,
            enable_mixed_precision_training=enable_mixed_precision_training,
            arch_specifier=arch_specifier,
            **kwargs,
        )

        checkpoint_state = torch.load(pretrained_checkpoint, map_location="cpu")
        model_state_dict = checkpoint_state["model"]
        quantvla_meta = checkpoint_state.get("quantvla", None)
        quantvla_cfg = None
        if isinstance(quantvla_meta, dict) and bool(quantvla_meta.get("enabled", False)):
            try:
                from .quantvla_ptq import QuantVLAConfig

                quantvla_cfg = QuantVLAConfig.from_dict(quantvla_meta.get("config", {}))
            except Exception as exc:
                overwatch.warning(f"Failed to parse QuantVLA metadata from checkpoint: {exc}")

        assert (
            "projector" in model_state_dict and "llm_backbone" in model_state_dict
        ), "PrismaticVLM `from_pretrained` expects checkpoint with keys for `projector` AND `llm_backbone`!"

        vlm.projector.load_state_dict(model_state_dict["projector"])
        llm_state_dict = model_state_dict["llm_backbone"]
        if quantvla_cfg is None and any(".act_absmax" in key for key in llm_state_dict.keys()):
            try:
                from .quantvla_ptq import QuantVLAConfig

                quantvla_cfg = QuantVLAConfig()
                overwatch.warning("Detected PTQLinear keys in LLM state without QuantVLA metadata; using default QuantVLA config.")
            except Exception as exc:
                overwatch.warning(f"Failed to recover default QuantVLA config: {exc}")

        skip_llm_state = kwargs.get("skip_llm_state", False)

        if quantvla_cfg is not None and not skip_llm_state:
            try:
                from .quantvla_ptq import apply_quantvla_wrappers_to_llm

                wrapped_llm = apply_quantvla_wrappers_to_llm(vlm.llm_backbone.llm, quantvla_cfg)
                overwatch.info(f"Detected QuantVLA checkpoint: applied {len(wrapped_llm)} LLM PTQ wrappers before restore.")
            except Exception as exc:
                overwatch.warning(f"Failed to apply QuantVLA LLM wrappers before restore: {exc}")
        elif quantvla_cfg is not None and skip_llm_state:
            overwatch.info(
                "Quantization enabled with 4/8-bit LLM loading; skipping QuantVLA LLM PTQ wrapper restore to preserve low-bit memory footprint."
            )

        if skip_llm_state:
            has_lora = any(".lora_A." in k or ".lora_B." in k for k in llm_state_dict.keys())
            if has_lora:
                try:
                    from peft import LoraConfig, get_peft_model

                    first_lora_a_key = next(k for k in llm_state_dict.keys() if ".lora_A." in k)
                    inferred_r = int(llm_state_dict[first_lora_a_key].shape[0])

                    lora_cfg = LoraConfig(
                        r=kwargs.get("lora_r", inferred_r),
                        lora_alpha=kwargs.get("lora_alpha", 16),
                        lora_dropout=kwargs.get("lora_dropout", 0.0),
                        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"],
                        bias="none",
                        task_type="CAUSAL_LM",
                        inference_mode=True,
                    )
                    vlm.llm_backbone.llm = get_peft_model(vlm.llm_backbone.llm, lora_cfg)
                    overwatch.info("Quantization enabled: detected LoRA weights in checkpoint; initialized PEFT adapters for restore.")
                except Exception as exc:
                    overwatch.warning(f"Failed to initialize PEFT adapters for LoRA restore in quantized mode: {exc}")

            full_restore_ok = False
            try:
                load_result = vlm.llm_backbone.load_state_dict(llm_state_dict, strict=False)
                missing_keys = len(getattr(load_result, "missing_keys", []))
                unexpected_keys = len(getattr(load_result, "unexpected_keys", []))
                overwatch.info(
                    "Quantization enabled: attempted full LLM restore with strict=False "
                    f"(missing={missing_keys}, unexpected={unexpected_keys})."
                )
                full_restore_ok = True
            except Exception as exc:
                overwatch.warning(f"Full LLM restore in quantized mode failed, falling back to safe restore: {exc}")

            if not full_restore_ok:
                overwatch.info("Quantization enabled: restoring safe non-layer + LoRA keys only.")
                safe_llm_state_dict = {
                    k: v
                    for k, v in llm_state_dict.items()
                    if ("layers." not in k) or (".lora_" in k)
                }
                vlm.llm_backbone.load_state_dict(safe_llm_state_dict, strict=False)
        else:
            vlm.llm_backbone.load_state_dict(llm_state_dict, strict=(quantvla_cfg is None))

        if "vision_backbone" in model_state_dict.keys():
            vlm.vision_backbone.load_state_dict(model_state_dict["vision_backbone"])

        # Freeze Weights
        if freeze_weights:
            vlm.requires_grad_(False)
            vlm.eval()

        # Initialize CogACT
        cogact = CogACT(vlm,
                        token_size = vlm.llm_backbone.llm.lm_head.in_features,
                        action_dim = action_dim,
                        future_action_window_size = future_action_window_size,
                        past_action_window_size = past_action_window_size,
                        action_model_type = action_model_type,
                        use_ema = use_ema,
                        norm_stats = norm_stats,
                        )

        action_state_dict = model_state_dict.get("action_model", None)
        if quantvla_cfg is None and isinstance(action_state_dict, dict) and any(
            ".act_absmax" in key for key in action_state_dict.keys()
        ):
            try:
                from .quantvla_ptq import QuantVLAConfig

                quantvla_cfg = QuantVLAConfig()
                overwatch.warning(
                    "Detected PTQLinear keys in ActionModel state without QuantVLA metadata; using default QuantVLA config."
                )
            except Exception as exc:
                overwatch.warning(f"Failed to recover default QuantVLA config for ActionModel restore: {exc}")

        if quantvla_cfg is not None:
            try:
                from .quantvla_ptq import apply_quantvla_wrappers_to_dit

                wrapped_dit = apply_quantvla_wrappers_to_dit(cogact.action_model.net, quantvla_cfg)
                overwatch.info(
                    f"Detected QuantVLA checkpoint: applied {len(wrapped_dit)} DiT MLP PTQ wrappers before restore."
                )
            except Exception as exc:
                overwatch.warning(f"Failed to apply QuantVLA DiT wrappers before restore: {exc}")

        # Load ActionModel from Checkpoint
        if action_state_dict is not None:
            cogact.action_model.load_state_dict(action_state_dict, strict=(quantvla_cfg is None))
            if "ema_diffusion" in model_state_dict and use_ema:
                cogact.ema_diffusion.load_state_dict(model_state_dict["ema_diffusion"])
            elif use_ema:
                cogact.ema_diffusion.load_state_dict(action_state_dict)
        else:
            overwatch.warning("No ActionModel found in the pretrained checkpoint. Initializing a new one.")

        quantvla_report = quantvla_meta.get("report", {}) if isinstance(quantvla_meta, dict) else {}
        if isinstance(quantvla_report, dict) and len(quantvla_report) > 0:
            try:
                from .quantvla_ptq import apply_runtime_atm_ohb_from_report

                applied = apply_runtime_atm_ohb_from_report(cogact, quantvla_report)
                if (applied.get("atm_layers", 0) > 0) or (applied.get("ohb_layers", 0) > 0):
                    overwatch.info(
                        "Applied QuantVLA ATM/OHB folding from report: "
                        f"ATM layers={applied.get('atm_layers', 0)}, "
                        f"OHB layers={applied.get('ohb_layers', 0)}"
                    )
            except Exception as exc:
                overwatch.warning(f"Failed to apply QuantVLA ATM/OHB folding from report: {exc}")

        if quantvla_cfg is not None:
            try:
                from .quantvla_ptq import set_ptq_observers

                runtime_act_quant = bool(getattr(quantvla_cfg, "enable_runtime_act_quant_inference", True))
                set_ptq_observers(
                    cogact,
                    enabled=False,
                    reset=False,
                    runtime_activation_quant=runtime_act_quant,
                )
                overwatch.info(
                    "Configured QuantVLA PTQ runtime activation quantization: "
                    f"enabled={runtime_act_quant}."
                )
            except Exception as exc:
                overwatch.warning(f"Failed to configure QuantVLA PTQ runtime activation quantization: {exc}")
        return cogact        

    @torch.inference_mode()
    def predict_action(
        self, image: Image, 
        instruction: str, 
        unnorm_key: Optional[str] = None, 
        cfg_scale: float = 1.5, 
        use_ddim: bool = False,
        num_ddim_steps: int = 5,
        **kwargs: str
    ) -> np.ndarray:
        """
        Core function for VLA inference; maps input image and task instruction to continuous action.

        @param image: PIL Image as [height, width, 3]
        @param instruction: Task instruction string
        @param unnorm_key: Optional dataset name for retrieving un-normalizing statistics; if None, checks that model
                           was trained only on a single dataset, and retrieves those statistics.
        @param cfg_scale: Scaling factor for classifier-free guidance (CFG); if == 1.0, CFG is disabled.
        @param use_ddim: Use DDIM sampling instead of DDPM sampling.
        @param num_ddim_steps: Number of DDIM steps to use for sampling.

        @return Unnormalized (continuous) action vector --> end-effector deltas.
        """
        image_transform, tokenizer = self.vlm.vision_backbone.image_transform, self.vlm.llm_backbone.tokenizer
        llm_device = self.vlm.llm_backbone.llm.get_input_embeddings().weight.device
        self._align_llm_rotary_buffers_to_device(llm_device)

        # Build VLA Prompt
        prompt_builder = self.vlm.get_prompt_builder()
        prompt_builder.add_turn(role="human", message=f"What action should the robot take to {instruction.lower()}?")
        prompt_text = prompt_builder.get_prompt()
        # Prepare Inputs
        input_ids = tokenizer(prompt_text, truncation=True, return_tensors="pt").input_ids.to(llm_device)
        if isinstance(tokenizer, LlamaTokenizerFast):
            # Note: We need to add this special empty token ('') after the colon (':') token in "ASSISTANT:"
            #       insert it to match the inputs seen at training time. The empty token is at index 29871.
            #       We also need to add the special cognition token at index 2 (i.e. the EOS token).
            input_ids = torch.cat(
                (input_ids, torch.unsqueeze(torch.Tensor([29871, 2]).long(), dim=0).to(llm_device)), dim=1
            )
        else:
            raise ValueError(f"Unsupported `tokenizer` type = {type(tokenizer)}")

        # Preprocess Image
        pixel_values = image_transform(image)
        if isinstance(pixel_values, torch.Tensor):
            pixel_values = pixel_values[None, ...].to(llm_device)
        elif isinstance(pixel_values, dict):
            pixel_values = {k: v[None, ...].to(llm_device) for k, v in pixel_values.items()}
        else:
            raise ValueError(f"Unsupported `pixel_values` type = {type(pixel_values)}")
        
        # Invoke super().generate --> taps into `GenerationMixin` which (redirects) to `forward()`
        autocast_dtype = self.vlm.llm_backbone.half_precision_dtype
        autocast_ctx = (
            torch.autocast("cuda", dtype=autocast_dtype, enabled=True)
            if (self.vlm.enable_mixed_precision_training and llm_device.type == "cuda")
            else nullcontext()
        )

        # Generate cognition feature through vlm
        with autocast_ctx:
            # fmt: off
            output = super(PrismaticVLM, self.vlm).generate(
                input_ids=input_ids,                            # Shape: [1, seq]
                pixel_values=pixel_values,                      # Shape: [1, 3, res, res] or Dict[str, ...]
                max_new_tokens=1,
                output_hidden_states=True, 
                return_dict_in_generate=True,
                **kwargs
            )
            # fmt: on

        # Extract cognition feature
        cognition_features = output.hidden_states[0][-1][:,-1,:]
        assert (cognition_features.shape[0], cognition_features.shape[1]) == (1,4096), "Batch size must be 1 for action prediction"
        using_cfg = cfg_scale > 1.0

        action_param = next(self.action_model.net.parameters())
        action_device = action_param.device
        model_dtype = action_param.dtype
        B = cognition_features.shape[0]

        cognition_features = cognition_features.unsqueeze(1).to(device=action_device, dtype=model_dtype)  # [B, 1, D]

        # Sample random noise
        noise = torch.randn(B, self.future_action_window_size+1, self.action_model.in_channels, device=cognition_features.device).to(model_dtype)  #[B, T, D]
    
        # Setup classifier-free guidance:
        if using_cfg:
            noise = torch.cat([noise, noise], 0)
            uncondition = self.action_model.net.z_embedder.uncondition
            uncondition = uncondition.unsqueeze(0)  #[1, D]
            uncondition = uncondition.expand(B, 1, -1) #[B, 1, D]
            z = torch.cat([cognition_features, uncondition], 0)
            cfg_scale = cfg_scale
            model_kwargs = dict(z=z, cfg_scale=cfg_scale)
            sample_fn = self.action_model.net.forward_with_cfg
        else:
            model_kwargs = dict(z=cognition_features)
            sample_fn = self.action_model.net.forward

        # DDIM Sampling
        if use_ddim and num_ddim_steps is not None:
            if self.action_model.ddim_diffusion is None:
                self.action_model.create_ddim(ddim_step=num_ddim_steps)
            samples = self.action_model.ddim_diffusion.ddim_sample_loop(sample_fn, 
                                                                noise.shape, 
                                                                noise, 
                                                                clip_denoised=False,
                                                                model_kwargs=model_kwargs,
                                                                progress=False,
                                                                device=cognition_features.device,
                                                                eta=0.0
                                                                )
        else:
            # DDPM Sampling
            samples = self.action_model.diffusion.p_sample_loop(sample_fn, 
                                                                    noise.shape, 
                                                                    noise, 
                                                                    clip_denoised=False,
                                                                    model_kwargs=model_kwargs,
                                                                    progress=False,
                                                                    device=cognition_features.device
                                                                    )
        if using_cfg:
            samples, _ = samples.chunk(2, dim=0)  # Remove null class samples
        normalized_actions = samples[0].cpu().numpy()

        # Un-normalize Actions        
        action_norm_stats = self.get_action_stats(unnorm_key)
        mask = action_norm_stats.get("mask", np.ones_like(action_norm_stats["q01"], dtype=bool))
        action_high, action_low = np.array(action_norm_stats["q99"]), np.array(action_norm_stats["q01"])
        normalized_actions = np.clip(normalized_actions, -1, 1)
        normalized_actions[:, 6] = np.where(normalized_actions[:, 6] < 0.5, 0, 1)
        actions = np.where(
            mask,
            0.5 * (normalized_actions + 1) * (action_high - action_low) + action_low,
            normalized_actions,
        )

        return actions, normalized_actions

    @torch.inference_mode()
    def predict_action_batch(
        self, image: List[Image], 
        instruction: List[str], 
        unnorm_key: Optional[str] = None, 
        cfg_scale: float = 1.5, 
        use_ddim: bool = False,
        num_ddim_steps: int = 10,
        **kwargs: str
    ) -> np.ndarray:
        """
        Core function for VLA inference in batch; maps input image and task instruction to continuous action.
        This function is used for batch inference in the simulators.
        @param image: PIL Image as [height, width, 3]
        @param instruction: Task instruction string
        @param unnorm_key: Optional dataset name for retrieving un-normalizing statistics; if None, checks that model
                           was trained only on a single dataset, and retrieves those statistics.
        @param cfg_scale: Scaling factor for classifier-free guidance (CFG); if == 1.0, CFG is disabled.
        @param use_ddim: Use DDIM sampling instead of DDPM sampling.
        @param num_ddim_steps: Number of DDIM steps to use for sampling.

        @return Unnormalized (continuous) action vector --> end-effector deltas.
        """
        image_transform, tokenizer = self.vlm.vision_backbone.image_transform, self.vlm.llm_backbone.tokenizer
        llm_device = self.vlm.llm_backbone.llm.get_input_embeddings().weight.device
        self._align_llm_rotary_buffers_to_device(llm_device)
        
        input_ids = []
        pixel_values = []

        # Build VLA Prompt
        B = len(image)

        if isinstance(tokenizer, LlamaTokenizerFast):
            pass
        else:
            raise ValueError(f"Unsupported `tokenizer` type = {type(tokenizer)}")

        for id in range(B):
            prompt_builder = self.vlm.get_prompt_builder()
            prompt_builder.add_turn(role="human", message=f"What action should the robot take to {instruction[id].lower()}?")
            prompt_text = prompt_builder.get_prompt()
            # Prepare Inputs
            single_input_ids = tokenizer(prompt_text, truncation=True, return_tensors="pt").input_ids.to(llm_device).squeeze(0)
            # Note: We need to add this special empty token ('') after the colon (':') token in "ASSISTANT:"
            #       insert it to match the inputs seen at training time. The empty token is at index 29871.
            #       We also need to add the special cognition token at index 2 (i.e. the EOS token).
            single_input_ids = torch.cat(
                (single_input_ids, torch.Tensor([29871, 2]).long().to(llm_device)), dim=0
            ) # [seq]

            input_ids.append(single_input_ids)
            # Preprocess Image
            pixel_values.append(image_transform(image[id]))

        # Padding
        padding_side = "right"
        # For now, we only support Tokenizers with `padding_side = "right"`
        #   => Handle padding via RNN Utils => `pad_sequence`
        assert padding_side == "right", f"Invalid Tokenizer `{padding_side = }`"

        model_max_length = tokenizer.model_max_length
        pad_token_id = tokenizer.pad_token_id
        input_ids = pad_sequence(input_ids, batch_first=True, padding_value=pad_token_id)

        # Truncate (if necessary)
        input_ids = input_ids[:, : model_max_length]
        # Get `attention_mask` by checking for `pad_token_id`
        attention_mask = input_ids.ne(pad_token_id)

        # Preprocess Image
        if isinstance(pixel_values[0], torch.Tensor):
            pixel_values = torch.stack(pixel_values).to(llm_device)
        elif isinstance(pixel_values[0], dict):
            pixel_values = {
                k: torch.stack([pixel_values[idx][k] for idx in range(len(input_ids))]).to(llm_device) for k in pixel_values[0]
            }
        else:
            raise ValueError(f"Unsupported `pixel_values` type = {type(pixel_values)}")

        # Invoke super().generate --> taps into `GenerationMixin` which (redirects) to `forward()`
        autocast_dtype = self.vlm.llm_backbone.half_precision_dtype
        autocast_ctx = (
            torch.autocast("cuda", dtype=autocast_dtype, enabled=True)
            if (self.vlm.enable_mixed_precision_training and llm_device.type == "cuda")
            else nullcontext()
        )
        with autocast_ctx:
            # fmt: off
            output = super(PrismaticVLM, self.vlm).generate(
                input_ids=input_ids,                            # Shape: [1, seq]
                pixel_values=pixel_values,                      # Shape: [1, 3, res, res] or Dict[str, ...]
                max_new_tokens=1,
                output_hidden_states=True, 
                return_dict_in_generate=True,
                attention_mask = attention_mask,
                **kwargs
            )
            # fmt: on

        # Extract cognition feature
        if self.vlm.vision_backbone.featurizer is not None:
            num_patch = self.vlm.vision_backbone.featurizer.patch_embed.num_patches
        elif hasattr(self.vlm.vision_backbone, 'siglip_featurizer') and self.vlm.vision_backbone.siglip_featurizer is not None:
            num_patch = self.vlm.vision_backbone.siglip_featurizer.patch_embed.num_patches
        else:
            raise ValueError("No vision backbone found")

        last_hidden = output.hidden_states[0][-1]
        last_hidden = last_hidden[:, num_patch :]

        cumulative_sum = attention_mask.cumsum(dim=1)  
        last_true_indices = (cumulative_sum == cumulative_sum.max(dim=1, keepdim=True)[0]).float().argmax(dim=1)  
        expanded_indices = last_true_indices.unsqueeze(-1).expand(-1, last_hidden.size(-1))  
        cognition_features = last_hidden.gather(1, expanded_indices.unsqueeze(1)).squeeze(1) #[B, D]

        assert (cognition_features.shape[0], cognition_features.shape[1]) == (B, 4096), "Batch size must be B for action prediction"
        using_cfg = cfg_scale > 1.0


        action_param = next(self.action_model.net.parameters())
        action_device = action_param.device
        model_dtype = action_param.dtype

        B = cognition_features.shape[0]
        
        cognition_features = cognition_features.unsqueeze(1).to(device=action_device, dtype=model_dtype)  # [B, 1, D]

        # Sample random noise
        noise = torch.randn(B, self.future_action_window_size+1, self.action_model.in_channels, device=cognition_features.device).to(model_dtype)  #[B, T, D]
        # Setup classifier-free guidance:
        if using_cfg:
            noise = torch.cat([noise, noise], 0)
            uncondition = self.action_model.net.z_embedder.uncondition
            uncondition = uncondition.unsqueeze(0)  #[1, D]
            uncondition = uncondition.expand(B, 1, -1) #[B, 1, D]
            z = torch.cat([cognition_features, uncondition], 0)
            cfg_scale = cfg_scale
            model_kwargs = dict(z=z, cfg_scale=cfg_scale)
            sample_fn = self.action_model.net.forward_with_cfg
        else:
            model_kwargs = dict(z=cognition_features)
            sample_fn = self.action_model.net.forward

        # DDIM Sampling
        if use_ddim and num_ddim_steps is not None:
            if self.action_model.ddim_diffusion is None:
                self.action_model.create_ddim(ddim_step=num_ddim_steps)
            samples = self.action_model.ddim_diffusion.ddim_sample_loop(sample_fn, 
                                                                noise.shape, 
                                                                noise, 
                                                                clip_denoised=False,#False, try to set True 
                                                                model_kwargs=model_kwargs,
                                                                progress=False,
                                                                device=cognition_features.device,
                                                                eta=0.0)
        else:
            # DDPM Sampling
            samples = self.action_model.diffusion.p_sample_loop(sample_fn, 
                                                                    noise.shape, 
                                                                    noise, 
                                                                    clip_denoised=False,#False, try to set True 
                                                                    model_kwargs=model_kwargs,
                                                                    progress=False,
                                                                    device=cognition_features.device)
        if using_cfg:
            samples, _ = samples.chunk(2, dim=0)  # Remove null class samples
        normalized_actions = samples.cpu().numpy()

        # Un-normalize Actions
        action_norm_stats = self.get_action_stats(unnorm_key)
        mask = action_norm_stats.get("mask", np.ones_like(action_norm_stats["q01"], dtype=bool))
        action_high, action_low = np.array(action_norm_stats["q99"]), np.array(action_norm_stats["q01"])
        normalized_actions = np.clip(normalized_actions, -1, 1)
        normalized_actions[:, :, 6] = np.where(normalized_actions[:, :, 6] < 0.5, 0, 1)
        actions = np.where(
            mask,
            0.5 * (normalized_actions + 1) * (action_high - action_low) + action_low,
            normalized_actions,
        )
        return actions, normalized_actions

    @staticmethod
    def _check_unnorm_key(norm_stats, unnorm_key):
        if unnorm_key is None:
            assert len(norm_stats) == 1, (
                f"Your model was trained on more than one dataset, "
                f"please pass a `unnorm_key` from the following options to choose the statistics "
                f"used for un-normalizing actions: {norm_stats.keys()}"
            )
            unnorm_key = next(iter(norm_stats.keys()))

        if unnorm_key not in norm_stats:
            if len(norm_stats) == 1:
                fallback_key = next(iter(norm_stats.keys()))
                overwatch.warning(
                    "Requested `unnorm_key` is not available in checkpoint statistics; "
                    f"falling back from `{unnorm_key}` to `{fallback_key}`. "
                    f"Available keys: {list(norm_stats.keys())}"
                )
                unnorm_key = fallback_key
            else:
                raise AssertionError(
                    f"The `unnorm_key` you chose is not in the set of available dataset statistics, "
                    f"please choose from: {norm_stats.keys()}"
                )
        return unnorm_key

    def get_action_dim(self, unnorm_key=None):
        """Dimensionality of the policy's action space."""
        unnorm_key = self._check_unnorm_key(self.norm_stats, unnorm_key)
        return len(self.norm_stats[unnorm_key]["action"]["q01"])

    def get_action_stats(self, unnorm_key=None):
        """Dimensionality of the policy's action space."""
        unnorm_key = self._check_unnorm_key(self.norm_stats, unnorm_key)
        return self.norm_stats[unnorm_key]["action"]

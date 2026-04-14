"""
load.py

Entry point for loading pretrained VLMs for inference; exposes functions for listing available models (with canonical
IDs, mappings to paper experiments, and short descriptions), as well as for loading models (from disk or HF Hub).
"""

import json
import os
import re
from contextlib import ExitStack
from pathlib import Path
from typing import List, Optional, Tuple, Union
from unittest.mock import patch

import torch
from huggingface_hub import HfFileSystem, hf_hub_download
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, LlamaForCausalLM

try:
    from transformers import MistralForCausalLM
except Exception:
    MistralForCausalLM = None

from prismatic.conf import ModelConfig
from prismatic.models.materialize import get_llm_backbone_and_tokenizer, get_vision_backbone_and_transform
from prismatic.models.registry import GLOBAL_REGISTRY, MODEL_REGISTRY
from prismatic.models.vlms import PrismaticVLM
from prismatic.overwatch import initialize_overwatch

from vla import CogACT

# Initialize Overwatch =>> Wraps `logging.Logger`
overwatch = initialize_overwatch(__name__)


# === HF Hub Repository ===
HF_HUB_REPO = "TRI-ML/prismatic-vlms"


def _resolve_local_vla_artifacts(checkpoint_pt: Path) -> Tuple[Path, Path]:
    if checkpoint_pt.suffix != ".pt":
        raise ValueError(f"Invalid checkpoint suffix for `{checkpoint_pt}`; expected `.pt` file.")

    env_config_json = os.environ.get("COGACT_VLA_CONFIG_JSON")
    env_dataset_json = os.environ.get("COGACT_VLA_DATASET_STATS_JSON")
    if env_config_json and env_dataset_json:
        config_json = Path(env_config_json)
        dataset_statistics_json = Path(env_dataset_json)
        if config_json.exists() and dataset_statistics_json.exists():
            return config_json, dataset_statistics_json

    env_run_dir = os.environ.get("COGACT_VLA_RUN_DIR")
    if env_run_dir:
        run_dir = Path(env_run_dir)
        config_json = run_dir / "config.json"
        dataset_statistics_json = run_dir / "dataset_statistics.json"
        if config_json.exists() and dataset_statistics_json.exists():
            return config_json, dataset_statistics_json

    candidate_run_dirs: List[Path] = []
    visited = set()

    def _add_candidate(path: Path) -> None:
        key = str(path.resolve()) if path.exists() else str(path)
        if key in visited:
            return
        visited.add(key)
        candidate_run_dirs.append(path)

    def _add_if_valid_run_dir(path: Path) -> None:
        if not path.exists() or not path.is_dir():
            return
        config_json = path / "config.json"
        dataset_statistics_json = path / "dataset_statistics.json"
        if config_json.exists() and dataset_statistics_json.exists():
            _add_candidate(path)

    def _iter_children_dirs(root: Path):
        if not root.exists() or not root.is_dir():
            return
        try:
            for child in root.iterdir():
                if child.is_dir():
                    yield child
        except Exception:
            return

    # Canonical CogACT layout => .../<run_id>/checkpoints/<checkpoint>.pt
    if checkpoint_pt.parent.name == "checkpoints" and len(checkpoint_pt.parents) >= 2:
        _add_candidate(checkpoint_pt.parents[1])

    # Same directory fallback
    _add_candidate(checkpoint_pt.parent)

    # Quantized checkpoint names often look like <run_id>_quantvla.pt
    stem = checkpoint_pt.stem
    base_stems = [stem]
    for suffix in ("_quantvla", "-quantvla", "_quant", "-quant", "_ptq", "-ptq"):
        if stem.endswith(suffix) and len(stem) > len(suffix):
            base = stem[: -len(suffix)]
            base_stems.append(base)
            _add_candidate(checkpoint_pt.parent / base)

    # Also try token split for variants like run_xxx_quantvla_v2
    for token in ("_quantvla", "-quantvla"):
        if token in stem:
            base = stem.split(token)[0]
            if base:
                base_stems.append(base)
                _add_candidate(checkpoint_pt.parent / base)

    # Candidate roots for run directory discovery.
    search_roots: List[Path] = []

    def _add_search_root(path: Path) -> None:
        if path not in search_roots:
            search_roots.append(path)

    _add_search_root(checkpoint_pt.parent)
    for parent in checkpoint_pt.parents[:4]:
        _add_search_root(parent)
        _add_search_root(parent / "runs")

    _add_search_root(Path.cwd())
    _add_search_root(Path.cwd() / "runs")
    _add_search_root(Path.home() / "runs")

    # If checkpoint is under project root, also probe sibling roots that commonly host runs.
    if checkpoint_pt.parent.name != "checkpoints":
        _add_search_root(checkpoint_pt.parent / "runs")

    # Prefer direct `<root>/<run_id>` hits.
    unique_base_stems = list(dict.fromkeys(base_stems))
    for root in search_roots:
        for base in unique_base_stems:
            _add_if_valid_run_dir(root / base)

    # Version fallback: e.g. checkpoint `cogact_v13_quantvla.pt` can fall back to nearest `cogact_v12`.
    version_pattern = re.compile(r"^(?P<prefix>.*?)(?P<version>\d+)$")
    for base in unique_base_stems:
        matched = version_pattern.match(base)
        if not matched:
            continue

        prefix = matched.group("prefix")
        target_version = int(matched.group("version"))

        fallback_candidates: List[Tuple[int, Path]] = []
        for root in search_roots:
            for child in _iter_children_dirs(root):
                child_match = version_pattern.match(child.name)
                if not child_match:
                    continue
                if child_match.group("prefix") != prefix:
                    continue
                child_version = int(child_match.group("version"))
                config_json = child / "config.json"
                dataset_statistics_json = child / "dataset_statistics.json"
                if config_json.exists() and dataset_statistics_json.exists():
                    fallback_candidates.append((child_version, child))

        if not fallback_candidates:
            continue

        lower_or_equal = [item for item in fallback_candidates if item[0] <= target_version]
        if lower_or_equal:
            best_version, best_dir = sorted(lower_or_equal, key=lambda item: item[0])[-1]
        else:
            best_version, best_dir = sorted(fallback_candidates, key=lambda item: item[0])[0]

        if best_version != target_version:
            overwatch.warning(
                f"Run artifacts for `{base}` not found; falling back to `{best_dir.name}` for config/statistics."
            )
        _add_candidate(best_dir)

    # HF cache fallback for CogACT base snapshots.
    hf_snapshot_root = Path.home() / ".cache" / "huggingface" / "hub" / "models--CogACT--CogACT-Base" / "snapshots"
    for snapshot_dir in _iter_children_dirs(hf_snapshot_root):
        _add_if_valid_run_dir(snapshot_dir)

    # Scan immediate children of parent for matching run dirs as a final fallback.
    try:
        for child in checkpoint_pt.parent.iterdir():
            if not child.is_dir():
                continue
            if child.name in stem or stem.startswith(child.name):
                _add_candidate(child)
    except Exception:
        pass

    for run_dir in candidate_run_dirs:
        config_json = run_dir / "config.json"
        dataset_statistics_json = run_dir / "dataset_statistics.json"
        if config_json.exists() and dataset_statistics_json.exists():
            return config_json, dataset_statistics_json

    searched = "\n  - " + "\n  - ".join(str(path) for path in candidate_run_dirs)
    raise FileNotFoundError(
        "Could not locate `config.json` and `dataset_statistics.json` for local checkpoint."
        f"\nCheckpoint: {checkpoint_pt}"
        f"\nSearched run directories:{searched}"
    )


def load_llm_and_tokenizer_for_cogact(
    llm_backbone_id: str,
    llm_max_length: int = 2048,
    hf_token: Optional[str] = None,
    load_in_4bit: bool = False,
    load_in_8bit: bool = False,
    inference_mode: bool = True,
):
    if load_in_4bit and load_in_8bit:
        raise ValueError("`load_in_4bit` and `load_in_8bit` cannot both be True.")

    if (load_in_4bit or load_in_8bit) and inference_mode:
        overwatch.info(
            "Low-bit loading requested; forcing `inference_mode=False` so the LLM is instantiated via `from_pretrained`."
        )
        inference_mode = False

    quantization_config = None
    compute_dtype = None
    if load_in_4bit or load_in_8bit:
        if not torch.cuda.is_available():
            raise RuntimeError("QLoRA/8bit loading requires CUDA, but CUDA is not available.")

        compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=load_in_4bit,
            load_in_8bit=load_in_8bit,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            llm_int8_skip_modules=["lm_head", "embed_tokens"],
        )
        overwatch.info(
            f"Configuring BitsAndBytes quantization: 4bit={load_in_4bit}, 8bit={load_in_8bit}, compute_dtype={compute_dtype}"
        )

    def _make_patched_from_pretrained(original_fn):
        def _patched_from_pretrained(pretrained_model_name_or_path, *args, **kwargs):
            kwargs["attn_implementation"] = "eager"
            kwargs.pop("use_flash_attention_2", None)

            if quantization_config is not None:
                kwargs["quantization_config"] = quantization_config
                kwargs["torch_dtype"] = compute_dtype
                kwargs["device_map"] = {"": torch.cuda.current_device()}
                kwargs.pop("load_in_4bit", None)
                kwargs.pop("load_in_8bit", None)

            return original_fn(pretrained_model_name_or_path, *args, **kwargs)

        return _patched_from_pretrained

    patch_specs = [
        ("transformers.LlamaForCausalLM.from_pretrained", LlamaForCausalLM.from_pretrained),
        ("transformers.AutoModelForCausalLM.from_pretrained", AutoModelForCausalLM.from_pretrained),
    ]
    if MistralForCausalLM is not None:
        patch_specs.append(("transformers.MistralForCausalLM.from_pretrained", MistralForCausalLM.from_pretrained))

    with ExitStack() as stack:
        for patch_target, original_fn in patch_specs:
            stack.enter_context(
                patch(
                    patch_target,
                    side_effect=_make_patched_from_pretrained(original_fn),
                )
            )

        return get_llm_backbone_and_tokenizer(
            llm_backbone_id,
            llm_max_length=llm_max_length,
            hf_token=hf_token,
            inference_mode=inference_mode,
        )


# === Available Models ===
def available_models() -> List[str]:
    return list(MODEL_REGISTRY.keys())


def available_model_names() -> List[str]:
    return list(GLOBAL_REGISTRY.items())


def get_model_description(model_id_or_name: str) -> str:
    if model_id_or_name not in GLOBAL_REGISTRY:
        raise ValueError(f"Couldn't find `{model_id_or_name = }; check `prismatic.available_model_names()`")

    # Print Description & Return
    print(json.dumps(description := GLOBAL_REGISTRY[model_id_or_name]["description"], indent=2))

    return description


# === Load Pretrained Model ===
def load(
    model_id_or_path: Union[str, Path],
    hf_token: Optional[str] = None,
    cache_dir: Optional[Union[str, Path]] = None,
    load_for_training: bool = False,
    load_in_4bit: bool = False,
    load_in_8bit: bool = False,
) -> PrismaticVLM:
    """Loads a pretrained PrismaticVLM from either local disk or the HuggingFace Hub."""
    if os.path.isdir(model_id_or_path):
        overwatch.info(f"Loading from local path `{(run_dir := Path(model_id_or_path))}`")

        # Get paths for `config.json` and pretrained checkpoint
        config_json, checkpoint_pt = run_dir / "config.json", run_dir / "checkpoints" / "latest-checkpoint.pt"
        assert config_json.exists(), f"Missing `config.json` for `{run_dir = }`"
        assert checkpoint_pt.exists(), f"Missing checkpoint for `{run_dir = }`"
    else:
        if model_id_or_path not in GLOBAL_REGISTRY:
            raise ValueError(f"Couldn't find `{model_id_or_path = }; check `prismatic.available_model_names()`")

        overwatch.info(f"Downloading `{(model_id := GLOBAL_REGISTRY[model_id_or_path]['model_id'])} from HF Hub")
        with overwatch.local_zero_first():
            config_json = hf_hub_download(repo_id=HF_HUB_REPO, filename=f"{model_id}/config.json", cache_dir=cache_dir)
            checkpoint_pt = hf_hub_download(
                repo_id=HF_HUB_REPO, filename=f"{model_id}/checkpoints/latest-checkpoint.pt", cache_dir=cache_dir
            )

    # Load Model Config from `config.json`
    with open(config_json, "r") as f:
        model_cfg = json.load(f)["model"]

    # = Load Individual Components necessary for Instantiating a VLM =
    #   =>> Print Minimal Config
    overwatch.info(
        f"Found Config =>> Loading & Freezing [bold blue]{model_cfg['model_id']}[/] with:\n"
        f"             Vision Backbone =>> [bold]{model_cfg['vision_backbone_id']}[/]\n"
        f"             LLM Backbone    =>> [bold]{model_cfg['llm_backbone_id']}[/]\n"
        f"             Arch Specifier  =>> [bold]{model_cfg['arch_specifier']}[/]\n"
        f"             Checkpoint Path =>> [underline]`{checkpoint_pt}`[/]"
    )

    # Load Vision Backbone
    overwatch.info(f"Loading Vision Backbone [bold]{model_cfg['vision_backbone_id']}[/]")
    vision_backbone, image_transform = get_vision_backbone_and_transform(
        model_cfg["vision_backbone_id"],
        model_cfg["image_resize_strategy"],
    )

    # Load LLM Backbone --> note `inference_mode = True` by default when calling `load()`
    overwatch.info(f"Loading Pretrained LLM [bold]{model_cfg['llm_backbone_id']}[/] via HF Transformers")
    llm_inference_mode = (not load_for_training) and not (load_in_4bit or load_in_8bit)
    llm_backbone, tokenizer = load_llm_and_tokenizer_for_cogact(
        model_cfg["llm_backbone_id"],
        llm_max_length=model_cfg.get("llm_max_length", 2048),
        hf_token=hf_token,
        load_in_4bit=load_in_4bit,
        load_in_8bit=load_in_8bit,
        inference_mode=llm_inference_mode,
    )

    # Load VLM using `from_pretrained` (clobbers HF syntax... eventually should reconcile)
    overwatch.info(f"Loading VLM [bold blue]{model_cfg['model_id']}[/] from Checkpoint")
    vlm = PrismaticVLM.from_pretrained(
        checkpoint_pt,
        model_cfg["model_id"],
        vision_backbone,
        llm_backbone,
        arch_specifier=model_cfg["arch_specifier"],
        freeze_weights=not load_for_training,
    )

    return vlm


# === Load Pretrained VLA Model ===
def load_vla(
    model_id_or_path: Union[str, Path],
    hf_token: Optional[str] = None,
    cache_dir: Optional[Union[str, Path]] = None,
    load_for_training: bool = False,
    model_type: str = "pretrained",
    **kwargs,
) -> CogACT:
    """Loads a pretrained CogACT from either local disk or the HuggingFace Hub."""

    load_in_4bit = kwargs.pop("load_in_4bit", False)
    load_in_8bit = kwargs.pop("load_in_8bit", False)

    # TODO (siddk, moojink) :: Unify semantics with `load()` above; right now, `load_vla()` assumes path points to
    #   checkpoint `.pt` file, rather than the top-level run directory!
    if os.path.isfile(model_id_or_path):
        overwatch.info(f"Loading from local checkpoint path `{(checkpoint_pt := Path(model_id_or_path))}`")
        config_json, dataset_statistics_json = _resolve_local_vla_artifacts(checkpoint_pt)

    # Otherwise =>> try looking for a match on `model_id_or_path` on the HF Hub (`model_id_or_path`)
    else:
        # Search HF Hub Repo via fsspec API
        overwatch.info(f"Checking HF for `{(hf_path := str(Path(model_id_or_path)))}`")
        if not (tmpfs := HfFileSystem()).exists(hf_path):
            raise ValueError(f"Couldn't find valid HF Hub Path `{hf_path = }`")

        valid_ckpts = tmpfs.glob(f"{hf_path}/checkpoints/*.pt")
        if (len(valid_ckpts) == 0) or (len(valid_ckpts) != 1):
            raise ValueError(f"Couldn't find a valid checkpoint to load from HF Hub Path `{hf_path}/checkpoints/")

        target_ckpt = Path(valid_ckpts[-1]).name
        model_id_or_path = str(model_id_or_path)  # Convert to string for HF Hub API
        overwatch.info(f"Downloading Model `{model_id_or_path}` Config & Checkpoint `{target_ckpt}`")
        with overwatch.local_zero_first():
            # relpath = Path(model_type) / model_id_or_path
            config_json = hf_hub_download(
                repo_id=model_id_or_path, filename=f"{('config.json')!s}", cache_dir=cache_dir
            )
            dataset_statistics_json = hf_hub_download(
                repo_id=model_id_or_path, filename=f"{('dataset_statistics.json')!s}", cache_dir=cache_dir
            )
            checkpoint_pt = hf_hub_download(
                repo_id=model_id_or_path, filename=f"{(Path('checkpoints') / target_ckpt)!s}", cache_dir=cache_dir
            )

    # Load VLA Config (and corresponding base VLM `ModelConfig`) from `config.json`
    with open(config_json, "r") as f:
        vla_cfg = json.load(f)["vla"]
        model_cfg = ModelConfig.get_choice_class(vla_cfg["base_vlm"])()

    # Load Dataset Statistics for Action Denormalization
    with open(dataset_statistics_json, "r") as f:
        norm_stats = json.load(f)

    # = Load Individual Components necessary for Instantiating a VLA (via base VLM components) =
    #   =>> Print Minimal Config
    overwatch.info(
        f"Found Config =>> Loading & Freezing [bold blue]{model_cfg.model_id}[/] with:\n"
        f"             Vision Backbone =>> [bold]{model_cfg.vision_backbone_id}[/]\n"
        f"             LLM Backbone    =>> [bold]{model_cfg.llm_backbone_id}[/]\n"
        f"             Arch Specifier  =>> [bold]{model_cfg.arch_specifier}[/]\n"
        f"             Checkpoint Path =>> [underline]`{checkpoint_pt}`[/]"
    )

    # Load Vision Backbone
    overwatch.info(f"Loading Vision Backbone [bold]{model_cfg.vision_backbone_id}[/]")
    vision_backbone, image_transform = get_vision_backbone_and_transform(
        model_cfg.vision_backbone_id,
        model_cfg.image_resize_strategy,
    )

    # Load LLM Backbone --> note `inference_mode = True` by default when calling `load()`
    overwatch.info(f"Loading Pretrained LLM [bold]{model_cfg.llm_backbone_id}[/] via HF Transformers")
    llm_inference_mode = (not load_for_training) and not (load_in_4bit or load_in_8bit)
    llm_backbone, tokenizer = load_llm_and_tokenizer_for_cogact(
        model_cfg.llm_backbone_id,
        llm_max_length=model_cfg.llm_max_length,
        hf_token=hf_token,
        load_in_4bit=load_in_4bit,
        load_in_8bit=load_in_8bit,
        inference_mode=llm_inference_mode,
    )

    # Load VLM using `from_pretrained` (clobbers HF syntax... eventually should reconcile)
    overwatch.info(f"Loading VLA [bold blue]{model_cfg.model_id}[/] from Checkpoint")

    vla = CogACT.from_pretrained(
        checkpoint_pt,
        model_cfg.model_id,
        vision_backbone,
        llm_backbone,
        arch_specifier=model_cfg.arch_specifier,
        freeze_weights=not load_for_training,
        norm_stats=norm_stats,
        skip_llm_state=(load_in_4bit or load_in_8bit),
        **kwargs,
    )

    return vla

"""Single-file NAR checkpoints, opt-in downloads and ComfyUI-native INT8 loading."""

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import SafetensorError, safe_open

from .management import ManagedModel
from .model_paths import model_roots

logger = logging.getLogger("LongCatAudioDiT")
CATEGORY = "audiodit2"
REPO = "drbaph/LongCat-AudioDiT2-NAR-ComfyUI"
ASSETS = Path(__file__).resolve().parents[1] / "assets"
FAMILIES = {"nft": "pretrained", "dmdr": "dmd"}
MODELS = {
    f"LongCat-AudioDiT2-NAR-3.5B-{variant.upper()}-{storage}": (variant, storage)
    for variant in ("nft", "dmdr")
    for storage in ("bf16", "int8-convrot")
}


def register_folder():
    try:
        import folder_paths
    except ImportError:
        return
    folder_paths.add_model_folder_path(CATEGORY, str(Path(folder_paths.models_dir) / CATEGORY))


def _roots():
    try:
        import folder_paths
    except ImportError:
        return [Path(__file__).resolve().parents[1] / "checkpoints" / CATEGORY]
    return model_roots(CATEGORY, Path(folder_paths.models_dir) / CATEGORY)


def model_names():
    return list(MODELS)


def device_choices():
    from comfy import model_management as mm
    if mm.get_torch_device().type == "cpu":
        return ["auto", "cpu"]
    devices = mm.get_all_torch_devices() if hasattr(mm, "get_all_torch_devices") else [mm.get_torch_device()]
    return list(dict.fromkeys(["auto", "cpu", *(str(d) for d in devices)]))


def _validate_file(path, choice):
    # The schedules have identical tensor shapes. Never infer the family from shape.
    variant, storage = MODELS[choice]
    try:
        with safe_open(path, framework="pt", device="cpu") as source:
            info = source.metadata() or {}
    except SafetensorError as exc:
        raise ValueError(f"Invalid or truncated checkpoint at {path}. Replace the file and retry.") from exc
    if (info.get("architecture") != "nar" or info.get("family") != FAMILIES[variant]
            or info.get("precision") != storage):
        raise ValueError(f"The checkpoint at {path} does not match {choice}. Check the filename and model.")
    return path


def resolve_model(choice, download_if_missing):
    if choice not in MODELS:
        raise ValueError(f"Unknown AudioDiT2 NAR checkpoint: {choice!r}")
    roots = _roots()
    filename = choice + ".safetensors"
    errors = []
    for root in roots:
        for path, marker in ((root / filename, root / (filename + ".incomplete")),
                             (root / choice / "model.safetensors", root / choice / ".incomplete")):
            if marker.exists():
                errors.append(FileNotFoundError(f"Conversion incomplete at {path}. Resume the converter first."))
            elif path.is_file():
                try:
                    return _validate_file(path, choice)
                except ValueError as exc:
                    errors.append(exc)
    if errors:
        raise errors[0]  # Do not overwrite a user's invalid checkpoint or an active conversion.
    if not download_if_missing:
        raise FileNotFoundError(
            f"Place {filename} in {roots[0]} or enable download_if_missing to fetch it from {REPO}."
        )
    from huggingface_hub import hf_hub_download
    logger.info("Downloading %s from %s", filename, REPO)
    path = hf_hub_download(repo_id=REPO, filename=filename, local_dir=str(roots[0]))
    return _validate_file(Path(path), choice)


def _config(variant):
    path = ASSETS / "audiodit2" / (variant + ".json")
    config = json.loads(path.read_text(encoding="utf-8"))
    expected = FAMILIES[variant]
    h = config.get("hparams", {})
    if (config.get("model_type") != "longcat_audiodit" or config.get("architecture") != "nar"
            or not config.get("merged") or config.get("family") != expected
            or h.get("sampling_rate") != 24000 or h.get("latent_hop") != 2048
            or h.get("hop_size") != 1 or h.get("max_wav_duration") != 60
            or (variant == "dmdr" and h.get("dmdr", {}).get("dmd_distill_steps") != 2)):
        raise ValueError(f"Expected a merged NAR {variant.upper()} configuration in {path}")
    return config


def _operations(device, dtype):
    from comfy import ops
    try:
        from comfy_kitchen.tensor import TensorWiseINT8Layout
        convrot = hasattr(TensorWiseINT8Layout.Params, "convrot_groupsize")
    except (AttributeError, ImportError):
        convrot = False
    if ("int8_tensorwise" not in getattr(ops, "QUANT_ALGOS", {})
            or not hasattr(ops, "get_disabled_quant_formats") or not convrot):
        raise RuntimeError("INT8 ConvRot requires current ComfyUI and Comfy Kitchen. "
                           "Update them or select the BF16 model.")
    disabled = ops.get_disabled_quant_formats(device)
    if "int8_tensorwise" in disabled:
        logger.info("ComfyUI disabled INT8 matmul on %s. ConvRot weights will be dequantized per layer.", device)
    else:
        logger.info("ComfyUI enabled INT8 ConvRot matmul on %s (group size 256).", device)
    return ops.mixed_precision_ops(compute_dtype=dtype, disabled=disabled)


def _projection_shapes(model, operations):
    """Only DiT attention and feed-forward layers use the injected INT8 Linear."""
    if operations is None:
        return {}
    return {
        name + ".weight": (layer.out_features, layer.in_features)
        for name, layer in model.named_modules()
        if isinstance(layer, operations.Linear)
    }


def _check_storage(state, targets):
    codes = {key for key, value in state.items() if value.dtype == torch.int8}
    markers = {key.removesuffix("comfy_quant") + "weight" for key in state if key.endswith(".comfy_quant")}
    if codes != targets.keys() or markers != codes:
        raise ValueError("Unexpected INT8 layer set. Choose the matching BF16 or INT8 ConvRot bundle.")
    for key, (out_features, in_features) in targets.items():
        scale = state.get(key + "_scale")
        metadata = state[key.removesuffix("weight") + "comfy_quant"]
        if metadata.dtype != torch.uint8 or metadata.ndim != 1:
            raise ValueError(f"Invalid Comfy metadata for {key}")
        info = json.loads(metadata.numpy().tobytes())
        if (info.get("format") != "int8_tensorwise" or info.get("convrot") is not True
                or info.get("convrot_groupsize") != 256
                or state[key].shape != (out_features, in_features)
                or scale is None or scale.dtype != torch.float32 or scale.shape != (out_features, 1)
                or not torch.isfinite(scale).all() or (scale <= 0).any()):
            raise ValueError(f"Invalid INT8 ConvRot weight or scale: {key}")


def _load_weights(config, state, device, dtype, operations):
    from ..audiodit2 import LongCatAudioDiT2

    with torch.device("meta"):
        model = LongCatAudioDiT2(config, operations)
    # Validate against the actual model before allocating or assigning weights.
    _check_storage(state, _projection_shapes(model, operations))
    # Scales always remain FP32. The VAE follows upstream's half-precision CUDA path.
    vae_dtype = torch.float16 if device.type == "cuda" and dtype == torch.bfloat16 else torch.float32
    for key, tensor in state.items():
        if tensor.is_floating_point() and not key.endswith(".weight_scale"):
            state[key] = tensor.to(vae_dtype if key.startswith("vae.") else dtype)
    state["text_encoder.encoder.embed_tokens.weight"] = state["text_encoder.shared.weight"]
    model.load_state_dict(state, strict=True, assign=True)
    model.tie_weights()
    model.reset_buffers()
    if any(tensor.is_meta for tensor in (*model.parameters(), *model.buffers())):
        raise ValueError("Incomplete AudioDiT2 weights after loading")
    return model.eval().requires_grad_(False)


@dataclass
class NARBundle:
    runtime: ManagedModel
    tokenizer: object

    @property
    def device(self):
        return self.runtime.device


def activate(bundle):
    # ComfyUI can unload the model between executions of a cached loader node.
    return bundle.runtime.activate()


def load_model(choice, device, precision, download_if_missing=False, cuda_graphs=False):
    from comfy import model_management as mm, utils
    from transformers import AutoTokenizer

    if device not in device_choices() or precision not in ("auto", "bf16", "fp32"):
        raise ValueError(f"Unsupported NAR device or precision: {device}, {precision}")
    target = mm.get_torch_device() if device == "auto" else torch.device(device)
    bf16 = precision == "bf16" or (precision == "auto" and target.type == "cuda"
                                    and mm.should_use_bf16(target))
    dtype = torch.bfloat16 if bf16 else torch.float32
    if choice not in MODELS:
        raise ValueError(f"Unknown AudioDiT2 NAR checkpoint: {choice!r}")
    variant, storage = MODELS[choice]
    operations = _operations(target, dtype) if storage == "int8-convrot" else None
    config = _config(variant)
    tokenizer = AutoTokenizer.from_pretrained(str(ASSETS / "umt5-base"), local_files_only=True,
                                               trust_remote_code=False)
    path = resolve_model(choice, download_if_missing)
    mm.throw_exception_if_processing_interrupted()
    state = utils.load_torch_file(str(path), safe_load=True)
    logger.info("Loading %s with %s compute on %s", choice, dtype, target)
    model = _load_weights(config, state, target, dtype, operations)
    if cuda_graphs:
        from .cuda_graphs import StepGraph, supported

        if supported(target):
            model.generator.step_graph = StepGraph()
        else:
            logger.warning("CUDA graphs require NVIDIA CUDA and graph support enabled in ComfyUI. "
                           "Using normal model management.")
    return NARBundle(ManagedModel(model, target, graph=model.generator.step_graph), tokenizer)

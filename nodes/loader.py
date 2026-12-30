import json
import logging
import math
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .model_paths import model_roots

logger = logging.getLogger("LongCatAudioDiT")

MODELS_FOLDER_NAME = "audiodit"


def _get_models_base() -> Path:
    try:
        import folder_paths

        base = Path(folder_paths.models_dir) / MODELS_FOLDER_NAME
    except ImportError:
        base = Path(__file__).resolve().parent.parent / "checkpoints"
    return base


def _register_folder():
    try:
        import folder_paths

        base = str(_get_models_base())
        folder_paths.add_model_folder_path(MODELS_FOLDER_NAME, base)
        logger.info(f"Models folder registered: {base}")
    except ImportError:
        pass


HF_DEFAULT_MODEL_NAME = "LongCat-AudioDiT-3.5B-bf16"
# ComfyUI uses the first option for new nodes. Keep legacy FP32 IDs available
# for saved workflows without choosing a new FP32 download by default.
HF_MODELS = {
    HF_DEFAULT_MODEL_NAME: {
        "repo_id": "drbaph/LongCat-AudioDiT-3.5B-bf16",
        "url": "https://huggingface.co/drbaph/LongCat-AudioDiT-3.5B-bf16",
        "description": "3.5B params (BF16, ~7.7 GB download)",
    },
    "LongCat-AudioDiT-3.5B-fp8": {
        "repo_id": "drbaph/LongCat-AudioDiT-3.5B-fp8",
        "url": "https://huggingface.co/drbaph/LongCat-AudioDiT-3.5B-fp8",
        "description": "3.5B params (FP8, ~3.8 GB download, expanded to floating point at load)",
    },
    "LongCat-AudioDiT-1B": {
        "repo_id": "meituan-longcat/LongCat-AudioDiT-1B",
        "url": "https://huggingface.co/meituan-longcat/LongCat-AudioDiT-1B",
        "description": "1B params (FP32 ~6GB)",
    },
    "LongCat-AudioDiT-3.5B": {
        "repo_id": "meituan-longcat/LongCat-AudioDiT-3.5B",
        "url": "https://huggingface.co/meituan-longcat/LongCat-AudioDiT-3.5B",
        "description": "3.5B params (FP32, ~15.34 GB download)",
    },
}
HF_TOKENIZER_ID = "google/umt5-base"
_LOCAL_TOKENIZER_DIR = "umt5-base-tokenizer"
_BUNDLED_TOKENIZER = Path(__file__).resolve().parents[1] / "assets" / "umt5-base"


_AUTO_DOWNLOAD_SUFFIX = " (auto download)"


def _strip_auto_download_suffix(name: str) -> str:
    return name.removesuffix(_AUTO_DOWNLOAD_SUFFIX)


def _model_roots() -> list[Path]:
    return model_roots(MODELS_FOLDER_NAME, _get_models_base())


def _has_file(folder: Path, name: str) -> bool:
    path = folder / name
    return path.is_file() and path.stat().st_size > 0


def _has_tokenizer(folder: Path) -> bool:
    return _has_file(folder, "tokenizer_config.json") and (
        _has_file(folder, "tokenizer.json") or _has_file(folder, "spiece.model")
    )


def _get_tokenizer_path() -> Path:
    return _model_roots()[0] / _LOCAL_TOKENIZER_DIR


def _ensure_tokenizer_downloaded(tokenizer_model_id: str) -> Path:
    """Reuse an existing tokenizer cache or the shared v1/v2 assets before downloading."""
    if tokenizer_model_id != HF_TOKENIZER_ID:
        raise ValueError(f"Expected {HF_TOKENIZER_ID}, got {tokenizer_model_id!r}. "
                         "Place a matching tokenizer alongside your custom checkpoint.")
    for root in _model_roots():
        folder = root / _LOCAL_TOKENIZER_DIR
        if _has_tokenizer(folder):
            return folder
    if _has_tokenizer(_BUNDLED_TOKENIZER):
        return _BUNDLED_TOKENIZER

    from huggingface_hub import snapshot_download

    folder = _get_tokenizer_path()
    logger.info("Downloading tokenizer %s to %s", tokenizer_model_id, folder)
    snapshot_download(
        repo_id=tokenizer_model_id,
        local_dir=str(folder),
        allow_patterns=["tokenizer.json", "tokenizer_config.json", "spiece.model",
                        "special_tokens_map.json", "added_tokens.json"],
    )
    if not _has_tokenizer(folder):
        raise FileNotFoundError(f"Incomplete tokenizer in {folder}. Expected tokenizer_config.json "
                                "and tokenizer.json or spiece.model.")
    return folder


def _is_complete(folder: Path) -> bool:
    if not _has_file(folder, "config.json"):
        return False
    try:
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(config, dict) or config.get("model_type", "audiodit") != "audiodit":
        return False
    if folder.name == "LongCat-AudioDiT-3.5B-fp8" and not _has_file(folder, "fp8_scales.json"):
        return False
    if _has_file(folder, "model.safetensors"):
        from safetensors import SafetensorError, safe_open

        try:
            with safe_open(folder / "model.safetensors", framework="pt", device="cpu") as f:
                return bool(f.keys())
        except (SafetensorError, OSError):
            return False
    if folder.name in HF_MODELS:
        return False
    # Keep support for locally supplied Hugging Face checkpoints.
    if _has_file(folder, "pytorch_model.bin"):
        return True
    for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        if _has_file(folder, name):
            try:
                index = json.loads((folder / name).read_text(encoding="utf-8"))
                shards = set(index["weight_map"].values())
                return bool(shards) and all(Path(s).name == s and _has_file(folder, s) for s in shards)
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                return False
    return False


def _auto_download_model(model_name: str = HF_DEFAULT_MODEL_NAME) -> bool:
    if model_name not in HF_MODELS:
        return False
    folder = _model_roots()[0] / model_name
    if _is_complete(folder):
        return True
    cfg = HF_MODELS[model_name]
    logger.info("Downloading %s (%s) to %s", model_name, cfg["description"], folder)
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=cfg["repo_id"],
        local_dir=str(folder),
        allow_patterns=["config.json", "model.safetensors", "fp8_scales.json"],
    )
    return _is_complete(folder)


def _is_model_downloaded(model_name: str) -> bool:
    return any(_is_complete(root / model_name) for root in _model_roots())


def get_model_names() -> list[str]:
    # Choices are serialized into workflows and must survive the first download.
    names = list(HF_MODELS)
    for root in _model_roots():
        try:
            for entry in sorted(root.iterdir()):
                if entry.name not in names and entry.name != _LOCAL_TOKENIZER_DIR and _is_complete(entry):
                    names.append(entry.name)
        except OSError as error:
            if root.exists():
                logger.warning("Unable to scan %s: %s", root, error)
    return names


def resolve_model_path(name: str) -> Path:
    name = _strip_auto_download_suffix(name)
    if not name or name in (".", "..") or Path(name).name != name or "\\" in name:
        raise ValueError(f"Invalid AudioDiT model name: {name!r}")
    for root in _model_roots():
        folder = root / name
        if _is_complete(folder):
            return folder

    folder = _model_roots()[0] / name
    if name in HF_MODELS and _auto_download_model(name):
        return folder
    raise FileNotFoundError(f"Missing or incomplete AudioDiT checkpoint in {folder}. "
                            "Expected config.json and model.safetensors, plus fp8_scales.json for FP8.")


def _cpu_only() -> bool:
    if "--cpu" in sys.argv:
        return True
    try:
        from comfy.cli_args import args
    except ImportError:
        return False
    return args.cpu


def _supports_bfloat16() -> bool:
    return not _cpu_only() and torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8


def resolve_device(device_choice: str) -> tuple[str, torch.dtype]:
    if _cpu_only() or device_choice == "cpu":
        return "cpu", torch.float32
    if device_choice in ("auto", "cuda") and torch.cuda.is_available():
        return "cuda", torch.bfloat16 if _supports_bfloat16() else torch.float16
    if device_choice in ("auto", "mps") and torch.backends.mps.is_available():
        return "mps", torch.float16
    logger.warning("Requested device %s is unavailable. Using CPU.", device_choice)
    return "cpu", torch.float32


def resolve_precision(precision_choice: str, device: str) -> torch.dtype:
    if precision_choice == "fp32":
        return torch.float32
    if device == "cpu":
        return torch.bfloat16 if precision_choice == "bf16" else torch.float32
    if precision_choice == "fp16":
        return torch.float16
    if device == "cuda" and _supports_bfloat16():
        return torch.bfloat16
    if precision_choice == "bf16":
        logger.warning("BF16 is unavailable on %s. Using FP32.", device)
        return torch.float32
    return torch.float16


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[\u0022\u201c\u201d\u2018\u2019]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


def approx_duration_from_text(text: str, max_duration: float = 30.0) -> float:
    EN_DUR_PER_CHAR = 0.082
    ZH_DUR_PER_CHAR = 0.21
    text = re.sub(r"\s+", "", text)
    num_zh = num_en = num_other = 0
    for c in text:
        if "\u4e00" <= c <= "\u9fff":
            num_zh += 1
        elif c.isalpha():
            num_en += 1
        else:
            num_other += 1
    if num_zh > num_en:
        num_zh += num_other
    else:
        num_en += num_other
    return min(max_duration, num_zh * ZH_DUR_PER_CHAR + num_en * EN_DUR_PER_CHAR)


def _attention_backend(attention: str):
    if attention == "sage_attention":
        from sageattention import sageattn

        def kernel(q, k, v):
            return sageattn(q, k, v, is_causal=False)
    elif attention == "flash_attention":
        try:
            from flash_attn import flash_attn_func
        except (ImportError, OSError):
            from torch.nn.attention import SDPBackend, sdpa_kernel

            def kernel(q, k, v):
                with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                    return F.scaled_dot_product_attention(q, k, v)
        else:
            def kernel(q, k, v):
                out = flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                      dropout_p=0.0, causal=False)
                return out.transpose(1, 2)
    else:
        return F.scaled_dot_product_attention

    enabled = True

    def dispatch(q, k, v, *, attn_mask=None, dropout_p=0.0, is_causal=False):
        nonlocal enabled
        if (enabled and attn_mask is None and not dropout_p and not is_causal
                and q.dtype in (torch.float16, torch.bfloat16)):
            try:
                return kernel(q, k, v)
            except torch.OutOfMemoryError:
                raise
            except (RuntimeError, NotImplementedError) as error:
                logger.warning("%s unavailable for this model, using SDPA: %s", attention, error)
                enabled = False
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask,
                                               dropout_p=dropout_p, is_causal=is_causal)

    return dispatch


def patch_attention(model, attention: str, device: str):
    from ..audiodit.modeling_audiodit import AudioDiTCrossAttention, AudioDiTSelfAttention

    if device != "cuda" and attention in ("flash_attention", "sage_attention"):
        logger.warning("%s requires CUDA. Using SDPA on %s.", attention, device)
        attention = "sdpa"
    try:
        backend = _attention_backend(attention)
    except (ImportError, OSError) as error:
        logger.warning("Could not import %s. Using SDPA: %s", attention, error)
        backend = F.scaled_dot_product_attention

    for module in model.modules():
        if isinstance(module, (AudioDiTSelfAttention, AudioDiTCrossAttention)):
            module.attention_fn = backend


def _fp8_scales(model_path: Path, state: dict) -> dict:
    expected = {key for key, weight in state.items() if weight.dtype == torch.float8_e4m3fn}
    path = model_path / "fp8_scales.json"
    if not expected and not path.exists():
        return {}
    if not path.is_file():
        raise FileNotFoundError(f"FP8 weights require matching scales in {path}")
    scales = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(scales, dict) or scales.keys() != expected:
        raise ValueError(f"{path} must contain exactly one scale for each FP8 weight.")
    for name, scale in scales.items():
        if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
            raise ValueError(f"Invalid FP8 scale for {name} in {path}")
    return scales


def _load_model_direct(model_path: Path, model_class, torch_dtype, *, auxiliary_dtype=None):
    """Load the single-file v1 format without an intermediate full FP32 model."""
    from safetensors.torch import load_file

    config = model_class.config_class.from_pretrained(str(model_path), local_files_only=True)
    with torch.device("meta"):
        model = model_class(config)
    state = load_file(str(model_path / "model.safetensors"), device="cpu")
    scales = _fp8_scales(model_path, state)
    for name, tensor in state.items():
        dtype = (auxiliary_dtype or torch_dtype) if name.startswith(("text_encoder.", "vae.")) else torch_dtype
        if name in scales:
            state[name] = tensor.to(dtype).mul_(scales[name])
        elif tensor.dtype in (torch.float32, torch.float16, torch.bfloat16):
            state[name] = tensor.to(dtype)
        else:
            raise ValueError(f"Unsupported AudioDiT weight format for {name}: {tensor.dtype}")

    # Safetensors stores the shared UMT5 embedding once. assign=True replaces
    # Parameters, so restore the alias after loading and before device transfer.
    shared = "text_encoder.shared.weight"
    tokens = "text_encoder.encoder.embed_tokens.weight"
    if tokens in state:
        state.setdefault(shared, state[tokens])
    elif shared in state:
        state[tokens] = state[shared]
    model.load_state_dict(state, strict=True, assign=True)
    model.text_encoder.shared.weight = model.text_encoder.encoder.embed_tokens.weight
    return model


def load_model(model_name: str, device: str, precision: str, attention: str):
    from ..audiodit import AudioDiTModel
    from transformers import AutoTokenizer

    model_path = resolve_model_path(model_name)
    device_str, _ = resolve_device(device)
    dtype = resolve_precision(precision, device_str)
    # FP16 overflows in UMT5 and risks distortion in the decoder.
    auxiliary_dtype = dtype
    if dtype == torch.float16:
        auxiliary_dtype = torch.bfloat16 if device_str == "cuda" and _supports_bfloat16() else torch.float32
    logger.info("Loading %s on %s (DiT %s, UMT5/VAE %s)", model_path, device_str, dtype, auxiliary_dtype)

    if (model_path / "model.safetensors").is_file():
        model = _load_model_direct(model_path, AudioDiTModel, dtype, auxiliary_dtype=auxiliary_dtype)
    else:
        # Legacy local HF model directories. Published v1 weights all use the single file above.
        model = AudioDiTModel.from_pretrained(str(model_path), local_files_only=True, torch_dtype=auxiliary_dtype)
        model.transformer.to(dtype=dtype)

    tokenizer_source = model_path if _has_tokenizer(model_path) else _ensure_tokenizer_downloaded(
        model.config.text_encoder_model
    )
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_source), local_files_only=True)
    if attention not in ("auto", "sdpa"):
        patch_attention(model, attention, device_str)
    # The cache hands CPU weights to ComfyUI for placement and offloading.
    return model.eval(), tokenizer


def numpy_audio_to_comfy(audio_np: np.ndarray, sample_rate: int) -> dict:
    if audio_np.ndim == 1:
        audio_np = audio_np[np.newaxis, np.newaxis, :]
    else:
        audio_np = audio_np.T[np.newaxis, :]
    waveform = torch.from_numpy(audio_np).float().contiguous()
    return {"waveform": waveform, "sample_rate": sample_rate}

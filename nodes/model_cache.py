"""A single CPU-resident cache for v1. Never patch ComfyUI's global cache hooks."""

import logging
from contextlib import contextmanager
from threading import RLock

import torch

from . import loader
from .management import ManagedModel


logger = logging.getLogger("LongCatAudioDiT")
_cache_lock = RLock()
_cached = None
_PRECISIONS = {torch.float32: "fp32", torch.bfloat16: "bf16", torch.float16: "fp16"}


def get_cache_key(model_path, device, precision, attention, *, clone=False):
    name = loader._strip_auto_download_suffix(model_path)
    target, preferred = loader.resolve_device(device)
    dtype = preferred if precision == "auto" else loader.resolve_precision(precision, target)
    if clone and dtype == torch.float16:
        # Reference conditioning overflows in fp16. Older GPUs and MPS need fp32.
        dtype = torch.bfloat16 if preferred == torch.bfloat16 else torch.float32
        logger.warning("Voice cloning needs a wider exponent range. Using %s.", dtype)
    return name, target, _PRECISIONS[dtype], attention


def unload_model():
    global _cached
    with _cache_lock:
        _cached = None


@contextmanager
def use_model(model_path, device, precision, attention, keep_loaded, *, clone=False):
    """Only a successfully offloaded model can be reused by the next request."""
    global _cached
    key = get_cache_key(model_path, device, precision, attention, clone=clone)
    with _cache_lock:
        reuse = _cached is not None and _cached[0] == key
        if reuse:
            _, runtime, tokenizer = _cached
        _cached = None
        if not reuse:
            model, tokenizer = loader.load_model(*key)
            runtime = ManagedModel(model, key[1])

        succeeded = False
        try:
            yield runtime.activate(), tokenizer
            succeeded = True
        finally:
            # Release VRAM even if a traceback is still holding onto the model.
            try:
                runtime.offload()
            except Exception:
                logger.exception("CPU offload failed. Discarding the AudioDiT cache.")
            else:
                if succeeded and keep_loaded:
                    _cached = (key, runtime, tokenizer)

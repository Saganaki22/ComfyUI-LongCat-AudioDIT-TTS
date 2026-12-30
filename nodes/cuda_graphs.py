"""Optional, per-loader CUDA graph for a single fully resident CrossDiT step."""

import logging
from contextlib import contextmanager
from functools import partial
from itertools import chain
from threading import RLock

import torch
from comfy.cli_args import args
from comfy.model_patcher import ModelPatcher

logger = logging.getLogger("LongCatAudioDiT")
_capture_lock = RLock()


def supported(device):
    return (device.type == "cuda" and torch.version.cuda is not None
            and not getattr(args, "disable_cuda_graphs", False)
            and not getattr(args, "novram", False)
            and hasattr(torch.cuda, "CUDAGraph") and torch.cuda.is_available())


class GraphModelPatcher(ModelPatcher):
    """Drop graph references before ComfyUI moves any of the captured weights."""

    def partially_unload(self, *args, **kwargs):
        self.model.generator.step_graph.set_resident(False)
        return super().partially_unload(*args, **kwargs)

    def unpatch_model(self, device_to=None, unpatch_weights=True):
        # Reacquiring an unchanged model also calls this with unpatch_weights=False.
        if unpatch_weights:
            self.model.generator.step_graph.set_resident(False)
        return super().unpatch_model(device_to, unpatch_weights=unpatch_weights)


def _addresses(module, device):
    # A Comfy Kitchen QuantizedTensor owns two independent allocations.
    addresses = []
    for weight in chain(module.parameters(), module.buffers()):
        data = getattr(weight, "_qdata", weight)
        scale = getattr(getattr(weight, "_params", None), "scale", None)
        if data.device != device:
            return None
        addresses.append(data.data_ptr())
        if torch.is_tensor(scale):
            if scale.device != device:
                return None
            addresses.append(scale.data_ptr())
    return tuple(addresses)


class StepGraph:
    """Cache only the most recent shape. Never retain a reference to the model."""

    def __init__(self):
        self._lock = RLock()
        self.resident = False
        self.failed = False
        self.graph = self.inputs = self.output = None
        self.stream = self.addresses = self.signature = None

    def set_resident(self, resident):
        with self._lock:
            self.resident = resident
            if not resident:
                self.clear()

    def clear(self):
        with self._lock:
            try:
                if self.graph is not None:
                    self.stream.synchronize()
                    self.graph.reset()
            finally:
                self.graph = self.inputs = self.output = None
                self.stream = self.addresses = self.signature = None

    @contextmanager
    def session(self, module, device):
        # Check residency once per utterance, not on every transformer pass.
        if device.type != "cuda":
            yield module
            return
        with self._lock, torch.cuda.device(device):
            if self.failed or not self.resident or torch.cuda.is_current_stream_capturing():
                yield module
                return
            stream = torch.cuda.current_stream()
            addresses = _addresses(module, device)
            if addresses is None or addresses != self.addresses or stream != self.stream:
                self.clear()
            if addresses is None:
                logger.warning("AudioDiT2 weights are not fully resident. Running without CUDA graphs.")
                yield module
            else:
                yield partial(self._step, module, stream)

    def _capture(self, module, stream, xs):
        inputs = tuple(x.contiguous().clone() for x in xs)
        warmup = torch.cuda.Stream()
        warmup.wait_stream(stream)
        try:
            with torch.cuda.stream(warmup):
                for _ in range(2):
                    result = module(*inputs)
                output = torch.empty_like(result)
                del result
        finally:
            stream.wait_stream(warmup)
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph, stream=warmup, capture_error_mode="thread_local"):
                output.copy_(module(*inputs))
        finally:
            # Some torch versions leave the capture stream current on failure.
            torch.cuda.set_stream(stream)
        # Warmup can replace RoPE buffers, so take the final addresses here.
        self.addresses = _addresses(module, xs[0].device)
        self.graph, self.inputs, self.output, self.stream = graph, inputs, output, stream
        logger.info("Captured AudioDiT2 CUDA graph for %d frames and %d tokens on %s",
                    xs[0].shape[1], xs[1].shape[1], xs[0].device)

    def _step(self, module, stream, *xs):
        if self.failed:
            return module(*xs)
        signature = tuple((x.shape, x.dtype, x.device) for x in xs)
        if self.signature != signature:
            self.clear()
            try:
                with _capture_lock:
                    self._capture(module, stream, xs)
                self.signature = signature
            except torch.OutOfMemoryError:
                raise
            except (RuntimeError, TypeError) as error:
                self.failed = True
                self.clear()
                logger.warning("AudioDiT2 CUDA capture failed. Using eager execution for this loader: %s", error)
                return module(*xs)
        for target, source in zip(self.inputs, xs):
            target.copy_(source)
        try:
            self.graph.replay()
        except RuntimeError:
            self.failed = True
            self.clear()
            raise
        # NFT needs the conditional output after the unconditional replay.
        return self.output.clone()

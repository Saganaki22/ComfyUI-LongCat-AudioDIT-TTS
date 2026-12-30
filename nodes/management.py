"""Load and release just this extension's model through ComfyUI."""

import logging

import torch
from torch import nn

logger = logging.getLogger("LongCatAudioDiT")


def _castable_layers(model, operations):
    # Keep the original parameters, tied weights and model-specific forward
    # methods. The legacy VAE pre-hook can otherwise retain its last GPU weight.
    for module in model.modules():
        if isinstance(module, (nn.Conv1d, nn.ConvTranspose1d)) and hasattr(module, "weight_g"):
            nn.utils.remove_weight_norm(module)
        if type(module) is nn.Linear:
            module.__class__ = operations.Linear
        elif type(module) is nn.Embedding:
            module.__class__ = operations.Embedding
            module.bias = None


def _dynamic_enabled(device):
    if device.type != "cuda":
        return False
    try:
        import comfy.memory_management
        from comfy_aimdo import control, host_buffer, model_vbar

        return comfy.memory_management.aimdo_enabled and all(
            api.lib is not None for api in (control, host_buffer, model_vbar)
        )
    except (ImportError, AttributeError, OSError):
        return False


class ManagedModel:
    def __init__(self, model, device, *, graph=None):
        self.model = model
        self.graph = graph
        self.device = torch.device(device)
        self.patcher = None
        if self.device.type == "cpu":
            return
        try:
            from comfy import model_management as mm, model_patcher, ops
        except ImportError:
            return
        if self.device.type == "cuda" and self.device.index is None:
            self.device = mm.get_torch_device()
        _castable_layers(model, ops.manual_cast)
        patcher = model_patcher.ModelPatcher
        if graph is not None:
            from .cuda_graphs import GraphModelPatcher

            patcher = GraphModelPatcher
        elif _dynamic_enabled(self.device):
            patcher = getattr(model_patcher, "ModelPatcherDynamic", patcher)
        self.patcher = patcher(model, load_device=self.device, offload_device=torch.device("cpu"))
        logger.info("LongCat %s uses %s on %s", type(model).__name__, patcher.__name__, self.device)

    def activate(self):
        if self.patcher is not None:
            from comfy import model_management as mm

            mm.load_models_gpu([self.patcher])
            # Partial loading in the conventional patcher only visits leaf
            # modules. AdaLN and parametrized VAE biases live on parents.
            dynamic = getattr(self.patcher, "is_dynamic", lambda: False)()
            if self.graph is not None:
                # Respect ComfyUI's VRAM budget. Never capture pageable weights.
                self.graph.set_resident(not dynamic and not getattr(self.model, "model_lowvram", False))
                if not self.graph.resident:
                    logger.warning("AudioDiT2 partially loaded. Running without CUDA graphs.")
            if getattr(self.model, "model_lowvram", False) and not dynamic:
                for module in self.model.modules():
                    if not module._modules or hasattr(module, "comfy_cast_weights"):
                        continue
                    for parameter in module.parameters(recurse=False):
                        if parameter.device != self.device:
                            parameter.data = parameter.data.to(self.device)
        elif self.device.type != "cpu":
            self.model.to(self.device)
        return self.model

    def offload(self):
        if self.graph is not None:
            self.graph.set_resident(False)
        if self.patcher is not None:
            from comfy import model_management as mm

            if hasattr(mm, "unload_model_and_clones"):
                mm.unload_model_and_clones(self.patcher, all_devices=True)
            else:
                self.patcher.detach()
        elif self.device.type != "cpu":
            self.model.to("cpu")

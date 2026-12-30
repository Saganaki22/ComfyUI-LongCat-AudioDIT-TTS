from typing import Tuple

from .common import LegacyNode, normalize_line, synthesize
from .loader import get_model_names


class LongCatTTS(LegacyNode):
    @classmethod
    def INPUT_TYPES(cls):
        model_names = get_model_names()
        return {
            "required": {
                "model_path": (
                    model_names,
                    {
                        "tooltip": (
                            "LongCat-AudioDiT model. "
                            "Models are stored in ComfyUI/models/audiodit/"
                        ),
                    },
                ),
                "text": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "Hello! This is your Longcat Audio node speaking, everything is set-up and running smoothly!",
                        "tooltip": "Text to synthesize.",
                    },
                ),
                "steps": (
                    "INT",
                    {
                        "default": 16,
                        "min": 4,
                        "max": 64,
                        "step": 1,
                        "tooltip": "Number of time points. The sampler runs one fewer Euler update (16 gives 15).",
                    },
                ),
                "guidance_strength": (
                    "FLOAT",
                    {
                        "default": 4.0,
                        "min": 0.0,
                        "max": 10.0,
                        "step": 0.5,
                        "tooltip": "CFG/APG guidance strength. Higher = more guidance.",
                    },
                ),
                "guidance_method": (
                    ["cfg", "apg"],
                    {
                        "default": "cfg",
                        "tooltip": "Guidance method. 'apg' often gives better results for voice cloning.",
                    },
                ),
                "device": (
                    ["auto", "cuda", "cpu", "mps"],
                    {
                        "default": "auto",
                        "tooltip": "Compute device. 'auto' picks CUDA > MPS > CPU.",
                    },
                ),
                "dtype": (
                    ["auto", "bf16", "fp16", "fp32"],
                    {
                        "default": "auto",
                        "tooltip": (
                            "Model dtype. 'auto' picks bf16 for CUDA, "
                            "fp16 for MPS, fp32 for CPU."
                        ),
                    },
                ),
                "attention": (
                    ["auto", "sdpa", "sage_attention", "flash_attention"],
                    {
                        "default": "auto",
                        "tooltip": (
                            "Attention implementation. "
                            "'auto' uses model default (SDPA). "
                            "'sage_attention' requires sageattention package. "
                            "'flash_attention' forces FlashAttention via SDPBackend."
                        ),
                    },
                ),
                "seed": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 2**31 - 1,
                        "tooltip": "Random seed. 0 = random.",
                    },
                ),
                "keep_model_loaded": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            "Keep model loaded between runs. "
                            "Model is automatically offloaded to CPU after generation to free VRAM, "
                            "then resumed to GPU on the next run."
                        ),
                    },
                ),
            },
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "generate"
    CATEGORY = "LongCat-AudioDiT"
    DESCRIPTION = "LongCat-AudioDiT Text-to-Speech. Zero-shot TTS with diffusion-based waveform generation."

    def generate(
        self,
        model_path: str,
        text: str,
        steps: int,
        guidance_strength: float,
        guidance_method: str,
        device: str,
        dtype: str,
        attention: str,
        seed: int,
        keep_model_loaded: bool,
    ) -> Tuple[dict]:
        line = normalize_line(text)
        audio = synthesize(
            model_path, [(0, line)], {}, steps, guidance_strength, guidance_method,
            device, dtype, attention, seed, keep_model_loaded,
        )
        return (audio,)

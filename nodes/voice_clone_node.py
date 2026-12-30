from typing import Tuple

from .common import LegacyNode, Reference, normalize_line, synthesize
from .loader import get_model_names


class LongCatVoiceCloneTTS(LegacyNode):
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
                        "default": "The sun glows warmly in a cloudless blue sky, a soft breeze drifts through the air, and birds fill the world with gentle, cheerful songs. Everything feels alive with beauty, just waiting to be discovered.",
                        "tooltip": "Text to synthesize in the cloned voice.",
                    },
                ),
                "prompt_audio": (
                    "AUDIO",
                    {
                        "tooltip": (
                            "Reference audio to clone the voice from. "
                            "3-15 seconds gives the best results."
                        ),
                    },
                ),
                "prompt_text": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "tooltip": (
                            "Transcript of the prompt audio. "
                            "Optional. Providing an accurate transcript improves cloning."
                        ),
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
                        "tooltip": "CFG/APG guidance strength.",
                    },
                ),
                "guidance_method": (
                    ["cfg", "apg"],
                    {
                        "default": "apg",
                        "tooltip": "Guidance method. 'apg' recommended for voice cloning.",
                    },
                ),
                "device": (
                    ["auto", "cuda", "cpu", "mps"],
                    {
                        "default": "auto",
                        "tooltip": "Compute device.",
                    },
                ),
                "dtype": (
                    ["auto", "bf16", "fp16", "fp32"],
                    {
                        "default": "auto",
                        "tooltip": "Model dtype.",
                    },
                ),
                "attention": (
                    ["auto", "sdpa", "sage_attention", "flash_attention"],
                    {
                        "default": "auto",
                        "tooltip": "Attention implementation.",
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
    DESCRIPTION = "LongCat-AudioDiT Voice Clone TTS. Clones voice from reference audio using diffusion-based generation."

    def generate(
        self,
        model_path: str,
        text: str,
        prompt_audio: dict,
        prompt_text: str,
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
        references = {0: Reference.from_audio(prompt_audio, prompt_text)}
        audio = synthesize(
            model_path, [(0, line)], references, steps, guidance_strength, guidance_method,
            device, dtype, attention, seed, keep_model_loaded,
        )
        return (audio,)

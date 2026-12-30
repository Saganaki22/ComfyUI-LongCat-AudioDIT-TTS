"""LongCat-AudioDiT Multi-Speaker TTS node.

Uses the ComfyUI v3 IO API (IO.ComfyNode + DynamicCombo) so that the
speaker_N_audio / speaker_N_ref_text inputs appear and disappear as the
user changes num_speakers.
"""

import re

from .common import (
    LegacyNode,
    Reference,
    normalize_line,
    seed_fingerprint,
    synthesize,
    validate_model,
)
from .loader import get_model_names

try:
    from comfy_api.latest import IO
    _V3 = hasattr(IO, "DynamicCombo")
except ImportError:
    _V3 = False

MAX_SPEAKERS = 10


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _speaker_inputs(count: int) -> list:
    """Return IO input descriptors for `count` speakers (1-indexed for UI)."""
    inputs = []
    for i in range(1, count + 1):
        inputs.append(
            IO.Audio.Input(
                f"speaker_{i}_audio",
                optional=True,
                tooltip=(
                    f"Reference audio for speaker {i} (3-15 seconds). "
                    f"Use [speaker_{i}]: in your text for this voice."
                ),
            )
        )
        inputs.append(
            IO.String.Input(
                f"speaker_{i}_ref_text",
                multiline=False,
                default="",
                optional=True,
                tooltip=(
                    f"Transcript of speaker {i}'s reference audio. "
                    "Improves clone quality significantly."
                ),
            )
        )
    return inputs


def _parse_dialogue_lines(text: str):
    """Allow wrapped turns, but never silently discard a line of speech."""
    tag = re.compile(r"^\[speaker_(\d+)\]:\s*(.*)$")
    turns = []
    speaker, parts = None, []
    for number, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        match = tag.match(line)
        if match:
            if speaker is not None:
                turns.append((speaker, normalize_line(" ".join(parts))))
            speaker = int(match.group(1)) - 1
            parts = [match.group(2)]
        elif speaker is None or line.lower().startswith("[speaker"):
            raise ValueError(f"Invalid dialogue on line {number}. Use [speaker_1]: text.")
        else:
            parts.append(line)
    if speaker is None:
        raise ValueError("No speaker lines found. Use [speaker_1]: text.")
    turns.append((speaker, normalize_line(" ".join(parts))))
    return turns


def _generate_dialogue(
    model_path, text, count, inputs, steps, guidance_strength, guidance_method,
    device, dtype, attention, seed, keep_model_loaded, pause_after_speaker,
):
    if not 2 <= count <= MAX_SPEAKERS:
        raise ValueError(f"Choose between 2 and {MAX_SPEAKERS} speakers.")
    turns = _parse_dialogue_lines(text)
    for speaker, _ in turns:
        if not 0 <= speaker < count:
            raise ValueError(f"Speaker {speaker + 1} is outside the selected range 1–{count}.")
    slots = [f"speaker_{i}_audio" for i in range(1, count + 1)]
    missing = [name for name in slots if inputs.get(name) is None]
    if missing:
        raise ValueError("Missing reference audio: " + ", ".join(missing))
    references = {
        i: Reference.from_audio(inputs[name], inputs.get(f"speaker_{i + 1}_ref_text"))
        for i, name in enumerate(slots)
    }
    return synthesize(
        model_path, turns, references, steps, guidance_strength, guidance_method,
        device, dtype, attention, seed, keep_model_loaded, pause_after_speaker,
    )


# ---------------------------------------------------------------------------
# V3 node (DynamicCombo — inputs update when num_speakers changes)
# ---------------------------------------------------------------------------

if _V3:
    class LongCatMultiSpeakerTTS(IO.ComfyNode):
        """
        LongCat-AudioDiT Multi-Speaker TTS.
        Synthesizes a conversation with multiple cloned voices.
        Change num_speakers to show/hide speaker reference audio inputs.
        Use [speaker_1]:, [speaker_2]:, ... in the text.
        """

        @classmethod
        def define_schema(cls) -> IO.Schema:
            model_names = get_model_names()

            speaker_options = [
                IO.DynamicCombo.Option(
                    key=str(n),
                    inputs=_speaker_inputs(n),
                )
                for n in range(2, MAX_SPEAKERS + 1)
            ]

            return IO.Schema(
                node_id="LongCatMultiSpeakerTTS",
                display_name="LongCat AudioDiT Multi-Speaker TTS",
                category="LongCat-AudioDiT",
                description=(
                    "LongCat-AudioDiT Multi-Speaker TTS. Synthesizes a "
                    "conversation between multiple cloned voices. "
                    "Connect reference audio clips and use [speaker_N]: tags in text."
                ),
                inputs=[
                    IO.Combo.Input(
                        "model_path",
                        options=model_names,
                        tooltip=(
                            "LongCat-AudioDiT model. "
                            "Models are stored in ComfyUI/models/audiodit/"
                        ),
                    ),
                    IO.String.Input(
                        "text",
                        multiline=True,
                        default=(
                            "[speaker_1]: Hello, I'm speaker one.\n"
                            "[speaker_2]: And I'm speaker two!"
                        ),
                        tooltip=(
                            "Multi-speaker text. Use [speaker_1]:, "
                            "[speaker_2]:, ... to assign lines to each speaker."
                        ),
                    ),
                    IO.Int.Input(
                        "steps",
                        default=16, min=4, max=64, step=1,
                        tooltip="Time points per turn. The sampler runs one fewer Euler update (16 gives 15).",
                    ),
                    IO.Float.Input(
                        "guidance_strength",
                        default=4.0, min=0.0, max=10.0, step=0.5,
                        tooltip="CFG/APG guidance strength.",
                    ),
                    IO.Combo.Input(
                        "guidance_method",
                        options=["cfg", "apg"],
                        default="apg",
                        tooltip="Guidance method. 'apg' recommended for voice cloning.",
                    ),
                    IO.Combo.Input(
                        "device",
                        options=["auto", "cuda", "cpu", "mps"],
                        default="auto",
                        tooltip="Compute device. 'auto' picks CUDA > MPS > CPU.",
                    ),
                    IO.Combo.Input(
                        "dtype",
                        options=["auto", "bf16", "fp16", "fp32"],
                        default="auto",
                        tooltip="Model dtype. 'auto' picks bf16 for CUDA.",
                    ),
                    IO.Combo.Input(
                        "attention",
                        options=["auto", "sdpa", "sage_attention", "flash_attention"],
                        default="auto",
                        tooltip="Attention implementation.",
                    ),
                    IO.Int.Input(
                        "seed",
                        default=0, min=0, max=2**31 - 1,
                        tooltip="Random seed. 0 = random.",
                    ),
                    IO.Boolean.Input(
                        "keep_model_loaded",
                        default=True,
                        tooltip=(
                            "Keep model loaded between runs. "
                            "Model is automatically offloaded to CPU after generation."
                        ),
                    ),
                    IO.Float.Input(
                        "pause_after_speaker",
                        default=0.4, min=0.0, max=2.0, step=0.1,
                        tooltip="Seconds of silence to add after each speaker turn.",
                    ),
                    IO.DynamicCombo.Input(
                        "num_speakers",
                        options=speaker_options,
                        display_name="Number of Speakers",
                        tooltip=(
                            f"How many speakers (2-{MAX_SPEAKERS}). "
                            "Changing this shows/hides speaker audio inputs."
                        ),
                    ),
                ],
                outputs=[
                    IO.Audio.Output(display_name="audio"),
                ],
            )

        @classmethod
        def validate_inputs(cls, model_path=None):
            return True if model_path is None else validate_model(model_path)

        @classmethod
        def fingerprint_inputs(cls, seed=0, **kwargs):
            return seed_fingerprint(seed)

        @classmethod
        def execute(
            cls,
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
            pause_after_speaker: float,
            num_speakers: dict,
        ) -> "IO.NodeOutput":
            audio = _generate_dialogue(
                model_path, text, int(num_speakers["num_speakers"]), num_speakers,
                steps, guidance_strength, guidance_method, device, dtype, attention,
                seed, keep_model_loaded, pause_after_speaker,
            )
            return IO.NodeOutput(audio)


# ---------------------------------------------------------------------------
# V2 fallback (old INPUT_TYPES API)
# ---------------------------------------------------------------------------

else:
    class LongCatMultiSpeakerTTS(LegacyNode):  # type: ignore[no-redef]
        """
        LongCat-AudioDiT Multi-Speaker TTS (legacy fallback — upgrade ComfyUI
        to 0.8.1+ for dynamic speaker inputs).
        """

        @classmethod
        def INPUT_TYPES(cls):
            model_names = get_model_names()
            optional_inputs = {}
            for i in range(1, MAX_SPEAKERS + 1):
                optional_inputs[f"speaker_{i}_audio"] = ("AUDIO", {
                    "tooltip": (
                        f"Reference audio for speaker {i}. "
                        f"Use [speaker_{i}]: in text."
                    ),
                })
                optional_inputs[f"speaker_{i}_ref_text"] = ("STRING", {
                    "multiline": False,
                    "default": "",
                    "tooltip": f"Transcript of speaker {i}'s reference audio.",
                })

            return {
                "required": {
                    "model_path": (model_names, {
                        "tooltip": "LongCat-AudioDiT model.",
                    }),
                    "text": ("STRING", {
                        "multiline": True,
                        "default": (
                            "[speaker_1]: Hello, I'm speaker one.\n"
                            "[speaker_2]: And I'm speaker two!"
                        ),
                    }),
                    "num_speakers": ("INT", {
                        "default": 2, "min": 2, "max": MAX_SPEAKERS, "step": 1,
                        "tooltip": f"Number of active speakers (2-{MAX_SPEAKERS}).",
                    }),
                    "steps": ("INT", {
                        "default": 16, "min": 4, "max": 64, "step": 1,
                        "tooltip": "Time points per turn. The sampler runs one fewer Euler update (16 gives 15).",
                    }),
                    "guidance_strength": ("FLOAT", {
                        "default": 4.0, "min": 0.0, "max": 10.0, "step": 0.5,
                        "tooltip": "CFG/APG guidance strength.",
                    }),
                    "guidance_method": (["cfg", "apg"], {
                        "default": "apg",
                        "tooltip": "Guidance method. 'apg' recommended for voice cloning.",
                    }),
                    "device": (["auto", "cuda", "cpu", "mps"], {"default": "auto"}),
                    "dtype": (["auto", "bf16", "fp16", "fp32"], {"default": "auto"}),
                    "attention": (["auto", "sdpa", "sage_attention", "flash_attention"], {
                        "default": "auto",
                    }),
                    "seed": ("INT", {
                        "default": 0, "min": 0, "max": 2**31 - 1,
                        "tooltip": "Random seed. 0 = random.",
                    }),
                    "pause_after_speaker": ("FLOAT", {
                        "default": 0.4, "min": 0.0, "max": 5.0, "step": 0.1,
                        "tooltip": "Seconds of silence after each speaker's turn.",
                    }),
                    "keep_model_loaded": ("BOOLEAN", {"default": True}),
                },
                "optional": optional_inputs,
            }

        RETURN_TYPES = ("AUDIO",)
        RETURN_NAMES = ("audio",)
        FUNCTION = "generate"
        CATEGORY = "LongCat-AudioDiT"
        DESCRIPTION = "LongCat-AudioDiT Multi-Speaker TTS."

        def generate(
            self,
            model_path,
            text,
            num_speakers,
            steps,
            guidance_strength,
            guidance_method,
            device,
            dtype,
            attention,
            seed,
            pause_after_speaker,
            keep_model_loaded,
            **kwargs,
        ):
            audio = _generate_dialogue(
                model_path, text, num_speakers, kwargs, steps, guidance_strength,
                guidance_method, device, dtype, attention, seed, keep_model_loaded,
                pause_after_speaker,
            )
            return (audio,)

"""ComfyUI loader, single-voice and dialogue nodes for AudioDiT2 NAR."""

import math
import secrets
import unicodedata
from functools import partial

import torch

from . import common, v2_loader
from .multi_speaker_node import MAX_SPEAKERS, _parse_dialogue_lines

try:
    from comfy_api.latest import IO
except ImportError:
    IO = None


MODEL_TYPE = "LONGCAT_AUDIODIT2_MODEL"
CATEGORY = "LongCat-AudioDiT/AudioDiT2"
SEED = {"default": 0, "min": 0, "max": 2**31 - 1, "tooltip": "Use 0 for a new random seed."}
PAUSE = {"default": 0.4, "min": 0.0, "max": 2.0, "step": 0.1, "tooltip": "Seconds between turns."}
DIALOGUE = "[speaker_1]: Did you hear the rain?\n[speaker_2]: I did. It woke me up."
# Both released NAR families have the same waveform configuration.
SAMPLE_RATE = 24000
HOP = 2048
MAX_SECONDS = 60
MAX_FRAMES = MAX_SECONDS * SAMPLE_RATE // HOP


class LongCatAudioDiT2Loader:
    CATEGORY = CATEGORY
    FUNCTION = "load"
    RETURN_TYPES = (MODEL_TYPE,)
    RETURN_NAMES = ("model",)
    DESCRIPTION = "Load an AudioDiT2 NAR voice model and its tokenizer."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (v2_loader.model_names(),),
                "device": (v2_loader.device_choices(),),
                "precision": (["auto", "bf16", "fp32"], {
                    "default": "auto",
                    "tooltip": "Compute precision only. FP32 here still uses the selected BF16 or INT8 file.",
                }),
                "download_if_missing": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Download only the selected missing .safetensors file from Hugging Face "
                               "(7.67 GB BF16 or 4.48 GB INT8). The tokenizer is included with the nodes.",
                }),
            },
            "optional": {
                "cuda_graphs": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Off uses ComfyUI's default memory management, including AIMDO. "
                               "On keeps this model resident during inference on NVIDIA GPUs. "
                               "Faster for NFT and repeated runs. New text or audio lengths need a new capture.",
                }),
            },
        }

    def load(self, model, device, precision, download_if_missing=False, cuda_graphs=False):
        common.check_interrupt()
        return (v2_loader.load_model(model, device, precision, download_if_missing, cuda_graphs),)


def _prepare_reference(audio, transcript, seconds=0.0):
    ref = common.Reference.from_audio(audio, transcript)
    if not ref.text:
        raise ValueError("Voice cloning needs the transcript of the reference audio.")
    wav = ref.prepare(SAMPLE_RATE).reshape(-1)
    frames = (wav.numel() + HOP - 1) // HOP
    if frames + max(1, int(seconds * SAMPLE_RATE / HOP)) > MAX_FRAMES:
        raise ValueError("Use a shorter reference or duration. Reference and speech share a 60-second limit.")
    return wav, ref.text


def _word_char(char):
    return char.isdigit() or "LATIN" in unicodedata.name(char, "")


def _render(bundle, turns, references, seed, seconds=0.0, pause=0.0):
    from ..audiodit2.model import estimate_speech_seconds

    common.check_interrupt()
    # Check the entire script before activating weights or allocating text attention.
    # Explicit durations let the caller choose a faster pace than the estimate.
    if not seconds:
        for index, (speaker, text) in enumerate(turns, start=1):
            wav, transcript = references.get(speaker, (None, None))
            frames = (wav.numel() + HOP - 1) // HOP if wav is not None else 0
            ref_seconds = frames * HOP / SAMPLE_RATE
            if estimate_speech_seconds(text, transcript, ref_seconds) + ref_seconds > MAX_SECONDS:
                raise ValueError(f"Turn {index} would exceed the estimated 60-second limit including "
                                 "the reference. Split the text or use a shorter reference.")
    model = v2_loader.activate(bundle)
    variant = "DMDR" if model.generator.distilled else "NFT"
    seed = seed or secrets.randbelow(SEED["max"]) + 1
    parts = []
    with common.generation_progress(
        f"LongCat AudioDiT2 {variant}", model.generator.sampling_steps, len(turns)
    ) as progress:
        for index, (speaker, text) in enumerate(turns):
            common.check_interrupt()
            wav, transcript = references.get(speaker, (None, None))
            # Upstream supplies a separator for , . ? ! only. Do not join two Latin words.
            if transcript and _word_char(transcript[-1]) and _word_char(text[0]):
                transcript += " "
            result = model.synthesize(
                text, tokenizer=bundle.tokenizer, prompt_audio=wav, prompt_text=transcript,
                seed=seed + index, target_seconds=seconds or None,
                callback=partial(progress, index), device=bundle.device,
            )
            common.check_interrupt()
            audio = result.waveform.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
            if not audio.numel() or not torch.isfinite(audio).all() or result.sample_rate != SAMPLE_RATE:
                raise RuntimeError("AudioDiT2 returned invalid audio. Verify the checkpoint and precision.")
            if index and pause:
                parts.append(torch.zeros(round(pause * SAMPLE_RATE), dtype=torch.float32))
            parts.append(audio)
    return {"waveform": torch.cat(parts).reshape(1, 1, -1), "sample_rate": SAMPLE_RATE}


class LongCatAudioDiT2TTS:
    CATEGORY = CATEGORY
    FUNCTION = "generate"
    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    DESCRIPTION = "Generate speech from text, or add a reference clip and its transcript to clone a voice."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (MODEL_TYPE,),
                "text": ("STRING", {"multiline": True, "default": "A little rain never stopped us."}),
                "seed": ("INT", dict(SEED)),
                "duration_seconds": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": float(MAX_SECONDS), "step": 0.1,
                    "tooltip": "Speech duration in seconds, excluding the reference. Use 0 to estimate from text.",
                }),
            },
            "optional": {
                "prompt_audio": ("AUDIO", {"tooltip": "A short, clear voice recording."}),
                "prompt_text": ("STRING", {
                    "multiline": True, "default": "",
                    "tooltip": "Exact transcript of the reference. Leave blank for text-only generation.",
                }),
            },
        }

    @classmethod
    def IS_CHANGED(cls, seed=0, **kwargs):
        return common.seed_fingerprint(seed)

    def generate(self, model, text, seed, duration_seconds=0.0, prompt_audio=None, prompt_text=""):
        common.check_interrupt()
        text = common.normalize_line(text)
        if not math.isfinite(duration_seconds) or not 0 <= duration_seconds <= MAX_SECONDS:
            raise ValueError("Duration must be between 0 and 60 seconds.")
        references = {}
        if prompt_audio is not None:
            references[0] = _prepare_reference(prompt_audio, prompt_text, duration_seconds)
        elif (prompt_text or "").strip():
            raise ValueError("Connect reference audio for the transcript, or clear the transcript.")
        return (_render(model, [(0, text)], references, seed, seconds=duration_seconds),)


def _dialogue(model, text, seed, pause_after_speaker, count, inputs):
    common.check_interrupt()
    if not 2 <= count <= MAX_SPEAKERS:
        raise ValueError(f"Choose between 2 and {MAX_SPEAKERS} speakers.")
    if not 0 <= pause_after_speaker <= PAUSE["max"]:
        raise ValueError("Pause must be between 0 and 2 seconds.")
    turns = _parse_dialogue_lines(text)
    for speaker, _ in turns:
        if not 0 <= speaker < count:
            raise ValueError(f"Speaker {speaker + 1} is outside the selected range 1–{count}.")
    references = {}
    for i in range(1, count + 1):
        common.check_interrupt()
        try:
            references[i - 1] = _prepare_reference(
                inputs.get(f"speaker_{i}_audio"), inputs.get(f"speaker_{i}_ref_text")
            )
        except ValueError as error:
            raise ValueError(f"Speaker {i}: {error}") from error
    return _render(model, turns, references, seed, pause=pause_after_speaker)


if IO is not None and hasattr(IO, "DynamicCombo"):
    class LongCatAudioDiT2MultiSpeaker(IO.ComfyNode):
        @classmethod
        def define_schema(cls):
            options = []
            for count in range(2, MAX_SPEAKERS + 1):
                slots = []
                for i in range(1, count + 1):
                    slots.extend([
                        IO.Audio.Input(f"speaker_{i}_audio", tooltip=f"Reference for [speaker_{i}]."),
                        IO.String.Input(f"speaker_{i}_ref_text", default="", tooltip="Reference transcript."),
                    ])
                options.append(IO.DynamicCombo.Option(key=str(count), inputs=slots))
            return IO.Schema(
                node_id="LongCatAudioDiT2MultiSpeaker",
                display_name="LongCat AudioDiT2 Multi-Speaker TTS",
                category=CATEGORY,
                description="Generate one turn at a time. Supply a clip and transcript for every speaker.",
                inputs=[
                    IO.Custom(MODEL_TYPE).Input("model"),
                    IO.String.Input("text", multiline=True, default=DIALOGUE),
                    IO.Int.Input("seed", **SEED),
                    IO.Float.Input("pause_after_speaker", **PAUSE),
                    IO.DynamicCombo.Input("num_speakers", options=options, display_name="Number of Speakers"),
                ],
                outputs=[IO.Audio.Output(display_name="audio")],
            )

        @classmethod
        def fingerprint_inputs(cls, seed=0, **kwargs):
            return common.seed_fingerprint(seed)

        @classmethod
        def execute(cls, model, text, seed, pause_after_speaker, num_speakers):
            return IO.NodeOutput(_dialogue(
                model, text, seed, pause_after_speaker, int(num_speakers["num_speakers"]), num_speakers,
            ))
else:
    class LongCatAudioDiT2MultiSpeaker:
        CATEGORY = CATEGORY
        FUNCTION = "generate"
        RETURN_TYPES = ("AUDIO",)
        RETURN_NAMES = ("audio",)

        @classmethod
        def INPUT_TYPES(cls):
            slots = {}
            for i in range(1, MAX_SPEAKERS + 1):
                slots[f"speaker_{i}_audio"] = ("AUDIO",)
                slots[f"speaker_{i}_ref_text"] = ("STRING", {"default": ""})
            return {
                "required": {
                    "model": (MODEL_TYPE,),
                    "text": ("STRING", {"multiline": True, "default": DIALOGUE}),
                    "seed": ("INT", dict(SEED)),
                    "pause_after_speaker": ("FLOAT", dict(PAUSE)),
                    "num_speakers": ("INT", {"default": 2, "min": 2, "max": MAX_SPEAKERS}),
                },
                "optional": slots,
            }

        @classmethod
        def IS_CHANGED(cls, seed=0, **kwargs):
            return common.seed_fingerprint(seed)

        def generate(self, model, text, seed, pause_after_speaker, num_speakers, **kwargs):
            return (_dialogue(model, text, seed, pause_after_speaker, num_speakers, kwargs),)

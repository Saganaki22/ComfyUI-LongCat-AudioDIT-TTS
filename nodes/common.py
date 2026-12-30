"""Shared generation progress, validation, reference preprocessing and v1 synthesis."""

import logging
import secrets
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial

import torch
from tqdm import tqdm

from . import loader
from .model_cache import use_model

try:
    from comfy import utils as comfy_utils
    from comfy.model_management import throw_exception_if_processing_interrupted
    from comfy.utils import ProgressBar
except ImportError:
    comfy_utils = None
    ProgressBar = None
    throw_exception_if_processing_interrupted = None


logger = logging.getLogger("LongCatAudioDiT")


def check_interrupt():
    if throw_exception_if_processing_interrupted is not None:
        throw_exception_if_processing_interrupted()


@contextmanager
def generation_progress(label, steps_per_turn, turns):
    """Keep one terminal timer and one ComfyUI progress bar for the full script."""
    total = turns * steps_per_turn
    ui = ProgressBar(total) if ProgressBar else None
    with tqdm(
        total=total, desc=label, unit="step", dynamic_ncols=True, leave=True,
        disable=not getattr(comfy_utils, "PROGRESS_BAR_ENABLED", True),
        mininterval=0, miniters=1,
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed_s:.3f}s<{remaining}, {rate_fmt}]",
    ) as cli:
        current = 0

        def update(turn, step, count):
            nonlocal current
            check_interrupt()
            current = turn * count + step
            if ui:
                ui.update_absolute(current, turns * count)
            if current < total:
                cli.update(current - cli.n)

        yield update
        # close() renders 100% once, after decoding and CPU transfer. On failure
        # or cancellation, leave the last partial line instead.
        cli.n = current


def validate_model(model_path):
    # Older workflows stored the status label as part of the combo value.
    if not isinstance(model_path, str) or loader._strip_auto_download_suffix(model_path) not in loader.get_model_names():
        return f"Unknown LongCat AudioDiT model: {model_path!r}"
    return True


def seed_fingerprint(seed):
    return float("nan") if not seed else seed


class LegacyNode:
    @classmethod
    def VALIDATE_INPUTS(cls, model_path=None):
        # A linked model selection is only available during execution.
        return True if model_path is None else validate_model(model_path)

    @classmethod
    def IS_CHANGED(cls, seed=0, **kwargs):
        return seed_fingerprint(seed)


def normalize_line(text):
    text = loader.normalize_text(text).strip()
    if not text:
        raise ValueError("Text cannot be empty after normalization.")
    return text


@dataclass
class Reference:
    waveform: torch.Tensor
    sample_rate: int
    text: str

    @classmethod
    def from_audio(cls, audio, transcript=""):
        if not isinstance(audio, dict):
            raise ValueError("Connect an AUDIO reference.")
        wav, sr = audio.get("waveform"), audio.get("sample_rate")
        if not isinstance(sr, int) or sr <= 0:
            raise ValueError("Reference sample rate must be a positive integer.")
        if not isinstance(wav, torch.Tensor) or wav.ndim != 3 or not wav.numel():
            raise ValueError("Reference waveform must be non-empty [batch, channels, samples].")
        mono = wav[0].detach().to(device="cpu", dtype=torch.float32).mean(dim=0)
        if not torch.isfinite(mono).all() or mono.abs().max() == 0:
            raise ValueError("Reference audio must contain finite, non-silent samples.")
        return cls(mono, sr, loader.normalize_text(transcript or "").strip())

    def prepare(self, target_sr):
        wav = self.waveform
        if self.sample_rate != target_sr:
            try:
                from comfy.audio import resample
            except ImportError:
                # Older ComfyUI releases also ship SciPy.
                from scipy.signal import resample_poly
                wav = torch.from_numpy(resample_poly(wav.numpy(), target_sr, self.sample_rate))
            else:
                wav = resample(wav, self.sample_rate, target_sr)
        # Upstream v1 load_audio normalizes the mono, resampled peak to -6 dBFS.
        peak = wav.abs().max()
        if not torch.isfinite(peak) or peak == 0:
            raise ValueError("Reference audio is silent or non-finite after resampling.")
        wav = (wav * (10 ** (-6 / 20) / (peak + 1e-8))).clamp(-1, 1)
        return wav.reshape(1, 1, -1)


def duration_frames(config, text, prompt_samples=0, prompt_text=""):
    sr, hop = config.sampling_rate, config.latent_hop
    limit = int(config.max_wav_duration * sr // hop)
    # encode_prompt_audio rounds up to the hop, then removes its extra padding.
    # Counting here avoids a second, stochastic VAE pass just to get a length.
    prompt_frames = (prompt_samples + hop - 1) // hop
    remaining = limit - prompt_frames
    if remaining < 1:
        raise ValueError(
            f"Reference audio leaves no generation frames. Use a shorter clip "
            f"(prompt and speech must fit in {config.max_wav_duration:g} seconds)."
        )
    seconds = loader.approx_duration_from_text(text, max_duration=config.max_wav_duration)
    if prompt_text:
        estimate = loader.approx_duration_from_text(prompt_text, max_duration=config.max_wav_duration)
        speed = (prompt_frames * hop / sr) / max(estimate, 0.1)
        seconds *= min(1.5, max(1.0, speed))
    requested = max(1, int(seconds * sr // hop))
    if requested > remaining:
        logger.warning("Speech may be truncated. Split the text or shorten the reference audio.")
    return prompt_frames + min(requested, remaining)


def synthesize(
    model_path, turns, references, steps, guidance_strength, guidance_method,
    device, dtype, attention, seed, keep_model_loaded, pause_after_speaker=0.0,
):
    check_interrupt()
    valid = validate_model(model_path)
    if valid is not True:
        raise ValueError(valid)
    with use_model(
        model_path, device, dtype, attention, keep_model_loaded, clone=bool(references)
    ) as (model, tokenizer), generation_progress("LongCat AudioDiT", steps - 1, len(turns)) as progress:
        check_interrupt()
        sr = model.config.sampling_rate
        prompts = {i: ref.prepare(sr) for i, ref in references.items()}
        durations = [
            duration_frames(
                model.config, line, prompts[i].shape[-1] if i in prompts else 0,
                references[i].text if i in references else "",
            )
            for i, line in turns
        ]
        parts = []
        pause = torch.zeros(int(pause_after_speaker * sr), dtype=torch.float32)
        base_seed = seed or secrets.randbelow(2**31 - 1) + 1
        for index, ((speaker, line), duration) in enumerate(zip(turns, durations)):
            check_interrupt()
            prompt = prompts.get(speaker)
            if prompt is not None:
                prompt = prompt.to(model.device)
                line = f"{references[speaker].text} {line}".strip()
            inputs = tokenizer([line], padding="longest", return_tensors="pt")
            with torch.no_grad():
                output = model(
                    input_ids=inputs.input_ids.to(model.device),
                    attention_mask=inputs.attention_mask.to(model.device),
                    prompt_audio=prompt,
                    duration=duration,
                    steps=steps,
                    cfg_strength=guidance_strength,
                    guidance_method=guidance_method,
                    seed=base_seed + index,
                    callback=partial(progress, index),
                )
            wav = output.waveform.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
            if not wav.numel() or not torch.isfinite(wav).all():
                raise RuntimeError("AudioDiT returned empty or non-finite audio. Try BF16 or FP32.")
            if index and pause.numel():
                parts.append(pause)
            parts.append(wav)
        return {"waveform": torch.cat(parts).reshape(1, 1, -1), "sample_rate": sr}

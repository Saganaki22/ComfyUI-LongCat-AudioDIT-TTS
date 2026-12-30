"""LongCat-AudioDiT2 NAR inference, adapted from Meituan (MIT, see LICENSE)."""

import math
import re
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .sampling import NARGenerator
from .vae import AudioDiTVae


@dataclass
class SynthesisOutput:
    waveform: torch.Tensor
    sample_rate: int
    latent: torch.Tensor


def normalize_text(text):
    return re.sub(r"\s+", " ", re.sub(r'["“”‘’]', " ", text.lower()))


def estimate_seconds(text):
    """Estimate speaking time using the original Chinese and English rates."""
    chars = re.sub(r"\s+", "", text)
    chinese = sum("\u4e00" <= char <= "\u9fff" for char in chars)
    letters = sum(char.isalpha() and not "\u4e00" <= char <= "\u9fff" for char in chars)
    other = len(chars) - chinese - letters
    if chinese > letters:
        chinese += other
    else:
        letters += other
    return chinese * 0.21 + letters * 0.082


def estimate_speech_seconds(text, transcript, ref_seconds):
    """Adjust the estimated speech duration for the pace of the reference."""
    reference = estimate_seconds(transcript or "")
    pace = min(1.5, max(1.0, ref_seconds / reference)) if reference else 1.0
    return estimate_seconds(text) * pace


def _text_encoder(settings):
    from transformers import UMT5Config, UMT5EncoderModel

    # Ignore obsolete Transformers 4 generation options. UMT5Config derives
    # the gated activation and inner dimensions from the fields below.
    keys = (
        "vocab_size", "d_model", "d_kv", "d_ff", "num_layers", "num_heads",
        "relative_attention_num_buckets", "relative_attention_max_distance",
        "dropout_rate", "layer_norm_epsilon", "initializer_factor", "feed_forward_proj",
        "pad_token_id", "eos_token_id", "decoder_start_token_id",
    )
    config = UMT5Config(**{key: settings[key] for key in keys if key in settings})
    return UMT5EncoderModel(config)


class LongCatAudioDiT2(nn.Module):
    """One merged NAR checkpoint. No AutoModel registration or remote code."""

    def __init__(self, config, operations=None):
        super().__init__()
        if config.get("architecture") != "nar" or config.get("family") not in {"pretrained", "dmd"}:
            raise ValueError("Expected a LongCat-AudioDiT2 NAR NFT or DMDR checkpoint")
        if not config.get("merged") or config.get("schema_version", 1) != 1:
            raise ValueError("Only merged LongCat-AudioDiT2 inference checkpoints are supported")
        self.config = config
        self._execution_device = None
        hparams = config["hparams"]
        self.sample_rate = hparams["sampling_rate"]
        self.hop = hparams["hop_size"] * hparams["latent_hop"]
        self.max_seconds = hparams.get("max_wav_duration", 60)
        self.generator = NARGenerator(config, operations)
        self.text_encoder = _text_encoder(config["synthesis"]["text_encoder"])
        self.vae = AudioDiTVae(config["synthesis"]["vae"])
        if (self.hop != self.vae.downsampling_ratio
                or hparams["num_mels"] != self.vae.config.latent_dim
                or hparams["dit_text_dim"] != self.text_encoder.config.d_model):
            raise ValueError("NAR dimensions do not match the bundled WavVAE or text encoder")
        self.tie_weights()
        self.eval()

    @property
    def device(self):
        return self._execution_device or self.text_encoder.shared.weight.device

    @device.setter
    def device(self, value):
        # ModelPatcher updates the execution device independently of any
        # individual weight, which may still be on the offload device.
        self._execution_device = None if value is None else torch.device(value)

    def tie_weights(self):
        # Official files save only shared.weight. Restore the alias after
        # load_state_dict(assign=True), including Transformers 5 encoders.
        self.text_encoder.encoder.embed_tokens = self.text_encoder.shared

    def reset_buffers(self):
        """Rebuild non-persistent RoPE tables after loading on the meta device."""
        self.generator.transformer.rotary_embed.reset(self.device)

    def _encode_text(self, tokenizer, conditioning, device):
        inputs = tokenizer([conditioning], padding=True, return_tensors="pt")
        ids = inputs["input_ids"].to(device)
        mask = inputs["attention_mask"].to(device)
        output = self.text_encoder(input_ids=ids, attention_mask=mask, output_hidden_states=True)
        dims = (output.last_hidden_state.shape[-1],)
        hidden = F.layer_norm(output.last_hidden_state, dims, eps=1e-6)
        embedding = F.layer_norm(output.hidden_states[0], dims, eps=1e-6)
        return (hidden + embedding).float(), mask.sum(dim=1)

    def _encode_prompt(self, audio, device, rng):
        if audio is None:
            return torch.empty(1, 0, self.vae.config.latent_dim, device=device)
        if audio.ndim != 1 or not audio.numel() or not torch.isfinite(audio).all():
            raise ValueError("Prompt audio must be a nonempty finite mono waveform")
        frames = (audio.numel() + self.hop - 1) // self.hop
        if frames >= int(self.max_seconds * self.sample_rate / self.hop):
            raise ValueError("Prompt exhausts the model's duration limit")
        waveform = audio.to(device=device, dtype=torch.float32)
        peak = waveform.abs().max()
        waveform = (waveform * (10 ** (-6 / 20) / (peak + 1e-8))).clamp(-1, 1)
        padded = F.pad(waveform, (0, (-waveform.numel()) % self.hop + 3 * self.hop))
        encoded = self.vae.encode(padded[None, None], generator=rng)
        return encoded[..., :-3].transpose(1, 2)

    @torch.no_grad()
    def synthesize(self, text, *, tokenizer, prompt_audio=None, prompt_text=None,
                   seed=1024, target_seconds=None, callback=None, device=None):
        """Synthesize a single utterance. Supply 1-D mono reference audio at the model rate."""
        if (prompt_audio is None) != (prompt_text is None):
            raise ValueError("Voice cloning requires both prompt audio and a transcript")
        text = normalize_text(text)
        transcript = normalize_text(prompt_text or "")
        if not text.strip():
            raise ValueError("Text must contain at least one non-whitespace character")
        if prompt_audio is not None and not transcript.strip():
            raise ValueError("Voice cloning needs a nonempty transcript")
        if target_seconds is not None and (not math.isfinite(target_seconds) or target_seconds <= 0):
            raise ValueError("Target seconds must be positive and finite")

        device = self.device if device is None else torch.device(device)
        # One private stream covers both VAE bottleneck noise and diffusion.
        rng = torch.Generator(device=device).manual_seed(seed)
        prompt = self._encode_prompt(prompt_audio, device, rng)
        separator = " " if transcript and transcript[-1] in ",.?!" else ""
        hidden, lengths = self._encode_text(tokenizer, transcript + separator + text, device)

        frames = prompt.shape[1]
        if target_seconds is None:
            prompt_duration = frames * self.hop / self.sample_rate
            target_seconds = estimate_speech_seconds(text, transcript, prompt_duration)
        maximum = int(self.max_seconds * self.sample_rate / self.hop)
        total = min(maximum, frames + max(1, int(target_seconds * self.sample_rate / self.hop)))
        latent = self.generator(hidden, lengths, prompt, total, rng, callback)[:, frames:]
        waveform = self.vae.decode(latent.float().transpose(1, 2))[0, 0]
        return SynthesisOutput(waveform, self.sample_rate, latent)

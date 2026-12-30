"""NAR CrossDiT adapted from Meituan LongCat-AudioDiT2 (MIT, see LICENSE).

Keep the published tensor paths. Only attention and feed-forward matrices inside
transformer_blocks use the injected operations, so the compute dtype is always
defined by an ordinary floating-point projection outside the blocks.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


class TimestepEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.time_mlp = nn.Sequential(nn.Linear(256, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, time):
        frequencies = torch.arange(128, device=time.device, dtype=torch.float32)
        frequencies = torch.exp(frequencies * -(math.log(10000) / 127))
        phases = 1000 * time[:, None] * frequencies[None]
        return self.time_mlp(torch.cat((phases.sin(), phases.cos()), dim=-1).to(time.dtype))


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim):
        super().__init__()
        self.head_dim = head_dim
        self.register_buffer("cos_cached", None, persistent=False)
        self.register_buffer("sin_cached", None, persistent=False)

    def reset(self, device, length=2048):
        frequency = torch.arange(0, self.head_dim, 2, device=device).float()
        inv_freq = 1.0 / (100000 ** (frequency / self.head_dim))
        phases = torch.outer(torch.arange(length, device=device).float(), inv_freq)
        phases = torch.cat((phases, phases), dim=-1)
        self.cos_cached = phases.cos()
        self.sin_cached = phases.sin()

    def forward(self, x):
        length = x.shape[1]
        if (self.cos_cached is None or self.cos_cached.device != x.device
                or self.cos_cached.shape[0] < length):
            self.reset(x.device, max(length, 2048))
        return self.cos_cached[:length].to(x.dtype), self.sin_cached[:length].to(x.dtype)


def apply_rotary(x, rope):
    left, right = x.chunk(2, dim=-1)
    rotated = torch.cat((-right, left), dim=-1)
    cos, sin = rope
    return (x.float() * cos + rotated.float() * sin).to(x.dtype)


class Embedder(nn.Module):
    def __init__(self, in_dim, dim):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, x, mask=None):
        if mask is None:
            return self.proj(x)
        padding = ~mask.unsqueeze(-1)
        return self.proj(x.masked_fill(padding, 0.0)).masked_fill(padding, 0.0)


class GRN(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, dim))

    def forward(self, x):
        norm = torch.norm(x, p=2, dim=1, keepdim=True)
        scale = norm / (norm.mean(dim=-1, keepdim=True) + 1e-6)
        return self.gamma * (x * scale) + self.beta + x


class ConvNeXtV2Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, dim * 2)
        self.grn = GRN(dim * 2)
        self.pwconv2 = nn.Linear(dim * 2, dim)

    def forward(self, x):
        hidden = self.dwconv(x.transpose(1, 2)).transpose(1, 2)
        hidden = F.silu(self.pwconv1(self.norm(hidden)))
        return x + self.pwconv2(self.grn(hidden))


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        value = x.float()
        normed = value * torch.rsqrt(value.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return normed.to(x.dtype) * self.weight


class Attention(nn.Module):
    def __init__(self, dim, heads, linear):
        super().__init__()
        self.heads = heads
        self.to_q = linear(dim, dim)
        self.to_k = linear(dim, dim)
        self.to_v = linear(dim, dim)
        self.q_norm = RMSNorm(dim)
        self.k_norm = RMSNorm(dim)
        self.to_out = nn.Sequential(linear(dim, dim))

    def _heads(self, x):
        return x.view(x.shape[0], x.shape[1], self.heads, -1).transpose(1, 2)

    def forward(self, x, context, key_mask, rope, key_rope):
        query = apply_rotary(self._heads(self.q_norm(self.to_q(x))), rope)
        key = apply_rotary(self._heads(self.k_norm(self.to_k(context))), key_rope)
        value = self._heads(self.to_v(context))
        mask = key_mask[:, None, None, :] if key_mask is not None else None
        attended = F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
        return self.to_out(attended.transpose(1, 2).reshape_as(x).to(query.dtype))


class FeedForward(nn.Module):
    def __init__(self, dim, mult, linear):
        super().__init__()
        hidden = int(dim * mult)
        self.ff = nn.Sequential(
            nn.Sequential(linear(dim, hidden), nn.GELU(approximate="tanh")),
            nn.Identity(),  # Dropout in the original training model.
            linear(hidden, dim),
        )

    def forward(self, x):
        return self.ff(x)


def modulate(x, scale, shift):
    normed = F.layer_norm(x.float(), (x.shape[-1],), eps=1e-6).to(x.dtype)
    return normed * (1 + scale[:, None]) + shift[:, None]


class CrossDiTBlock(nn.Module):
    def __init__(self, dim, heads, ff_mult, linear):
        super().__init__()
        self.adaln_scale_shift = nn.Parameter(torch.randn(dim * 6) / dim**0.5)
        self.attn = Attention(dim, heads, linear)
        self.cross_attn = Attention(dim, heads, linear)
        self.ff = FeedForward(dim, ff_mult, linear)

    def forward(self, x, text, mask, text_mask, rope, text_rope, modulation):
        values = modulation + self.adaln_scale_shift[None]
        gate, scale, shift, ff_gate, ff_scale, ff_shift = values.chunk(6, dim=-1)
        normed = modulate(x, scale, shift)
        x = x + gate[:, None] * self.attn(normed, normed, mask, rope, rope)
        x = x + self.cross_attn(x, text, text_mask, rope, text_rope)
        return x + ff_gate[:, None] * self.ff(modulate(x, ff_scale, ff_shift))


class OutputNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.linear = nn.Linear(dim, dim * 2)

    def forward(self, x, cond):
        scale, shift = self.linear(F.silu(cond)).chunk(2, dim=-1)
        return modulate(x, scale, shift)


class CrossDiT(nn.Module):
    def __init__(self, hparams, operations=None):
        super().__init__()
        dim = hparams["dit_dim"]
        heads = hparams["dit_heads"]
        depth = hparams["dit_depth"]
        ff_mult = hparams.get("dit_ff_mult", 2)
        channels = hparams["num_mels"]
        if dim % (2 * heads):
            raise ValueError("Each attention head needs an even number of channels for RoPE")
        self.long_skip = hparams.get("dit_long_skip", False)
        self.long_skip_layer = hparams.get("dit_long_skip_layer")
        if self.long_skip_layer is not None and (
            not self.long_skip or not 1 <= self.long_skip_layer <= depth
        ):
            raise ValueError("Invalid NAR long skip layer")

        self.time_embed = TimestepEmbedding(dim)
        self.input_embed = Embedder(channels, dim)
        self.text_embed = Embedder(hparams["dit_text_dim"], dim)
        self.rotary_embed = RotaryEmbedding(dim // heads)
        linear = nn.Linear if operations is None else operations.Linear
        self.transformer_blocks = nn.ModuleList(
            CrossDiTBlock(dim, heads, ff_mult, linear) for _ in range(depth)
        )
        self.norm_out = OutputNorm(dim)
        self.proj_out = nn.Linear(dim, channels)
        self.adaln_global_mlp = nn.Module()
        self.adaln_global_mlp.mlp = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        self.text_conv_layer = nn.Sequential(*(ConvNeXtV2Block(dim) for _ in range(4)))
        self.latent_embed = Embedder(channels, dim)
        self.latent_cond_embedder = Embedder(dim * 2, dim)

    def forward(self, x, text, text_len, time, mask, cond_mask, latent_cond):
        dtype = self.time_embed.time_mlp[0].weight.dtype
        time = self.time_embed(time.to(dtype).expand(x.shape[0]))
        text = self.text_conv_layer(self.text_embed(text.to(dtype), cond_mask))
        text = text.masked_fill(~cond_mask.unsqueeze(-1), 0.0)
        x = self.input_embed(x.to(dtype), mask)
        prompt = self.latent_embed(latent_cond.to(dtype), mask)
        x = self.latent_cond_embedder(torch.cat((x, prompt), dim=-1))
        skip = x
        rope = self.rotary_embed(x)
        text_rope = self.rotary_embed(text)
        conditioning = time + text.sum(1) / text_len[:, None]
        modulation = self.adaln_global_mlp.mlp(conditioning)
        for index, block in enumerate(self.transformer_blocks, 1):
            x = block(x, text, mask, cond_mask, rope, text_rope, modulation)
            if self.long_skip_layer == index:
                x = x + skip
        if self.long_skip:
            x = x + skip
        return self.proj_out(self.norm_out(x, conditioning))

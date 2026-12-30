"""NAR synthesis schedules adapted from Meituan LongCat-AudioDiT2 (MIT)."""

from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F

from .backbone import CrossDiT


def _apg(conditional, unconditional, momentum):
    """Upstream APG with guidance 4, momentum -0.3, eta 0.5 and no clipping."""
    momentum = conditional - unconditional + (-0.3 * momentum)
    # Project in double precision. MPS does not implement fp64.
    device = "cpu" if conditional.device.type == "mps" else conditional.device
    delta = momentum.to(device=device, dtype=torch.float64)
    target = conditional.to(device=device, dtype=torch.float64)
    direction = F.normalize(target, dim=(-1, -2))
    parallel = (delta * direction).sum(dim=(-1, -2), keepdim=True) * direction
    orthogonal = delta - parallel
    update = orthogonal.to(conditional) + 0.5 * parallel.to(conditional)
    return conditional + 4.0 * update, momentum


class NARGenerator(nn.Module):
    def __init__(self, config, operations):
        super().__init__()
        hparams = config["hparams"]
        self.transformer = CrossDiT(hparams, operations)
        self.step_graph = None
        self.distilled = config["family"] == "dmd"
        self.sigma = hparams.get("sigma", 0.0)
        self.distill_steps = hparams.get("dmdr", {}).get("dmd_distill_steps", 2)
        if self.distilled and self.distill_steps < 1:
            raise ValueError("Distilled NAR needs at least one sampling step")
        self.sampling_steps = self.distill_steps if self.distilled else 15

    def forward(self, text, lengths, prompt, duration, rng, callback):
        frames = torch.arange(duration, device=text.device)
        mask = torch.ones(text.shape[0], duration, dtype=torch.bool, device=text.device)
        text_mask = torch.arange(text.shape[1], device=text.device)[None] < lengths[:, None]
        prompt_mask = (frames < prompt.shape[1])[None, :, None]
        prompt = F.pad(prompt, (0, 0, 0, duration - prompt.shape[1]))
        sampler = self._dmdr if self.distilled else self._nft
        steps = (self.step_graph.session(self.transformer, text.device)
                 if self.step_graph is not None else nullcontext(self.transformer))
        with steps as step:
            return sampler(step, text, lengths, mask, text_mask, prompt, prompt_mask, rng, callback)

    def _dmdr(self, step, text, lengths, mask, text_mask, prompt, prompt_mask, rng, callback):
        estimate = prompt
        for i in range(self.distill_steps):
            noise = torch.empty_like(estimate).normal_(generator=rng)
            time = text.new_full((text.shape[0],), i / self.distill_steps)
            t = time[:, None, None]
            x = (1 - (1 - self.sigma) * t) * noise + t * estimate
            velocity = step(x, text, lengths, time, mask, text_mask, prompt)
            estimate = torch.where(prompt_mask, prompt, x + (1 - t) * velocity)
            if callback is not None:
                callback(i + 1, self.distill_steps)
        return estimate

    def _nft(self, step, text, lengths, mask, text_mask, prompt, prompt_mask, rng, callback):
        # torchdiffeq Euler over 16 time points makes 15 updates. Keep the
        # original grid and solver arithmetic without retaining the trajectory.
        state = torch.randn(prompt.shape, dtype=torch.float32, device=text.device, generator=rng)
        prompt_noise = state * prompt_mask
        empty_prompt = torch.zeros_like(prompt)
        empty_text = torch.zeros_like(text)
        times = torch.linspace(0, 1, self.sampling_steps + 1, device=text.device)
        momentum = 0.0
        for i, (t, end) in enumerate(zip(times[:-1], times[1:])):
            prompt_target = prompt_noise * (1 - t) + prompt * t
            x = torch.where(prompt_mask, prompt_target, state)
            pred = step(x, text, lengths, t, mask, text_mask, prompt)
            masked = x.masked_fill(prompt_mask, 0.0)
            null = step(masked, empty_text, lengths, t, mask, text_mask, empty_prompt)
            cond_sample = masked + (1 - t) * pred.masked_fill(prompt_mask, 0.0)
            null_sample = masked + (1 - t) * null.masked_fill(prompt_mask, 0.0)
            guided, momentum = _apg(cond_sample, null_sample, momentum)
            velocity = (guided - masked) / (1 - t)
            state = state + (end - t) * velocity
            if callback is not None:
                callback(i + 1, len(times) - 1)
        return state

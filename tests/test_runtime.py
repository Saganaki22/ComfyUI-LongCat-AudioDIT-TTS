"""Exercise the real v1 model with small CPU weights and Comfy's loading interface."""
from unittest.mock import Mock

import pytest
import torch

from longcat_plugin.audiodit import AudioDiTConfig, AudioDiTModel
from longcat_plugin.audiodit import modeling_audiodit
from longcat_plugin.nodes import management


def tiny_model():
    config = AudioDiTConfig(
        dit_dim=32, dit_depth=2, dit_heads=4, dit_ff_mult=2, dit_text_dim=16,
        latent_dim=4, latent_hop=4, repa_dit_layer=1, sampling_rate=24000,
        text_encoder_config=dict(vocab_size=64, d_model=16, d_kv=4, d_ff=32,
                                 num_layers=1, num_heads=4),
        vae_config=dict(channels=4, c_mults=[1, 2], strides=[2, 2],
                        downsampling_ratio=4, latent_dim=4, encoder_latent_dim=8)
    )
    return AudioDiTModel(config).eval()


def test_v1_reproducible_and_unmasked(monkeypatch):
    model = tiny_model()
    attn = model.transformer.blocks[0].self_attn
    record = Mock(wraps=attn.attention_fn)
    monkeypatch.setattr(attn, "attention_fn", record)
    args = dict(input_ids=torch.tensor([[4, 5, 1]]), attention_mask=torch.ones(1, 3).long(),
                duration=0, steps=4, seed=41)
    before = torch.get_rng_state()
    updates = []
    result = model(**args, callback=lambda step, total: updates.append((step, total)))
    assert updates == [(1, 3), (2, 3), (3, 3)]
    assert result.waveform.shape == (1, 4)
    assert record.call_args.kwargs["attn_mask"] is None
    assert torch.equal(before, torch.get_rng_state())
    assert torch.equal(model(**args).waveform, result.waveform)
    args.update(prompt_audio=torch.ones(1, 1, 12), duration=7, guidance_method="apg")
    cloned = model(**args)
    assert cloned.waveform.shape == (1, 16)
    assert torch.isfinite(cloned.waveform).all()
    assert torch.equal(model(**args).waveform, cloned.waveform)
    assert torch.equal(before, torch.get_rng_state())


def test_ode_cancellation(monkeypatch):
    def cancel():
        raise InterruptedError
    monkeypatch.setattr(modeling_audiodit, "throw_exception_if_processing_interrupted", cancel)
    with pytest.raises(InterruptedError):
        modeling_audiodit.odeint_euler(None, torch.zeros(1), torch.linspace(0, 1, 4))


def test_real_comfy_cpu_patcher_reloads_without_changing_speech():
    mm = pytest.importorskip("comfy.model_management")
    mp = pytest.importorskip("comfy.model_patcher")
    ops = pytest.importorskip("comfy.ops")
    device = torch.device("cpu")
    assert mm.get_torch_device().type == "cpu"
    with torch.inference_mode():
        model = tiny_model()
        args = dict(input_ids=torch.tensor([[4, 5, 1]]), attention_mask=torch.ones(1, 3).long(),
                    duration=4, steps=4, seed=1)
        expected = model(**args).waveform
        management._castable_layers(model, ops.manual_cast)
        owner = management.ManagedModel(model, device)
        owner.patcher = mp.ModelPatcher(model, load_device=device, offload_device=device)
        for _ in range(2):
            assert owner.activate() is model
            torch.testing.assert_close(model(**args).waveform, expected)
            owner.offload()


@pytest.mark.parametrize("dynamic", [False, True])
def test_comfy_manages_just_our_model(monkeypatch, dynamic):
    mm = pytest.importorskip("comfy.model_management")
    mp = pytest.importorskip("comfy.model_patcher")
    ops = pytest.importorskip("comfy.ops")
    model = tiny_model()
    patcher = Mock()
    monkeypatch.setattr(management, "_dynamic_enabled", lambda _: dynamic)
    monkeypatch.setattr(mp, "ModelPatcherDynamic" if dynamic else "ModelPatcher", patcher)
    monkeypatch.setattr(patcher, "__name__", "MockPatcher", raising=False)
    monkeypatch.setattr(mm, "load_models_gpu", Mock())
    monkeypatch.setattr(mm, "unload_model_and_clones", Mock(), raising=False)
    owner = management.ManagedModel(model, "cuda:0")
    model.model_lowvram = False
    assert isinstance(model.transformer.blocks[0].self_attn.to_q, ops.manual_cast.Linear)
    assert owner.activate() is model
    patcher.assert_called_once_with(model, load_device=torch.device("cuda:0"), offload_device=torch.device("cpu"))
    mm.load_models_gpu.assert_called_once_with([patcher.return_value])
    owner.offload()
    mm.unload_model_and_clones.assert_called_once_with(patcher.return_value, all_devices=True)
    # Confirm converted eager layers and materialized weight norms still run on CPU.
    out = model(input_ids=torch.tensor([[4, 5, 1]]), attention_mask=torch.ones(1, 3).long(),
                duration=4, steps=4, seed=1)
    assert torch.isfinite(out.waveform).all()

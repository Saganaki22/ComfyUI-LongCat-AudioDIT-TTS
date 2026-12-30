"""Exercise both NAR samplers offline with real, tiny CPU modules."""

from contextlib import contextmanager
from unittest.mock import Mock

import pytest
import torch

from longcat_plugin.audiodit2 import LongCatAudioDiT2


def tiny_config(family="dmd"):
    return {
        "architecture": "nar",
        "family": family,
        "merged": True,
        "hparams": {
            "dit_dim": 32,
            "dit_heads": 4,
            "dit_depth": 2,
            "dit_ff_mult": 2,
            "dit_text_dim": 16,
            "dit_long_skip": True,
            "dit_long_skip_layer": 1,
            "hop_size": 1,
            "latent_hop": 4,
            "sampling_rate": 24000,
            "num_mels": 4,
            "max_wav_duration": 0.004,  # 24 latent frames, including the reference
            "dmdr": {"dmd_distill_steps": 2},
        },
        "synthesis": {
            "text_encoder": {
                "vocab_size": 64, "d_model": 16, "d_kv": 4,
                "d_ff": 32, "num_layers": 1, "num_heads": 4,
            },
            "vae": {
                "channels": 4, "c_mults": [1, 2], "strides": [2, 2],
                "downsampling_ratio": 4, "latent_dim": 4, "encoder_latent_dim": 8,
            },
        },
    }


def tokenizer(prompts, *, padding, return_tensors):
    assert len(prompts) == 1 and padding and return_tensors == "pt"
    return {
        "input_ids": torch.tensor([[3, 4, 8, 1]]),
        "attention_mask": torch.ones(1, 4, dtype=torch.long),
    }


@pytest.mark.parametrize(("family", "updates"), [("dmd", 2), ("pretrained", 15)])
@pytest.mark.parametrize("clone", [False, True])
def test_cpu_synthesis_is_seeded_and_isolated(family, updates, clone):
    model = LongCatAudioDiT2(tiny_config(family))
    params = dict(text="Hello.", tokenizer=tokenizer, target_seconds=0.002)
    if clone:
        params.update(prompt_audio=torch.linspace(-1, 1, 29), prompt_text="Hi.")
    rng = torch.get_rng_state()
    progress = []
    output = model.synthesize(**params, seed=42, callback=lambda i, n: progress.append((i, n)))
    repeat = model.synthesize(**params, seed=42)
    other = model.synthesize(**params, seed=43)
    assert torch.equal(rng, torch.get_rng_state())
    assert progress == [(i + 1, updates) for i in range(updates)]
    assert model.generator.sampling_steps == updates
    assert output.sample_rate == 24000
    assert output.waveform.device.type == "cpu" and output.waveform.dtype == torch.float32
    assert output.waveform.shape == (48,) and output.latent.shape == (1, 12, 4)
    assert torch.isfinite(output.waveform).all()
    assert torch.equal(output.waveform, repeat.waveform)
    assert not torch.equal(output.latent, other.latent)


@pytest.mark.parametrize("family,passes", [("pretrained", 30), ("dmd", 2)])
def test_only_transformer_is_replayed(family, passes):
    model = LongCatAudioDiT2(tiny_config(family))
    kwargs = dict(text="New line", tokenizer=tokenizer, target_seconds=0.002, seed=37,
                  prompt_audio=torch.linspace(-1, 1, 29), prompt_text="Hi.")
    expected = model.synthesize(**kwargs).waveform
    observed = Mock(wraps=model.generator.transformer)

    @contextmanager
    def session(module, device):
        assert module is model.generator.transformer and device.type == "cpu"
        yield observed

    model.generator.step_graph = Mock(session=session)
    progress = Mock()
    output = model.synthesize(**kwargs, callback=progress)
    assert torch.equal(output.waveform, expected)
    assert observed.call_count == passes
    assert all(len(call.args) == 7 for call in observed.call_args_list)
    assert progress.call_count == (2 if family == "dmd" else 15)


def test_prompt_and_generated_audio_share_duration_budget():
    model = LongCatAudioDiT2(tiny_config())
    assert model.synthesize("Hello", tokenizer=tokenizer).waveform.shape == (96,)
    ref = torch.linspace(-1, 1, 29)
    cloned = model.synthesize(
        "Hello", tokenizer=tokenizer, prompt_audio=ref, prompt_text="Hi.", target_seconds=1
    )
    # 29 reference samples round up to 8 frames. Only 16 output frames remain.
    assert cloned.waveform.shape == (64,)
    with pytest.raises(ValueError, match="duration"):
        model.synthesize(
            "Hello", tokenizer=tokenizer, prompt_audio=torch.ones(93), prompt_text="Hi."
        )


@pytest.mark.parametrize("params", [
    {"text": " "},
    {"text": "Hi", "prompt_text": "Hi"},
    {"text": "Hi", "prompt_audio": torch.ones(8)},
    {"text": "Hi", "prompt_audio": torch.ones(2, 8), "prompt_text": "Hi"},
    {"text": "Hi", "prompt_audio": torch.tensor([float("nan")]), "prompt_text": "Hi"},
    {"text": "Hi", "prompt_audio": torch.ones(8), "prompt_text": " "},
    {"text": "Hi", "target_seconds": -1},
    {"text": "Hi", "target_seconds": float("inf")},
])
def test_reject_invalid_synthesis_inputs(params):
    model = LongCatAudioDiT2(tiny_config())
    with pytest.raises(ValueError):
        model.synthesize(tokenizer=tokenizer, **params)


def test_meta_assignment_restores_shared_embedding_and_device():
    config = tiny_config()
    original = LongCatAudioDiT2(config)
    state = original.state_dict()
    del state["text_encoder.encoder.embed_tokens.weight"]
    with torch.device("meta"):
        loaded = LongCatAudioDiT2(config)
    missing, unexpected = loaded.load_state_dict(state, assign=True, strict=False)
    assert missing == ["text_encoder.encoder.embed_tokens.weight"] and not unexpected
    loaded.tie_weights()
    loaded.reset_buffers()
    assert loaded.text_encoder.encoder.embed_tokens.weight is loaded.text_encoder.shared.weight
    assert all(not p.is_meta for p in (*loaded.parameters(), *loaded.buffers()))
    loaded.device = torch.device("cpu")
    assert loaded.device == torch.device("cpu")
    assert torch.equal(
        loaded.synthesize("Hi", tokenizer=tokenizer).waveform,
        original.synthesize("Hi", tokenizer=tokenizer).waveform,
    )


@pytest.mark.parametrize("family", ["pretrained", "dmd"])
def test_real_comfy_cpu_patcher_reloads_without_changing_speech(family):
    from longcat_plugin.nodes import management

    mm = pytest.importorskip("comfy.model_management")
    mp = pytest.importorskip("comfy.model_patcher")
    ops = pytest.importorskip("comfy.ops")
    device = torch.device("cpu")
    assert mm.get_torch_device().type == "cpu"
    with torch.inference_mode():
        model = LongCatAudioDiT2(tiny_config(family))
        args = dict(text="Hello", tokenizer=tokenizer, target_seconds=0.002)
        expected = model.synthesize(**args).waveform
        management._castable_layers(model, ops.manual_cast)
        owner = management.ManagedModel(model, device)
        owner.patcher = mp.ModelPatcher(model, load_device=device, offload_device=device)
        for _ in range(2):
            assert owner.activate() is model
            torch.testing.assert_close(model.synthesize(**args).waveform, expected)
            owner.offload()


def test_comfy_mixed_linear_cpu_fallback():
    ops = pytest.importorskip("comfy.ops")
    if "int8_tensorwise" not in getattr(ops, "QUANT_ALGOS", {}):
        pytest.skip("This ComfyUI does not have tensorwise INT8 support")
    config = tiny_config()
    source = LongCatAudioDiT2(config)
    state = source.state_dict()
    # Quantize just one projection. Other block linears exercise the mixed
    # operation's normal float path, with a floating time embedding outside it.
    prefix = "generator.transformer.transformer_blocks.0.attn.to_q."
    weight = state[prefix + "weight"]
    scale = weight.abs().max() / 127
    packed = (weight / scale).round().clamp(-127, 127).to(torch.int8)
    state[prefix + "weight"] = packed
    state[prefix + "weight_scale"] = scale
    state[prefix + "comfy_quant"] = torch.tensor(
        list(b'{"format":"int8_tensorwise"}'), dtype=torch.uint8
    )
    operations = ops.mixed_precision_ops(compute_dtype=torch.float32, disabled=["int8_tensorwise"])
    with torch.device("meta"):
        model = LongCatAudioDiT2(config, operations=operations)
    model.load_state_dict(state, assign=True, strict=True)
    model.tie_weights()
    model.reset_buffers()
    transformer = model.generator.transformer
    assert next(transformer.parameters()).dtype == torch.float32
    assert sum(isinstance(m, operations.Linear) for m in transformer.modules()) == 20
    assert transformer.transformer_blocks[0].attn.to_q.quant_format == "int8_tensorwise"
    with torch.no_grad():
        source.generator.transformer.transformer_blocks[0].attn.to_q.weight.copy_(packed.float() * scale)
    actual = model.synthesize("Hi", tokenizer=tokenizer, device="cpu")
    expected = source.synthesize("Hi", tokenizer=tokenizer)
    torch.testing.assert_close(actual.waveform, expected.waveform)

"""CPU-only tests for the v1 node boundaries. No checkpoints are downloaded."""

import math
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

from longcat_plugin.nodes import common, loader, model_cache
from longcat_plugin.nodes import multi_speaker_node as multi
from longcat_plugin.nodes.tts_node import LongCatTTS
from longcat_plugin.nodes.voice_clone_node import LongCatVoiceCloneTTS


NAME = "LongCat-AudioDiT-1B"
LABEL = NAME + " (auto download)"
OPTIONS = dict(
    model_path=LABEL, steps=4, guidance_strength=4.0, guidance_method="cfg",
    device="cpu", dtype="auto", attention="auto", seed=5, keep_model_loaded=False,
)


def audio():
    return {"waveform": torch.ones(1, 1, 2400), "sample_rate": 24000}


@pytest.fixture
def backend(monkeypatch):
    model_cache.unload_model()
    config = SimpleNamespace(sampling_rate=24000, latent_hop=2048, max_wav_duration=60)
    model = Mock(config=config, device="cpu")
    model.return_value = SimpleNamespace(waveform=torch.ones(1, 5))
    tokens = torch.ones(1, 3, dtype=torch.long)
    tokenizer = Mock(return_value=SimpleNamespace(input_ids=tokens, attention_mask=tokens))
    load = Mock(return_value=(model, tokenizer))
    monkeypatch.setattr(loader, "load_model", load)
    monkeypatch.setattr(loader, "get_model_names", lambda: [NAME])
    monkeypatch.setattr(common, "ProgressBar", None)
    monkeypatch.setattr(common, "throw_exception_if_processing_interrupted", None)
    yield SimpleNamespace(load=load, model=model, tokenizer=tokenizer)
    model_cache.unload_model()


@pytest.mark.parametrize("node", [LongCatTTS, LongCatVoiceCloneTTS, multi.LongCatMultiSpeakerTTS])
def test_legacy_model_ids_and_random_seed(backend, node):
    if node is multi.LongCatMultiSpeakerTTS and multi._V3:
        validate, fingerprint = node.validate_inputs, node.fingerprint_inputs
    else:
        validate, fingerprint = node.VALIDATE_INPUTS, node.IS_CHANGED
    assert validate(model_path=NAME) is True
    assert validate(model_path=LABEL) is True
    assert validate(model_path="../other") is not True
    assert math.isnan(fingerprint(seed=0))
    assert fingerprint(seed=18) == fingerprint(seed=18)


def test_short_text_and_seed(backend, monkeypatch):
    monkeypatch.setattr(common.secrets, "randbelow", lambda n: 41)
    (out,) = LongCatTTS().generate(text="A", **{**OPTIONS, "seed": 0})
    assert out["waveform"].shape == (1, 1, 5)
    assert out["sample_rate"] == 24000
    assert backend.model.call_args.kwargs["duration"] == 1
    assert backend.model.call_args.kwargs["seed"] == 42
    assert backend.model.call_args.kwargs["prompt_audio"] is None


def test_v1_reports_euler_updates_and_keeps_terminal_line(backend, monkeypatch, capsys):
    monkeypatch.setattr(common, "comfy_utils", SimpleNamespace(PROGRESS_BAR_ENABLED=True))
    bar = Mock()
    monkeypatch.setattr(common, "ProgressBar", lambda total: bar)

    def sample(**kwargs):
        count = kwargs["steps"] - 1
        for i in range(count):
            kwargs["callback"](i + 1, count)
        return SimpleNamespace(waveform=torch.ones(1, 5))

    backend.model.side_effect = sample
    LongCatTTS().generate(text="Unprinted text", **OPTIONS)
    output = capsys.readouterr().err
    assert output.endswith("\n") and "Unprinted text" not in output
    assert "LongCat AudioDiT" in output and "3/3" in output.splitlines()[-1]
    assert bar.update_absolute.call_args_list == [call(i, 3) for i in range(1, 4)]


def test_reference_normalization_and_duration(backend):
    wav = torch.tensor([[[-0.8, 0.2, 0.1], [-0.6, 0.5, 0.1]]], requires_grad=True)
    ref = {"waveform": wav, "sample_rate": 24000}
    LongCatVoiceCloneTTS().generate(text="a", prompt_audio=ref, prompt_text="hello", **OPTIONS)
    inputs = backend.model.call_args.kwargs
    prompt = inputs["prompt_audio"]
    assert not prompt.requires_grad
    assert prompt.shape == (1, 1, 3)
    assert prompt.min().item() == pytest.approx(-(10 ** (-6 / 20)))
    assert prompt[0, 0, 1].item() == pytest.approx(10 ** (-6 / 20) / 2)
    assert inputs["duration"] == 2
    backend.model.vae.encode.assert_not_called()
    assert backend.tokenizer.call_args.args[0] == ["hello a"]


@pytest.mark.parametrize("rate", [16000, 22050, 44100, 48000])
def test_resample_reference_to_model_rate(rate):
    wav = torch.linspace(-1, 1, rate).reshape(1, 1, rate)
    ref = common.Reference.from_audio({"waveform": wav, "sample_rate": rate})
    result = ref.prepare(24000)
    assert result.shape == (1, 1, 24000)
    assert torch.isfinite(result).all()
    assert result.abs().max().item() == pytest.approx(10 ** (-6 / 20))


def test_prompt_frame_budget(backend):
    config = backend.model.config
    limit = int(config.max_wav_duration * config.sampling_rate // config.latent_hop)
    assert common.duration_frames(config, "a", 2049) == 3
    assert common.duration_frames(config, "a" * 2000, 24000) == limit
    with pytest.raises(ValueError, match="shorter"):
        common.duration_frames(config, "hi", (limit - 1) * config.latent_hop + 1)


@pytest.mark.parametrize("bad", [torch.empty(1, 1, 0), torch.zeros(1, 1, 3), torch.full((1, 1, 1), float("nan"))])
def test_invalid_reference_before_loading(backend, bad):
    with pytest.raises(ValueError, match="Reference"):
        LongCatVoiceCloneTTS().generate(
            text="a", prompt_audio={"waveform": bad, "sample_rate": 24000}, prompt_text="", **OPTIONS
        )
    backend.load.assert_not_called()


def dialogue(text, speakers):
    node = multi.LongCatMultiSpeakerTTS
    opts = dict(text=text, pause_after_speaker=0.1, **OPTIONS)
    if multi._V3:
        out = node.execute(**opts, num_speakers={"num_speakers": "2", **speakers})
        return out.result[0]
    return node().generate(**opts, num_speakers=2, **speakers)[0]


@pytest.mark.parametrize("text", ["no tag", "[speaker_1]: hello", "[speaker_3]: hi", "[speaker_0]: hi"])
def test_invalid_dialogue_or_missing_clips_before_loading(backend, text):
    with pytest.raises(ValueError):
        dialogue(text, {})
    backend.load.assert_not_called()


def test_dialogue_silence_and_seed_offsets(backend):
    out = dialogue(
        "[speaker_1]: hello\nthere\n[speaker_2]: hey",
        {"speaker_1_audio": audio(), "speaker_2_audio": audio()},
    )
    assert out["waveform"].shape == (1, 1, 2410)
    assert out["waveform"][..., 5:-5].count_nonzero() == 0
    assert [item.kwargs["seed"] for item in backend.model.call_args_list] == [5, 6]
    assert backend.tokenizer.call_args_list[0].args[0] == ["hello there"]
    backend.model.vae.encode.assert_not_called()


def test_cache_offloads_and_resumes_canonical_key(backend, monkeypatch):
    monkeypatch.setattr(model_cache, "ManagedModel", lambda m, d: SimpleNamespace(
        activate=lambda: m.to(d), offload=lambda: m.to("cpu")))
    # Simulate device transitions with a mock, never allocate a GPU tensor.
    monkeypatch.setattr(loader, "resolve_device", lambda device: ("cuda", torch.bfloat16))
    backend.model._vbar_active = True
    with model_cache.use_model(LABEL, "auto", "auto", "auto", True):
        pass
    with model_cache.use_model(NAME, "cuda", "auto", "auto", False):
        pass
    backend.load.assert_called_once_with(NAME, "cuda", "bf16", "auto")
    assert backend.model.to.call_args_list == [call("cuda"), call("cpu"), call("cuda"), call("cpu")]
    assert model_cache._cached is None


def test_clone_auto_precision_on_fp16_device(monkeypatch):
    monkeypatch.setattr(loader, "resolve_device", lambda device: ("mps", torch.float16))
    assert model_cache.get_cache_key(NAME, "auto", "auto", "auto", clone=True)[2] == "fp32"
    assert model_cache.get_cache_key(NAME, "auto", "auto", "auto")[2] == "fp16"


def test_tokenization_failure_discards_model(backend):
    backend.tokenizer.side_effect = ValueError("failed tokenizer")
    with pytest.raises(ValueError, match="failed tokenizer"):
        LongCatTTS().generate(text="hello", **{**OPTIONS, "keep_model_loaded": True})
    assert model_cache._cached is None


def test_failed_resume_does_not_run_model_or_keep_cache(backend, monkeypatch):
    monkeypatch.setattr(model_cache, "ManagedModel", lambda m, d: SimpleNamespace(
        activate=lambda: m.to(d), offload=lambda: m.to("cpu")))
    monkeypatch.setattr(loader, "resolve_device", lambda device: ("cuda", torch.bfloat16))
    with model_cache.use_model(NAME, "auto", "auto", "auto", True):
        pass
    backend.model.to.side_effect = [RuntimeError("unable to resume"), None]
    with pytest.raises(RuntimeError, match="unable to resume"):
        with model_cache.use_model(NAME, "auto", "auto", "auto", True):
            pytest.fail("resumed a partially loaded model")
    assert model_cache._cached is None
    assert backend.model.to.call_args == call("cpu")

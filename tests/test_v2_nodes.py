"""Offline, CPU-only tests of the NAR UI and its synthesis contract."""

import math
import re
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

from longcat_plugin.nodes import common, v2_loader
from longcat_plugin.nodes import v2_nodes as ui


def reference(samples=2400):
    return {"waveform": torch.full((1, 2, samples), 0.25), "sample_rate": 24000}


@pytest.fixture
def backend(monkeypatch):
    def synthesize(text, *, tokenizer, prompt_audio, prompt_text, seed, target_seconds, callback, device):
        callback(1, 2)
        callback(2, 2)
        return SimpleNamespace(waveform=torch.ones(5), sample_rate=24000)

    bundle = SimpleNamespace(tokenizer=object(), device=torch.device("cpu"))
    model = SimpleNamespace(synthesize=Mock(side_effect=synthesize),
                            generator=SimpleNamespace(distilled=True, sampling_steps=2))
    activate = Mock(return_value=model)
    load = Mock(return_value=bundle)
    monkeypatch.setattr(v2_loader, "activate", activate)
    monkeypatch.setattr(v2_loader, "load_model", load)
    monkeypatch.setattr(v2_loader, "device_choices", lambda: ["auto", "cpu"])
    monkeypatch.setattr(v2_loader, "model_names", lambda: ["test-model"])
    bar = Mock()
    monkeypatch.setattr(common, "ProgressBar", lambda total: bar)
    monkeypatch.setattr(common, "throw_exception_if_processing_interrupted", None)
    return SimpleNamespace(bundle=bundle, load=load, activate=activate, synth=model.synthesize, bar=bar)


def test_loader_offline_defaults(backend):
    inputs = ui.LongCatAudioDiT2Loader.INPUT_TYPES()["required"]
    assert inputs["model"][0] == ["test-model"]
    assert inputs["device"][0] == ["auto", "cpu"]
    assert inputs["precision"][0] == ["auto", "bf16", "fp32"]
    assert inputs["download_if_missing"][1]["default"] is False
    assert ui.LongCatAudioDiT2Loader.INPUT_TYPES()["optional"]["cuda_graphs"][1]["default"] is False
    assert ui.LongCatAudioDiT2Loader.RETURN_TYPES == ui.LongCatAudioDiT2TTS.INPUT_TYPES()["required"]["model"]
    assert ui.LongCatAudioDiT2Loader().load("test-model", "cpu", "fp32") == (backend.bundle,)
    backend.load.assert_called_once_with("test-model", "cpu", "fp32", False, False)


def test_loader_graphs_do_not_change_download_setting(backend):
    ui.LongCatAudioDiT2Loader().load("test-model", "cuda:0", "auto", False, cuda_graphs=True)
    backend.load.assert_called_once_with("test-model", "cuda:0", "auto", False, True)


def test_text_only_auto_duration(backend):
    node = ui.LongCatAudioDiT2TTS()
    (out,) = node.generate(backend.bundle, "Hello", 38)
    backend.activate.assert_called_once_with(backend.bundle)
    kwargs = backend.synth.call_args.kwargs
    assert kwargs["tokenizer"] is backend.bundle.tokenizer
    assert kwargs["device"] == torch.device("cpu")
    assert kwargs["seed"] == 38 and kwargs["target_seconds"] is None
    assert kwargs["prompt_audio"] is None and kwargs["prompt_text"] is None
    assert out["sample_rate"] == 24000
    assert out["waveform"].shape == (1, 1, 5)
    assert math.isnan(node.IS_CHANGED(seed=0))
    assert node.IS_CHANGED(seed=42) == 42


@pytest.mark.parametrize("text,transcript,expected", [
    ("World", "Hello", "hello "), ("World", "Hello.", "hello."), ("世界", "你好", "你好"),
])
def test_clone_separator_and_duration(backend, text, transcript, expected):
    ui.LongCatAudioDiT2TTS().generate(backend.bundle, text, 12, 3.5, reference(), transcript)
    kwargs = backend.synth.call_args.kwargs
    assert kwargs["prompt_audio"].shape == (2400,)
    assert kwargs["prompt_text"] == expected
    assert kwargs["target_seconds"] == 3.5


@pytest.mark.parametrize("audio,transcript,seconds", [
    (None, "hello", 0), (reference(), "", 0), (reference(), " ", 0),
    (reference(), "hi", 60), (None, "", -1), (None, "", float("nan")),
])
def test_bad_pair_or_duration_never_activates(backend, audio, transcript, seconds):
    with pytest.raises(ValueError):
        ui.LongCatAudioDiT2TTS().generate(backend.bundle, "speech", 4, seconds, audio, transcript)
    backend.activate.assert_not_called()


def test_long_dialogue_validates_every_turn_before_loading(backend):
    with pytest.raises(ValueError, match="Turn 2"):
        dialogue(backend.bundle, "[speaker_1]: Hello\n[speaker_2]: " + "long " * 200)
    backend.activate.assert_not_called()
    backend.synth.assert_not_called()


def dialogue(bundle, text=ui.DIALOGUE, second_transcript="two"):
    node = ui.LongCatAudioDiT2MultiSpeaker
    refs = {
        "speaker_1_audio": reference(), "speaker_1_ref_text": "one",
        "speaker_2_audio": reference(), "speaker_2_ref_text": second_transcript,
    }
    if hasattr(node, "define_schema"):
        node.VALIDATE_CLASS()
        schema = node.INPUT_TYPES()["required"]
        assert schema["model"][0] == ui.MODEL_TYPE
        assert len(schema["num_speakers"][1]["options"]) == 9
        return node.execute(bundle, text, 3, 0.1, {"num_speakers": "2", **refs}).result[0]
    return node().generate(bundle, text, 3, 0.1, 2, **refs)[0]


def test_dialogue_pauses_progress_and_seeds(backend):
    out = dialogue(backend.bundle)
    backend.activate.assert_called_once_with(backend.bundle)
    assert out["waveform"].shape == (1, 1, 2410)
    assert out["waveform"][..., 5:-5].count_nonzero() == 0
    assert [item.kwargs["seed"] for item in backend.synth.call_args_list] == [3, 4]
    assert [item.kwargs["prompt_text"] for item in backend.synth.call_args_list] == ["one ", "two "]
    assert backend.bar.update_absolute.call_args_list == [call(i, 4) for i in range(1, 5)]


def test_dialogue_preflight(backend):
    with pytest.raises(ValueError, match="Speaker 2"):
        dialogue(backend.bundle, second_transcript="")
    with pytest.raises(ValueError, match="Speaker 3"):
        dialogue(backend.bundle, text="[speaker_3]: hi")
    backend.activate.assert_not_called()


def test_terminal_progress_persists_and_follows_comfy_setting(backend, monkeypatch, capsys):
    settings = SimpleNamespace(PROGRESS_BAR_ENABLED=True)
    monkeypatch.setattr(common, "comfy_utils", settings)
    dialogue(backend.bundle)
    text = capsys.readouterr().err
    assert text.endswith("\n") and text.count("100%") == 1
    assert all(f"{i}/4" in text for i in range(1, 5))
    assert re.search(r"LongCat AudioDiT2 DMDR.*4/4 \[\d+\.\d{3}s<.*step", text.splitlines()[-1])
    assert "rain" not in text
    settings.PROGRESS_BAR_ENABLED = False
    ui.LongCatAudioDiT2TTS().generate(backend.bundle, "Hello", 42)
    assert capsys.readouterr().err == ""
    backend.bar.update_absolute.assert_called_with(2, 2)


def test_failed_decode_never_prints_success(backend, monkeypatch, capsys):
    monkeypatch.setattr(common, "comfy_utils", SimpleNamespace(PROGRESS_BAR_ENABLED=True))

    def fail(text, callback, **kwargs):
        callback(1, 2)
        callback(2, 2)
        raise RuntimeError("decode failed")

    backend.synth.side_effect = fail
    with pytest.raises(RuntimeError, match="decode failed"):
        ui.LongCatAudioDiT2TTS().generate(backend.bundle, "Hello", 42)
    text = capsys.readouterr().err
    assert text.endswith("\n") and "1/2" in text and "100%" not in text


def test_cancel_during_sampling_propagates(backend, monkeypatch, capsys):
    class Cancelled(BaseException):
        pass

    def interrupt():
        if backend.bar.update_absolute.called:
            raise Cancelled()

    monkeypatch.setattr(common, "throw_exception_if_processing_interrupted", interrupt)
    monkeypatch.setattr(common, "comfy_utils", SimpleNamespace(PROGRESS_BAR_ENABLED=True))
    with pytest.raises(Cancelled):
        dialogue(backend.bundle)
    assert backend.synth.call_count == 1
    text = capsys.readouterr().err
    assert text.endswith("\n") and "1/4" in text and "100%" not in text

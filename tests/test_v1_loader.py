import json
from pathlib import Path
import sys
from types import SimpleNamespace

import huggingface_hub
import pytest
import torch
from safetensors.torch import save_file

from longcat_plugin.nodes import loader


@pytest.fixture
def model_root(monkeypatch, tmp_path):
    monkeypatch.setattr(loader, "_get_models_base", lambda: tmp_path)
    monkeypatch.setattr(loader, "_model_roots", lambda: [tmp_path])
    return tmp_path


def checkpoint(folder):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text('{"model_type":"audiodit"}')
    save_file({"weight": torch.ones(1)}, folder / "model.safetensors")


def test_catalog_recovers_partial_download_without_renaming(model_root, monkeypatch):
    name = loader.HF_DEFAULT_MODEL_NAME
    folder = model_root / name
    (folder / ".cache").mkdir(parents=True)
    (folder / "config.json").write_text("{}")
    assert not loader._is_model_downloaded(name)
    (folder / "model.safetensors").write_bytes(b"truncated")
    assert not loader._is_model_downloaded(name)
    choices = loader.get_model_names()
    assert choices[0] == "LongCat-AudioDiT-3.5B-bf16"
    calls = []

    def download(repo_id, local_dir, allow_patterns):
        assert repo_id == loader.HF_MODELS[name]["repo_id"]
        assert "model.safetensors" in allow_patterns
        calls.append(repo_id)
        checkpoint(Path(local_dir))

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    assert loader.resolve_model_path(name + " (auto download)") == folder
    assert loader.resolve_model_path(name) == folder
    assert len(calls) == 1
    assert name in choices and choices == loader.get_model_names()


def test_extra_paths_skip_incomplete_and_other_models(tmp_path, monkeypatch):
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    (first / "custom").mkdir()
    checkpoint(second / "custom")
    checkpoint(second / "foreign")
    (second / "foreign" / "config.json").write_text('{"model_type":"other"}')
    monkeypatch.setitem(sys.modules, "folder_paths", SimpleNamespace(
        get_folder_paths=lambda name: [str(first), str(second)], models_dir=tmp_path))
    assert loader.get_model_names() == [*loader.HF_MODELS, "custom"]
    assert loader.resolve_model_path("custom") == second / "custom"
    with pytest.raises(ValueError):
        loader.resolve_model_path("../outside")


def test_bundled_tokenizer_works_offline_with_incomplete_cache(model_root, monkeypatch):
    from transformers import AutoTokenizer

    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kw: pytest.fail("unexpected download"))
    folder = loader._get_tokenizer_path()
    folder.mkdir()
    (folder / "tokenizer_config.json").write_text("{}")
    source = loader._ensure_tokenizer_downloaded(loader.HF_TOKENIZER_ID)
    assert source == Path(loader.__file__).resolve().parents[1] / "assets" / "umt5-base"
    tokenizer = AutoTokenizer.from_pretrained(str(source), local_files_only=True)
    assert tokenizer("Hello 世界", add_special_tokens=False)["input_ids"]
    with pytest.raises(ValueError, match="custom checkpoint"):
        loader._ensure_tokenizer_downloaded("custom/tokenizer")


def test_checkpoint_tokenizer_takes_precedence(model_root, monkeypatch):
    from transformers import AutoTokenizer

    folder = model_root / "custom"
    checkpoint(folder)
    (folder / "tokenizer_config.json").write_text("{}")
    (folder / "spiece.model").write_bytes(b"local test vocabulary")
    model = torch.nn.Module()
    model.config = SimpleNamespace(text_encoder_model="custom/tokenizer")
    monkeypatch.setattr(loader, "_load_model_direct", lambda *args, **kwargs: model)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda path, **kwargs: Path(path))
    _, tokenizer_path = loader.load_model("custom", "cpu", "auto", "auto")
    assert tokenizer_path == folder


def test_tokenizer_requires_vocabulary_and_then_loads_offline(model_root, monkeypatch):
    # Legacy installs without bundled assets can still repair a partial cache.
    monkeypatch.setattr(loader, "_BUNDLED_TOKENIZER", model_root / "missing")
    folder = loader._get_tokenizer_path()
    folder.mkdir()
    (folder / "tokenizer_config.json").write_text("{}")
    calls = []

    def download(repo_id, local_dir, allow_patterns):
        assert "tokenizer.json" in allow_patterns and "model.safetensors" not in allow_patterns
        calls.append(repo_id)
        (Path(local_dir) / "tokenizer.json").write_text("{}")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    for _ in range(2):
        assert loader._ensure_tokenizer_downloaded(loader.HF_TOKENIZER_ID) == folder
    assert calls == [loader.HF_TOKENIZER_ID]


def test_fp8_sidecar_required_and_exact(model_root):
    folder = model_root / "LongCat-AudioDiT-3.5B-fp8"
    checkpoint(folder)
    assert not loader._is_model_downloaded(folder.name)
    state = {"embedding": torch.ones((2, 2)).to(torch.float8_e4m3fn)}
    with pytest.raises(FileNotFoundError, match="fp8_scales"):
        loader._fp8_scales(folder, state)
    for bad in ({}, {"wrong": 1}, {"embedding": 1, "extra": 2},
                {"embedding": 0}, {"embedding": float("nan")}, {"embedding": True}):
        (folder / "fp8_scales.json").write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            loader._fp8_scales(folder, state)


def test_fp8_strict_loading_preserves_shared_embedding_and_fp32(tmp_path):
    class Tiny(torch.nn.Module):
        config_class = SimpleNamespace(from_pretrained=lambda *a, **k: None)

        def __init__(self, config):
            super().__init__()
            self.transformer = torch.nn.Linear(2, 2, bias=False)
            self.text_encoder = torch.nn.Module()
            self.text_encoder.shared = torch.nn.Embedding(3, 2)
            self.text_encoder.encoder = torch.nn.Module()
            self.text_encoder.encoder.embed_tokens = torch.nn.Embedding(3, 2)
            self.text_encoder.encoder.embed_tokens.weight = self.text_encoder.shared.weight
            assert self.transformer.weight.is_meta

    key = "text_encoder.encoder.embed_tokens.weight"
    matrix = torch.full((2, 2), 1.0001)
    state = {key: torch.arange(6).reshape(3, 2).to(torch.float8_e4m3fn),
             "transformer.weight": matrix}
    save_file(state, tmp_path / "model.safetensors")
    (tmp_path / "fp8_scales.json").write_text(json.dumps({key: 0.25}))
    model = loader._load_model_direct(tmp_path, Tiny, torch.float32, auxiliary_dtype=torch.bfloat16)
    embedding = model.text_encoder.shared.weight
    assert embedding is model.text_encoder.encoder.embed_tokens.weight
    assert embedding.dtype == torch.bfloat16
    assert torch.equal(embedding.float(), state[key].float() * 0.25)
    assert torch.equal(model.transformer.weight, matrix)
    save_file({key: state[key]}, tmp_path / "model.safetensors")
    with pytest.raises(RuntimeError, match="transformer.weight"):
        loader._load_model_direct(tmp_path, Tiny, torch.float32)


def test_cpu_policy_does_not_query_cuda(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["comfy", "--cpu"])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("probed CUDA under --cpu"))
    assert loader.resolve_device("auto") == loader.resolve_device("cuda") == ("cpu", torch.float32)
    assert loader.resolve_precision("fp16", "cpu") == torch.float32


@pytest.mark.parametrize("attention", ["flash_attention", "sage_attention"])
def test_fast_attention_only_for_unmasked_inputs(monkeypatch, attention):
    from longcat_plugin.audiodit.modeling_audiodit import AudioDiTCrossAttention, AudioDiTSelfAttention

    calls = []

    def fake(q, k, v, **kwargs):
        calls.append(q.shape)
        return q

    monkeypatch.setitem(sys.modules, "sageattention", SimpleNamespace(sageattn=fake))
    monkeypatch.setitem(sys.modules, "flash_attn", SimpleNamespace(flash_attn_func=fake))
    self_attn = AudioDiTSelfAttention(8, heads=2, dim_head=4)
    cross = AudioDiTCrossAttention(8, 8, heads=2, dim_head=4)
    model = torch.nn.ModuleList([self_attn, cross]).bfloat16()
    x = torch.randn(1, 3, 8, dtype=torch.bfloat16)
    cond = torch.randn(1, 4, 8, dtype=torch.bfloat16)
    padding = torch.tensor([[True, True, False, False]])
    expected = cross(x, cond, cond_mask=padding)
    loader.patch_attention(model, attention, "cuda")  # Stub kernels, CPU-only tensors.
    self_attn(x)
    cross(x, cond)
    assert calls == [(1, 3, 2, 4) if attention == "flash_attention" else (1, 2, 3, 4)] * 2
    torch.testing.assert_close(cross(x, cond, cond_mask=padding), expected)
    self_attn(x, mask=padding[:, :3])
    assert len(calls) == 2

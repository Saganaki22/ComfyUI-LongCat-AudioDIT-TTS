"""Offline NAR loader tests. No network requests, GPU or full checkpoints."""
import json
from pathlib import Path
from unittest.mock import Mock
import huggingface_hub
import pytest
import torch
from safetensors.torch import save_file

from longcat_plugin.nodes import v2_loader as loader
from longcat_plugin.tools import convert_nar


def _write(path, name):
    variant, precision = loader.MODELS[name]
    path.parent.mkdir(exist_ok=True, parents=True)
    save_file({"x": torch.ones(1)}, path, metadata={
        "architecture": "nar", "family": loader.FAMILIES[variant], "precision": precision})
    return path


def test_catalog_is_stable_and_offline(tmp_path, monkeypatch):
    roots = [tmp_path / "first", tmp_path / "second"]
    monkeypatch.setattr(loader, "_roots", lambda: roots)
    download = Mock(side_effect=AssertionError("unexpected network"))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    names = loader.model_names()
    assert len(names) == 4
    assert names[0].endswith("-NFT-bf16")
    assert all(name.endswith(("-bf16", "-int8-convrot")) for name in names)
    for name in names:
        folder = roots[1] / name
        with pytest.raises(FileNotFoundError, match="download_if_missing"):
            loader.resolve_model(name, False)
        legacy = _write(folder / "model.safetensors", name)
        assert loader.resolve_model(name, True) == legacy
        (folder / ".incomplete").touch()
        with pytest.raises(FileNotFoundError):
            loader.resolve_model(name, True)
        flat = _write(roots[1] / (name + ".safetensors"), name)
        assert loader.resolve_model(name, False) == flat
        assert loader.resolve_model(name, True) == flat
    assert names == loader.model_names()
    with pytest.raises(ValueError):
        loader.resolve_model("../unknown", True)
    download.assert_not_called()


@pytest.mark.parametrize("choice", loader.model_names())
def test_missing_download_is_scoped_to_selected_variant(tmp_path, monkeypatch, choice):
    monkeypatch.setattr(loader, "_roots", lambda: [tmp_path])
    download = Mock(side_effect=lambda **kw: _write(Path(kw["local_dir"]) / kw["filename"], choice))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    expected = tmp_path / (choice + ".safetensors")
    assert loader.resolve_model(choice, True) == expected
    assert loader.resolve_model(choice, True) == expected
    download.assert_called_once_with(repo_id=loader.REPO, filename=expected.name, local_dir=str(tmp_path))
    assert list(tmp_path.iterdir()) == [expected]


def test_invalid_or_incomplete_file_will_not_be_overwritten(tmp_path, monkeypatch):
    monkeypatch.setattr(loader, "_roots", lambda: [tmp_path])
    download = Mock(side_effect=AssertionError("unexpected network"))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    name, *other = loader.model_names()
    path = tmp_path / (name + ".safetensors")
    for swapped in other:
        _write(path, swapped)
        with pytest.raises(ValueError, match="does not match"):
            loader.resolve_model(name, True)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="truncated"):
        loader.resolve_model(name, True)
    path.with_suffix(".safetensors.incomplete").touch()
    with pytest.raises(FileNotFoundError, match="incomplete"):
        loader.resolve_model(name, True)
    download.assert_not_called()


def test_preflight_int8_support_before_downloading(monkeypatch):
    pytest.importorskip("comfy.ops")
    monkeypatch.setattr(loader, "_operations", Mock(side_effect=RuntimeError("unsupported INT8")))
    resolve = Mock()
    monkeypatch.setattr(loader, "resolve_model", resolve)
    with pytest.raises(RuntimeError, match="unsupported INT8"):
        loader.load_model(loader.model_names()[1], "cpu", "auto", True)
    resolve.assert_not_called()


@pytest.mark.parametrize("disabled", [False, True])
def test_int8_convrot_follows_comfy_device_policy(monkeypatch, disabled):
    ops = pytest.importorskip("comfy.ops")
    layout = pytest.importorskip("comfy_kitchen.tensor").TensorWiseINT8Layout
    if "int8_tensorwise" not in getattr(ops, "QUANT_ALGOS", {}) or not hasattr(layout.Params, "convrot"):
        pytest.skip("This ComfyUI build does not support INT8 ConvRot")
    # Exercise both policy decisions with real ComfyUI linears on the CPU.
    device = torch.device("cpu")
    policy = Mock(return_value={"int8_tensorwise"} if disabled else set())
    monkeypatch.setattr(ops, "get_disabled_quant_formats", policy)
    linear = loader._operations(device, torch.float32).Linear(256, 32, bias=False)
    policy.assert_called_once_with(device)
    weight = torch.randn(32, 256)
    codes, params = layout.quantize(weight, is_weight=True, per_channel=True, convrot=True,
                                    convrot_groupsize=256, stochastic_rounding=0)
    linear.load_state_dict({
        "weight": codes,
        "weight_scale": params.scale.float(),
        "comfy_quant": torch.tensor(list(convert_nar.MARKER), dtype=torch.uint8),
    }, assign=True)
    assert linear.weight._qdata.dtype == torch.int8
    assert linear.weight._params.convrot and linear.weight._params.convrot_groupsize == 256
    assert linear._full_precision_mm is disabled
    native = Mock(wraps=torch.ops.comfy_kitchen.int8_linear)
    monkeypatch.setattr(torch.ops.comfy_kitchen, "int8_linear", native)
    x = torch.randn(1, 14, 256)
    with torch.inference_mode():
        result = linear(x)
    assert result.shape == (1, 14, 32) and torch.isfinite(result).all()
    if disabled:
        native.assert_not_called()
    else:
        native.assert_called_once()
        assert native.call_args.args[1].dtype == torch.int8
        assert native.call_args.args[5:7] == (True, 256)


@pytest.mark.parametrize("variant,family", [("nft", "pretrained"), ("dmdr", "dmd")])
def test_reject_swapped_schedules(tmp_path, monkeypatch, variant, family):
    config = loader._config(variant)
    assert config["family"] == family
    (tmp_path / "audiodit2").mkdir()
    swapped = "dmdr" if variant == "nft" else "nft"
    (tmp_path / "audiodit2" / (swapped + ".json")).write_text(json.dumps(config))
    monkeypatch.setattr(loader, "ASSETS", tmp_path)
    with pytest.raises(ValueError):
        loader._config(swapped)


@pytest.mark.parametrize("variant", ["dmdr", "nft"])
def test_runtime_projection_shapes_match_converter(variant):
    from longcat_plugin.audiodit2 import LongCatAudioDiT2

    class Operations:
        class Linear(torch.nn.Linear):
            pass

    with torch.device("meta"):
        model = LongCatAudioDiT2(loader._config(variant), Operations)
    targets = loader._projection_shapes(model, Operations)
    assert len(targets) == 320
    assert targets == convert_nar._projections()
    assert loader._projection_shapes(model, None) == {}


def test_requires_exact_layer_metadata():
    targets = {"proj.weight": (3, 256)}
    state = {"proj.weight": torch.ones(3, 256, dtype=torch.int8),
             "proj.weight_scale": torch.ones(3, 1),
             "proj.comfy_quant": torch.tensor(list(convert_nar.MARKER), dtype=torch.uint8)}
    loader._check_storage(state, targets)
    with pytest.raises(ValueError):
        loader._check_storage(state, {})
    state["proj.weight_scale"][0] = float("nan")
    with pytest.raises(ValueError, match="scale"):
        loader._check_storage(state, targets)
    del state["proj.comfy_quant"]
    with pytest.raises(ValueError):
        loader._check_storage(state, targets)

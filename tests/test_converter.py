"""CPU-only, synthetic sharded inputs for the standalone NAR converter."""

import importlib.util
import json
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

path = Path(__file__).resolve().parents[1] / "tools" / "convert_nar.py"
spec = importlib.util.spec_from_file_location("convert_nar", path)
converter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(converter)


def test_official_projection_list():
    projections = converter._projections()
    assert len(projections) == 320
    assert sum(n * k for n, k in projections.values()) == 3_187_671_040
    assert all(k % 256 == 0 for n, k in projections.values())


@pytest.fixture
def source(tmp_path, monkeypatch):
    # One block with a 256-wide input still exercises true ConvRot groups.
    small = dict(dit_depth=1, dit_dim=256, dit_ff_mult=2, dit_heads=4)
    monkeypatch.setattr(converter, "NAR", small)
    folder = tmp_path / "dmdr"
    folder.mkdir()
    for name in converter.FILES:
        (folder / name).write_text("{}", encoding="utf-8")
    config = dict(model_type="longcat_audiodit", architecture="nar", merged=True,
                  family="dmd", hparams=small)
    (folder / "config.json").write_text(json.dumps(config))
    rng = torch.Generator(device="cpu").manual_seed(43)
    tensors = {k: torch.randn(shape, generator=rng) for k, shape in converter._projections().items()}
    tensors["text_encoder.shared.weight"] = torch.randn(11, 8, generator=rng)
    tensors["vae.decoder.weight"] = torch.randn(8, 3, generator=rng)
    tensors["generator.transformer.time_embed.time_mlp.0.weight"] = torch.randn(9, 8, generator=rng)
    tensors["generator.transformer.transformer_blocks.0.attn.to_q.bias"] = torch.randn(256, generator=rng)
    index = {"metadata": {"total_size": sum(t.nbytes for t in tensors.values())}, "weight_map": {}}
    for i in range(2):
        name = f"model-{i + 1:05d}-of-00002.safetensors"
        shard = {k: tensors[k] for k in list(tensors)[i::2]}
        save_file(shard, folder / name)
        index["weight_map"].update(dict.fromkeys(shard, name))
    (folder / "model.safetensors.index.json").write_text(json.dumps(index))
    return folder, tensors


@pytest.mark.parametrize("precision", ["bf16", "int8-convrot"])
def test_streamed_bundle(source, tmp_path, precision):
    if precision == "int8-convrot":
        layout = pytest.importorskip("comfy_kitchen.tensor").TensorWiseINT8Layout
    folder, tensors = source
    bundle = converter.convert(folder, tmp_path / "converted", precision)
    assert {p.name for p in bundle.iterdir()} == {*converter.FILES, "model.safetensors"}
    for name in converter.FILES:
        assert (folder / name).read_bytes() == (bundle / name).read_bytes()
    with safe_open(bundle / "model.safetensors", framework="pt", device="cpu") as f:
        assert f.metadata()["precision"] == precision
        for key, weight in tensors.items():
            actual = f.get_tensor(key)
            if precision == "int8-convrot" and key in converter._projections():
                expected, params = layout.quantize(weight, per_channel=True, convrot=True, convrot_groupsize=256)
                assert actual.dtype == torch.int8 and torch.equal(actual, expected)
                scale = f.get_tensor(key + "_scale")
                assert scale.dtype == torch.float32 and torch.equal(scale, params.scale)
                marker = f.get_tensor(key.removesuffix("weight") + "comfy_quant")
                assert marker.dtype == torch.uint8
                assert json.loads(bytes(marker)) == {
                    "format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256,
                }
            else:
                dtype = torch.float16 if key.startswith("vae.") else torch.bfloat16
                assert actual.dtype == dtype and torch.equal(actual, weight.to(dtype))
    with pytest.raises(FileExistsError):
        converter.convert(folder, bundle, precision)


def test_refuse_unrelated_or_mismatched_shards(source, tmp_path):
    folder, _ = source
    index_file = folder / "model.safetensors.index.json"
    index = json.loads(index_file.read_text())
    first, last = next(iter(index["weight_map"])), next(reversed(index["weight_map"]))
    for name, error in (("../outside.safetensors", "Invalid shard name"),
                        (index["weight_map"][last], "Shard keys")):
        index["weight_map"][first] = name
        index_file.write_text(json.dumps(index))
        with pytest.raises(ValueError, match=error):
            converter.convert(folder, tmp_path / "converted", "bf16")
    (folder / "config.json").write_text('{"architecture":"ar"}')
    with pytest.raises(ValueError, match="NAR configuration"):
        converter.convert(folder, tmp_path / "converted", "bf16")


@pytest.mark.parametrize("flat", [True, False])
def test_interrupted_conversion_retries_only_the_same_job(source, tmp_path, monkeypatch, flat):
    folder, _ = source
    bundle = tmp_path / ("converted.safetensors" if flat else "converted")
    marker = tmp_path / "converted.safetensors.incomplete" if flat else bundle / ".incomplete"
    final = bundle if flat else bundle / "model.safetensors"

    def interrupt(*args):
        raise OSError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(converter, "_write_weight", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            converter.convert(folder, bundle, "bf16")
    assert marker.is_file()
    assert not final.exists()
    with pytest.raises(FileExistsError):
        converter.convert(folder, bundle, "int8-convrot")
    converter.convert(folder, bundle, "bf16")
    assert not marker.exists()
    assert final.is_file()


@pytest.mark.parametrize("precision", ["bf16", "int8-convrot"])
def test_flat_checkpoint_matches_bundle_and_preserves_neighbors(source, tmp_path, precision):
    if precision == "int8-convrot":
        pytest.importorskip("comfy_kitchen.tensor")
    folder, _ = source
    reference = converter.convert(folder, tmp_path / "bundle", precision)
    shared = tmp_path / "models"
    shared.mkdir()
    occupied = ["config.json", ".incomplete", "other.safetensors", "model.safetensors.part"]
    for name in occupied:
        (shared / name).write_bytes(b"existing")
    for name in converter.FILES:
        if name != "config.json":
            (folder / name).unlink()  # Flat weights need no tokenizer sidecars.
    output = shared / "model.safetensors"
    assert converter.convert(folder, output, precision) == output
    assert output.read_bytes() == (reference / "model.safetensors").read_bytes()
    assert {p.name for p in shared.iterdir()} == {*occupied, output.name}
    with pytest.raises(FileExistsError):
        converter.convert(folder, shared / "other.safetensors", precision)
    for name in occupied:
        assert (shared / name).read_bytes() == b"existing"


def test_flat_publication_cannot_replace_another_writers_file(source, tmp_path, monkeypatch):
    folder, _ = source
    final = tmp_path / "models" / "existing.safetensors"
    install = converter._install

    def concurrent_write(partial, target):
        assert partial.is_file() and target == final and not target.exists()
        target.write_bytes(b"another writer")
        install(partial, target)

    monkeypatch.setattr(converter, "_install", concurrent_write)
    with pytest.raises(FileExistsError):
        converter.convert(folder, final, "bf16")
    assert list(final.parent.iterdir()) == [final]
    assert final.read_bytes() == b"another writer"

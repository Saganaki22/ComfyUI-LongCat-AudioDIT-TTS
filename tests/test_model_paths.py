"""Exercise both loaders against ComfyUI's actual extra_model_paths.yaml parser."""

from pathlib import Path

import huggingface_hub
import pytest
import torch
from safetensors.torch import save_file

from longcat_plugin.nodes import loader as v1, v2_loader as v2


extra_config = pytest.importorskip("utils.extra_config")
folder_paths = pytest.importorskip("folder_paths")

V1 = "LongCat-AudioDiT-1B"
V2 = "LongCat-AudioDiT2-NAR-3.5B-NFT-bf16"


@pytest.fixture
def paths(tmp_path, monkeypatch):
    # Replace the whole registry, since ComfyUI mutates nested lists in place.
    models = tmp_path / "Local Comfy" / "models"
    monkeypatch.setattr(folder_paths, "models_dir", str(models))
    monkeypatch.setattr(folder_paths, "folder_names_and_paths", {})
    for category in ("checkpoints", "diffusion_models"):
        folder_paths.add_model_folder_path(category, str(models / category))

    def unexpected_download(**kwargs):
        pytest.fail(f"Unexpected Hugging Face request: {kwargs}")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", unexpected_download)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", unexpected_download)
    return models


def load_yaml(tmp_path, text):
    path = tmp_path / "extra_model_paths.yaml"
    path.write_text(text, encoding="utf-8")
    extra_config.load_extra_path_config(str(path))


def register():
    v1._register_folder()
    v2.register_folder()


def write_v1(root, name=V1):
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text('{"model_type":"audiodit"}', encoding="utf-8")
    save_file({"x": torch.ones(1)}, folder / "model.safetensors")
    return folder


def write_v2(root, name=V2):
    root.mkdir(parents=True, exist_ok=True)
    variant, precision = v2.MODELS[name]
    file = root / (name + ".safetensors")
    save_file({"x": torch.ones(1)}, file, metadata={
        "architecture": "nar", "family": v2.FAMILIES[variant], "precision": precision,
    })
    return file


EXPLICIT = """archive:
  base_path: ./Shared weights
  audiodit: |
    backup one/v1
    backup two/v1
  audiodit2: |
    backup one/v2
    backup two/v2
preferred:
  is_default: true
  audiodit: ./Preferred drive/voices 1
  audiodit2: ./Preferred drive/voices 2
"""


@pytest.mark.parametrize("yaml_first", [True, False])
def test_explicit_roots_preserve_comfy_order_and_find_later_copies(tmp_path, paths, yaml_first):
    if not yaml_first:
        register()
    load_yaml(tmp_path, EXPLICIT)
    register()
    for category, roots, version in (
        ("audiodit", v1._model_roots(), 1),
        ("audiodit2", v2._roots(), 2),
    ):
        registered = [Path(path) for path in folder_paths.get_folder_paths(category)]
        assert registered[0] == tmp_path / "Preferred drive" / f"voices {version}"
        assert paths / category in registered
        assert roots[:len(registered)] == registered
        assert len(set(roots)) == len(roots)

    # A partial download in the first folder must not hide a usable later copy.
    first = tmp_path / "Preferred drive"
    (first / "voices 1" / V1).mkdir(parents=True)
    (first / "voices 1" / V1 / "config.json").write_text("{}", encoding="utf-8")
    (first / "voices 2").mkdir()
    (first / "voices 2" / (V2 + ".safetensors")).write_bytes(b"partial")
    last = tmp_path / "Shared weights" / "backup two"
    cached1 = write_v1(last / "v1")
    cached2 = write_v2(last / "v2")
    assert v1.resolve_model_path(V1) == cached1
    assert v2.resolve_model(V2, True) == cached2
    preferred1 = write_v1(first / "voices 1")
    preferred2 = write_v2(first / "voices 2")
    assert v1.resolve_model_path(V1) == preferred1
    assert v2.resolve_model(V2, True) == preferred2


def check_download_targets(monkeypatch, root1, root2):
    calls = []

    def snapshot(repo_id, local_dir, **kwargs):
        assert Path(local_dir) == root1 / V1
        calls.append("v1")
        return str(write_v1(root1))

    def download(repo_id, filename, local_dir, **kwargs):
        assert Path(local_dir) == root2
        assert filename == V2 + ".safetensors"
        calls.append("v2")
        return str(write_v2(root2))

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    for _ in range(2):
        assert v1.resolve_model_path(V1) == root1 / V1
        assert v2.resolve_model(V2, True) == root2 / (V2 + ".safetensors")
    assert calls == ["v1", "v2"]


def test_first_download_uses_explicit_default(tmp_path, paths, monkeypatch):
    load_yaml(tmp_path, EXPLICIT)
    register()
    first = tmp_path / "Preferred drive"
    check_download_targets(monkeypatch, first / "voices 1", first / "voices 2")
    assert not (paths / "audiodit" / V1).exists()
    assert not (paths / "audiodit2" / (V2 + ".safetensors")).exists()


@pytest.mark.parametrize("category", ["checkpoints", "diffusion_models"])
def test_inferred_siblings_are_read_only(tmp_path, paths, monkeypatch, category):
    load_yaml(tmp_path, f"""shared:
  base_path: ./Shared weights
  is_default: true
  {category}: |
    existing/{category}
    empty/{category}
""")
    shared = tmp_path / "Shared weights"
    existing, empty = shared / "existing", shared / "empty"
    for folder in (existing, empty):
        (folder / category).mkdir(parents=True)
    cached1 = write_v1(existing / "audiodit", "LongCat-AudioDiT-3.5B")
    cached2 = write_v2(existing / "audiodit2", "LongCat-AudioDiT2-NAR-3.5B-DMDR-bf16")
    custom = write_v1(existing / "audiodit", "Custom voice")
    before = set(shared.rglob("*"))
    register()
    assert cached1.parent in v1._model_roots()
    assert cached2.parent in v2._roots()
    assert v1.resolve_model_path(cached1.name) == cached1
    assert v2.resolve_model(cached2.stem, True) == cached2
    assert custom.name in v1.get_model_names()
    assert v1.resolve_model_path(custom.name) == custom
    check_download_targets(monkeypatch, paths / "audiodit", paths / "audiodit2")
    assert set(shared.rglob("*")) == before

"""Offline CPU smoke test for converted NAR checkpoints, using a local ComfyUI venv."""

import argparse
import gc
import importlib.util
import os
from pathlib import Path
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy", type=Path, required=True, help="ComfyUI source directory")
    parser.add_argument("--models", type=Path, required=True, help="Folder containing the converted weights")
    parser.add_argument("--plugin", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Node directory to test, such as an extracted Registry package")
    parser.add_argument("--output", type=Path, help="Optional directory for preview WAV files")
    parser.add_argument("--model", action="append", help="Loader model name without .safetensors. Repeat as needed.")
    parser.add_argument("--precision", choices=("auto", "bf16", "fp32"), default="auto")
    parser.add_argument("--load-only", action="store_true")
    options = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "2"
    sys.path.insert(0, str(options.comfy.resolve()))
    from comfy.cli_args import args
    args.cpu = True
    import folder_paths
    import torch
    from safetensors import safe_open

    torch.set_num_threads(2)
    root = options.plugin.resolve()
    print(f"Testing node files in {root}", flush=True)
    spec = importlib.util.spec_from_file_location("longcat_plugin", root / "__init__.py")
    plugin = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = plugin
    spec.loader.exec_module(plugin)
    from longcat_plugin.nodes import v2_loader
    folder_paths.add_model_folder_path("audiodit2", str(options.models.resolve()), is_default=True)
    nodes = plugin.NODE_CLASS_MAPPINGS
    for choice in options.model or v2_loader.model_names():
        start = time.monotonic()
        path = v2_loader.resolve_model(choice, False)
        if options.models.resolve() not in path.resolve().parents:
            raise ValueError(f"Unexpected model directory {path}")
        print(f"Checking {choice}", flush=True)
        with safe_open(path, framework="pt", device="cpu") as weights:
            print(weights.metadata(), len(weights.keys()), flush=True)
        with torch.inference_mode():
            bundle, = nodes["LongCatAudioDiT2Loader"]().load(choice, "cpu", options.precision, False)
            model = v2_loader.activate(bundle)
        assert model.device.type == "cpu"
        assert model.text_encoder.shared.weight is model.text_encoder.encoder.embed_tokens.weight
        count = sum(getattr(layer, "quant_format", None) == "int8_tensorwise" for layer in model.modules())
        assert count == (320 if choice.endswith("-int8-convrot") else 0)
        assert all(p.device.type == "cpu" for p in model.parameters())
        print(f"Loaded {count} INT8 projections in {time.monotonic() - start:.1f}s", flush=True)
        if not options.load_only:
            with torch.inference_mode():
                out, = nodes["LongCatAudioDiT2TTS"]().generate(bundle, "Hello, LongCat.", 42, 1.2)
            waveform = out["waveform"]
            assert out["sample_rate"] == 24000 and waveform.shape == (1, 1, 14 * 2048)
            assert torch.isfinite(waveform).all() and waveform.abs().max() > 1e-6
            print(f"{tuple(waveform.shape)} peak {waveform.abs().max():.5f} in {time.monotonic() - start:.1f}s",
                  flush=True)
            if options.output:
                from scipy.io import wavfile
                options.output.mkdir(exist_ok=True, parents=True)
                wavfile.write(options.output / f"{choice}.wav", 24000, waveform.flatten().numpy())
        del model, bundle
        gc.collect()


if __name__ == "__main__":
    main()

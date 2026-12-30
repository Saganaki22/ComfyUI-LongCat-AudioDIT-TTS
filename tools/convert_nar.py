"""Convert one official LongCat-AudioDiT2 NAR variant on CPU.

python tools/convert_nar.py path/to/dmdr path/to/LongCat-AudioDiT2-NAR-3.5B-DMDR-int8-convrot.safetensors --format int8-convrot
python tools/convert_nar.py path/to/nft path/to/LongCat-AudioDiT2-NAR-3.5B-NFT-bf16.safetensors --format bf16

A .safetensors destination writes only the checkpoint. A directory destination
also includes the original tokenizer, configuration and license files.
"""

import argparse
import filecmp
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import tempfile

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "2"

import torch
from safetensors import safe_open


FILES = (
    "config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "spiece.model", "LICENSE", "LICENSE-APACHE-2.0", "THIRD_PARTY_NOTICES.txt",
)
FORMATS = ("bf16", "int8-convrot")
NAR = {"dit_depth": 32, "dit_dim": 2560, "dit_ff_mult": 3.6, "dit_heads": 32}
GROUP = 256
MARKER = json.dumps({"format": "int8_tensorwise", "convrot": True,
                     "convrot_groupsize": GROUP}).encode("utf-8")
MARKER += b" " * (-len(MARKER) % 8)


def _projections():
    width = NAR["dit_dim"]
    hidden = int(width * NAR["dit_ff_mult"])
    shapes = {}
    for i in range(NAR["dit_depth"]):
        base = f"generator.transformer.transformer_blocks.{i}."
        for attention in ("attn", "cross_attn"):
            for proj in ("to_q", "to_k", "to_v", "to_out.0"):
                shapes[f"{base}{attention}.{proj}.weight"] = (width, width)
        shapes[base + "ff.ff.0.0.weight"] = (hidden, width)
        shapes[base + "ff.ff.2.weight"] = (width, hidden)
    return shapes


def _read_source(source, *, flat=False):
    for name in (("config.json",) if flat else FILES):
        path = source / name
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"Missing or empty bundle asset: {path}")
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    if (config.get("model_type") != "longcat_audiodit" or config.get("architecture") != "nar"
            or config.get("family") not in ("pretrained", "dmd") or config.get("merged") is not True
            or any(config.get("hparams", {}).get(k) != v for k, v in NAR.items())):
        raise ValueError("Expected an official merged LongCat-AudioDiT2 NAR configuration.")

    index = json.loads((source / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shards = {}
    for key, filename in index["weight_map"].items():
        if not re.fullmatch(r"model-\d+-of-\d+\.safetensors", filename):
            raise ValueError(f"Invalid shard name: {filename}")
        if not key.startswith(("generator.", "text_encoder.", "vae.")):
            raise ValueError(f"Unexpected NAR key: {key}")
        shards.setdefault(filename, []).append(key)

    shapes = {}
    for filename, keys in sorted(shards.items()):
        with safe_open(source / filename, framework="pt", device="cpu") as f:
            if set(f.keys()) != set(keys):
                raise ValueError(f"Shard keys do not match the index: {filename}")
            for key in keys:
                tensor = f.get_slice(key)
                if tensor.get_dtype() != "F32":
                    raise ValueError(f"Expected original FP32 source weights: {key}")
                shapes[key] = tuple(tensor.get_shape())

    for key, shape in _projections().items():
        if shapes.get(key) != shape:
            raise ValueError(f"Missing or wrong projection shape for {key}, expected {shape}")
    if "text_encoder.shared.weight" not in shapes or not any(k.startswith("vae.") for k in shapes):
        raise ValueError("Missing UMT5 or VAE weights.")
    count = sum(math.prod(shape) for shape in shapes.values())
    metadata = index["metadata"]
    if metadata["total_size"] != count * 4 or metadata.get("total_parameters", count) != count:
        raise ValueError("Source parameter count or total_size does not match the index.")
    return config["family"], shards, shapes


def _header(family, precision, shapes, quantized):
    # Precompute offsets so we can stream output without collecting a second
    # model in memory. Safetensors uses a little-endian size and padded JSON.
    header = {"__metadata__": {"format": "pt", "architecture": "nar",
                               "family": family, "precision": precision}}
    offset = 0

    def add(key, dtype, shape, itemsize):
        nonlocal offset
        if key in header:
            raise ValueError(f"Duplicate output key: {key}")
        end = offset + math.prod(shape) * itemsize
        header[key] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, end]}
        offset = end

    for key, shape in shapes.items():
        if key in quantized:
            add(key, "I8", shape, 1)
            add(key + "_scale", "F32", (shape[0], 1), 4)
            add(key.removesuffix("weight") + "comfy_quant", "U8", (len(MARKER),), 1)
        else:
            add(key, "F16" if key.startswith("vae.") else "BF16", shape, 2)
    data = json.dumps(header, separators=(",", ":")).encode("utf-8")
    data += b" " * (-len(data) % 8)
    return struct.pack("<Q", len(data)) + data, offset


def _bytes(tensor):
    return memoryview(tensor.contiguous().reshape(-1).view(torch.uint8).numpy())


def _write_weight(output, key, tensor, quantize):
    if not quantize:
        dtype = torch.float16 if key.startswith("vae.") else torch.bfloat16
        for chunk in tensor.reshape(-1).split(4 * 1024 * 1024):
            cast = chunk.to(dtype)
            lo, hi = torch.aminmax(cast)
            if not math.isfinite(lo.item()) or not math.isfinite(hi.item()):
                raise ValueError(f"Not representable as {dtype}: {key}")
            output.write(_bytes(cast))
        return

    from comfy_kitchen.tensor import TensorWiseINT8Layout

    # Rotate each original FP32 row, never a rounded BF16 copy. Row chunks
    # cap the working set for the wide down projection.
    scales = []
    for rows in tensor.split(512):
        codes, params = TensorWiseINT8Layout.quantize(
            rows, is_weight=True, per_channel=True, convrot=True,
            convrot_groupsize=GROUP, stochastic_rounding=0,
        )
        if codes.dtype != torch.int8 or codes.shape != rows.shape:
            raise ValueError(f"Invalid INT8 codes: {key}")
        output.write(_bytes(codes))
        scales.append(params.scale)
    scale = torch.cat(scales).float()
    if scale.shape != (tensor.shape[0], 1) or not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError(f"Invalid per-row INT8 scales: {key}")
    output.write(_bytes(scale))
    output.write(MARKER)


def _write_checkpoint(source, partial, format, family, shards, shapes):
    quantized = _projections() if format == "int8-convrot" else {}
    header, data_size = _header(family, format, shapes, quantized)
    with partial.open("xb") as output:
        output.write(header)
        for filename, keys in sorted(shards.items()):
            print(f"{format}: {filename}", flush=True)
            with safe_open(source / filename, framework="pt", device="cpu") as f:
                for key in keys:
                    _write_weight(output, key, f.get_tensor(key), key in quantized)
        if output.tell() != len(header) + data_size:
            raise ValueError("Unexpected output tensor size.")
    with safe_open(partial, framework="pt", device="cpu") as f:
        if len(f.keys()) != len(shapes) + 2 * len(quantized):
            raise ValueError("Unexpected output key count.")
    return len(quantized), data_size


def _install(partial, final):
    # Both paths are on the same filesystem. Publish the completed file in
    # one operation that also refuses a target created during conversion.
    if os.name == "nt":
        partial.rename(final)
    else:
        os.link(partial, final)


def convert(source: Path, destination: Path, format: str) -> Path:
    if format not in FORMATS:
        raise ValueError(f"Expected one of {FORMATS}")
    if sys.byteorder != "little":
        raise RuntimeError("Safetensors streaming requires a little-endian CPU.")
    if Path(destination).is_symlink():
        raise ValueError("Refusing to write through an output symlink.")
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination == source:
        raise ValueError("Select a separate output folder.")
    flat = destination.suffix.lower() == ".safetensors"
    final = destination if flat else destination / "model.safetensors"
    folder = final.parent
    marker = folder / (final.name + ".incomplete" if flat else ".incomplete")
    job = json.dumps({"converter": "longcat-nar-v1", "source": str(source), "format": format})
    if final.is_symlink() or marker.is_symlink():
        raise ValueError("Refusing to write through an output symlink.")
    if final.exists():
        raise FileExistsError(f"Destination already exists: {final}")
    resume = marker.exists()
    if resume:
        if not marker.is_file() or marker.read_text(encoding="utf-8") != job:
            raise FileExistsError(f"Another conversion owns {marker}")
    elif not flat and folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"Choose an empty output folder: {folder}")

    family, shards, shapes = _read_source(source, flat=flat)
    folder.mkdir(parents=True, exist_ok=True)
    if not resume:
        with marker.open("x", encoding="utf-8") as f:
            f.write(job)
    # Give each attempt its own staging area. An interrupted job can be
    # retried without truncating an existing or unrelated partial download.
    with tempfile.TemporaryDirectory(dir=folder, prefix=".longcat-") as staging:
        partial = Path(staging) / "weights.part"
        count, data_size = _write_checkpoint(source, partial, format, family, shards, shapes)
        if not flat:
            for name in FILES:
                asset = folder / name
                if asset.is_symlink():
                    raise ValueError(f"Refusing to write through an output symlink: {asset}")
                if asset.is_file() and filecmp.cmp(asset, source / name, shallow=False):
                    continue
                staged = Path(staging) / name
                shutil.copyfile(source / name, staged)
                _install(staged, asset)
        try:
            _install(partial, final)
        except FileExistsError:
            # A completed file from another writer must remain discoverable.
            if final.is_file() and marker.is_file() and marker.read_text(encoding="utf-8") == job:
                marker.unlink(missing_ok=True)
            raise
    marker.unlink(missing_ok=True)
    print(f"{final}: {count} INT8 projections, {data_size:,} tensor bytes", flush=True)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path, help="Output .safetensors file or bundle directory")
    parser.add_argument("--format", choices=FORMATS, required=True)
    parser.add_argument("--cpu", action="store_true", help="CPU is always used.")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    convert(args.source, args.destination, args.format)

<div align="center">
  <h1>ComfyUI-LongCat-AudioDIT-TTS</h1>

  <p>
    ComfyUI custom nodes for
    <b><em>LongCat AudioDiT + AudioDiT2 NAR · TTS, voice cloning and dialogue</em></b>
  </p>
  <p>
    <a href="https://huggingface.co/drbaph/LongCat-AudioDiT2-NAR-ComfyUI"><img src="https://img.shields.io/badge/Hugging%20Face-AudioDiT2%20NAR%20%7C%20BF16%20%2B%20INT8-ffcc4d" alt="AudioDiT2 NAR models on Hugging Face"></a>
    <a href="https://huggingface.co/drbaph/LongCat-AudioDiT-3.5B-bf16"><img src="https://img.shields.io/badge/AudioDiT%20v1-BF16-orange" alt="AudioDiT v1 BF16"></a>
    <a href="https://huggingface.co/drbaph/LongCat-AudioDiT-3.5B-fp8"><img src="https://img.shields.io/badge/AudioDiT%20v1-FP8-purple" alt="AudioDiT v1 FP8"></a>
    <img src="https://img.shields.io/badge/License-MIT-green" alt="License">
    <img src="https://img.shields.io/badge/version-0.2.0-blue" alt="Version">
  </p>
</div>


[简体中文](README_zh.md) · [AudioDiT2 models on Hugging Face](https://huggingface.co/drbaph/LongCat-AudioDiT2-NAR-ComfyUI/tree/main) · [AudioDiT2 example workflow](example_workflows/LongCat-AudioDiT2_NAR.json) · [Original AudioDiT workflow](example_workflows/LongCat-AudioDIT-TTS_example_workflow.json)

Generate English or Chinese speech as mono **24 kHz ComfyUI AUDIO**. Version 0.2.0 adds the two [AudioDiT2 NAR 3.5B](https://github.com/meituan-longcat/LongCat-AudioDiT2) variants alongside the three original [AudioDiT](https://github.com/meituan-longcat/LongCat-AudioDiT) nodes. Existing workflows keep their node IDs.

## New nodes in 0.2.0

| Node | What it does |
|---|---|
| **LongCat AudioDiT2 Load Model** | Loads one [NFT or DMDR checkpoint](#models-and-disk-space) in BF16 or INT8 ConvRot. The same loader can feed both synthesis nodes. |
| **LongCat AudioDiT2 TTS & Voice Clone** | Generates speech from text. Add `prompt_audio` and its transcript in `prompt_text` to match a voice. |
| **LongCat AudioDiT2 Multi-Speaker TTS** | Renders tagged dialogue for 2–10 speakers with a reference clip and transcript per speaker. |

This release also fixes v1 model selection in saved workflows, FP8 scale handling, reference normalization and model offloading. New v1 nodes default to BF16. Your existing model selections stay intact.

## Install

Find **LongCat-AudioDiT** in ComfyUI Manager or run this command from `ComfyUI/custom_nodes`. Restart ComfyUI after installation.

```sh
git clone https://github.com/Saganaki22/ComfyUI-LongCat-AudioDIT-TTS.git
```

**Already using v1?** Update the same node pack and restart ComfyUI. Keep your existing v1 model folders.

**No extra pip install is needed on a current ComfyUI installation.** The node pack uses ComfyUI's Python, PyTorch, Transformers, tokenizer and audio packages. It has no install hook, version pins or automatic package changes. Native INT8 needs ComfyUI and Comfy Kitchen with `int8_tensorwise` and ConvRot support. Select BF16 if that feature is unavailable.

## Generate with AudioDiT2

1. Open the [NAR workflow](example_workflows/LongCat-AudioDiT2_NAR.json), or connect **LongCat AudioDiT2 Load Model** to **LongCat AudioDiT2 TTS & Voice Clone** and then **Preview Audio**.
2. Start with **NFT BF16** for voice matching or **DMDR** for fast previews. The checkpoint determines the sampler. NFT uses upstream APG guidance 4.0 on a 16-point time grid. DMDR uses its trained two-pass schedule.
3. Enable `download_if_missing` to fetch the selected checkpoint on first use. Leave it off for strictly local loading.
4. Enter text and queue. Leave the reference inputs empty for text-only generation. For cloning, start with one clear 3–8 second phrase and enter its exact transcript. If the model repeats part of the recording, shorten the clip at a natural pause and trim the transcript to match. Use a voice you have permission to clone.
5. Set `duration_seconds` to 0 to estimate speaking time or choose a target duration for the new speech. The reference and speech share 60 seconds. Split long scripts into shorter turns. Seed 0 generates a new random seed on each run.

For dialogue, connect the same loader to **LongCat AudioDiT2 Multi-Speaker TTS**. Choose 2–10 speakers, connect each recording and transcribe each clip. Use one tag per turn. Untagged continuation lines stay with the preceding speaker.

```text
[speaker_1]: Did you hear the rain?
[speaker_2]: I did. It woke me up.
[speaker_1]: It's finally stopped.
```

The dialogue node synthesizes each turn independently, increments the seed, and inserts the selected pause between turns.

### Models and disk space

**Download one file per model.** The node pack includes a shared UMT5 tokenizer and both sampler configurations in [assets](assets). Each checkpoint includes the text encoder, generator and WavVAE.

| Download from Hugging Face | Size | Use |
|---|---:|---|
| [`LongCat-AudioDiT2-NAR-3.5B-NFT-bf16.safetensors`](https://huggingface.co/drbaph/LongCat-AudioDiT2-NAR-ComfyUI/resolve/main/LongCat-AudioDiT2-NAR-3.5B-NFT-bf16.safetensors?download=true) | 7.67 GB | Voice cloning |
| [`LongCat-AudioDiT2-NAR-3.5B-NFT-int8-convrot.safetensors`](https://huggingface.co/drbaph/LongCat-AudioDiT2-NAR-ComfyUI/resolve/main/LongCat-AudioDiT2-NAR-3.5B-NFT-int8-convrot.safetensors?download=true) | 4.48 GB | Smaller NFT weights |
| [`LongCat-AudioDiT2-NAR-3.5B-DMDR-bf16.safetensors`](https://huggingface.co/drbaph/LongCat-AudioDiT2-NAR-ComfyUI/resolve/main/LongCat-AudioDiT2-NAR-3.5B-DMDR-bf16.safetensors?download=true) | 7.67 GB | Fast previews |
| [`LongCat-AudioDiT2-NAR-3.5B-DMDR-int8-convrot.safetensors`](https://huggingface.co/drbaph/LongCat-AudioDiT2-NAR-ComfyUI/resolve/main/LongCat-AudioDiT2-NAR-3.5B-DMDR-int8-convrot.safetensors?download=true) | 4.48 GB | Smaller two-pass model |

**Automatic download** is off by default. When enabled, the loader downloads just the missing file from [Hugging Face](https://huggingface.co/drbaph/LongCat-AudioDiT2-NAR-ComfyUI/tree/main). It checks local files first, even when the toggle is on. All four checkpoints together take about 24.3 GB.

**Manual installation** works offline. Put the selected file directly in `ComfyUI/models/audiodit2/` or a registered `audiodit2` directory. Keep the original filename. The loader also accepts older conversions at `audiodit2/<model name>/model.safetensors`.

### Using another drive

To use custom folders, add a section to ComfyUI's `extra_model_paths.yaml` and restart. Use the directories that contain the v1 checkpoint folders or v2 files directly.

```yaml
longcat_models:
  is_default: true
  audiodit: D:/Models/audiodit
  audiodit2: E:/Speech/LongCat2
```

Both loaders search all registered paths before downloading. ComfyUI's first registered path for a category is its download destination. Use `is_default: true` to put a specific location first. If you already map standard model folders such as `D:/Models/checkpoints`, LongCat also checks existing sibling folders `D:/Models/audiodit` and `D:/Models/audiodit2`. Those inferred paths are for reading only. The node pack leaves your YAML untouched.

### Optional CPU conversion from upstream

Only use these commands to build your own weights from the [official FP32 source](https://huggingface.co/meituan-longcat/LongCat-AudioDiT2-NAR-3.5B). Run them from the extension directory in the ComfyUI environment. The source needs about 15.34 GB per variant. Choose either conversion command below. Substitute `dmdr` and `DMDR` for the other variant. The converter streams the source shards and refuses to overwrite a completed file.

```sh
hf download meituan-longcat/LongCat-AudioDiT2-NAR-3.5B --revision ee73b9399a2c3ee4dca55de1b3c9006a3e8ec375 --include "nft/*" --local-dir /path/to/source
python tools/convert_nar.py /path/to/source/nft /path/to/models/audiodit2/LongCat-AudioDiT2-NAR-3.5B-NFT-bf16.safetensors --format bf16
python tools/convert_nar.py /path/to/source/nft /path/to/models/audiodit2/LongCat-AudioDiT2-NAR-3.5B-NFT-int8-convrot.safetensors --format int8-convrot
```

### Precision and memory

- **Weight storage** follows the filename. BF16 checkpoints store WavVAE in FP16. INT8 checkpoints convert the 320 attention and feed-forward projections directly from FP32 using ConvRot groups of 256 and per-row FP32 scales. They keep UMT5 and the other generator layers in BF16 and WavVAE in FP16.
- **INT8 computation** uses ComfyUI's native `int8_tensorwise` operations. On supported devices, Comfy Kitchen rotates and dynamically quantizes the activations for INT8 matrix multiplication. When ComfyUI disables INT8 compute, including on CPU in the tested build, the layers dequantize their weights as needed. Check the ComfyUI console at load time to see which mode is enabled.
- **Compute precision** controls floating-point operations independently of the checkpoint. It defaults to BF16 on supported CUDA devices and FP32 on CPU. WavVAE computes in FP16 on the BF16 CUDA path and FP32 otherwise. Choosing `fp32` here still uses the selected BF16 or INT8 file.
- **Device management** uses ComfyUI's dynamic patcher when AIMDO is active on CUDA, and the standard patcher otherwise. The loader can stay cached while ComfyUI moves weights between runs. CPU inference can take several minutes, especially for NFT. CUDA graphs are not enabled.

## Original AudioDiT nodes

![Original AudioDiT workflow](example_workflows/LongCat-AudioDIT-TTS_example_workflow.png)

Keep using **LongCat AudioDiT TTS**, **LongCat AudioDiT Voice Clone TTS** or **LongCat AudioDiT Multi-Speaker TTS**. Each v1 node retains automatic downloads. Local checkpoints live under `models/audiodit/<model name>/`. The bundled [UMT5 tokenizer](https://huggingface.co/google/umt5-base) works offline. An existing tokenizer next to a checkpoint or in `models/audiodit/umt5-base-tokenizer/` takes priority. Old model IDs ending in ` (auto download)` remain accepted.

| Model | Reference and output limit | Notes |
|---|---:|---|
| [LongCat-AudioDiT-1B](https://huggingface.co/meituan-longcat/LongCat-AudioDiT-1B) | 30 s | Smaller original model |
| [LongCat-AudioDiT-3.5B](https://huggingface.co/meituan-longcat/LongCat-AudioDiT-3.5B) | 60 s | Original FP32 |
| [LongCat-AudioDiT-3.5B-bf16](https://huggingface.co/drbaph/LongCat-AudioDiT-3.5B-bf16) | 60 s | Recommended v1 model |
| [LongCat-AudioDiT-3.5B-fp8](https://huggingface.co/drbaph/LongCat-AudioDiT-3.5B-fp8) | 60 s | 3.84 GB download, requires `fp8_scales.json` |

V1 FP8 weights expand to the selected floating-point precision when loaded. The 3.5B model uses about 7.14 GiB for BF16 parameters alone. Choose `auto` to select device precision. Voice cloning protects against FP16 overflow by using BF16 or FP32. Both cloning paths downmix, resample and peak-normalize the reference to −6 dBFS. A transcript is optional for v1.

Start with 16 steps and guidance 4.0. Use CFG for text or APG for cloning. The default attention backend is PyTorch SDPA. Optional SageAttention and FlashAttention require compatible installations and use SDPA when a real padding mask is needed. Keep-loaded caches v1 weights on CPU between successful runs. Turn it off to discard the cache after generation.

## Verification

All four checkpoints generated 24 kHz speech on CPU and on an RTX 5090 with ComfyUI's dynamic model patcher and AIMDO active. The test environment used ComfyUI 0.50.0, Comfy Kitchen 0.2.45, PyTorch 2.10.0 and Transformers 5.22.0.

For one 15-second voice-cloning request, a CUDA trace at the Comfy Kitchen operator boundary recorded 640 INT8 ConvRot calls for DMDR and 9,600 for NFT. Both used group size 256. BF16 was faster on this GPU in the warm runs. INT8 reduces the checkpoint size, and its speed depends on hardware and workload. The default CPU path dequantized weights per layer.

Use the ComfyUI Python environment. For a clone outside `custom_nodes`, set `COMFY_ROOT` to your ComfyUI source folder before running the tests. Pytest is only needed for development.

```sh
python -m pytest tests -q
python tools/check_nar.py --comfy /path/to/ComfyUI --models /path/to/models/audiodit2 --output /path/to/previews
```

The smoke test runs offline on CPU. Use `--load-only` to check weights without synthesizing, or `--model` with the filename minus `.safetensors` to test one checkpoint.

## Credits

[Extension license](LICENSE) · [Meituan AudioDiT2 inference source and license](audiodit2/LICENSE) · [ComfyUI quantization format](https://github.com/Comfy-Org/ComfyUI/blob/master/QUANTIZATION.md)

The NAR port follows [upstream revision 9c8410e](https://github.com/meituan-longcat/LongCat-AudioDiT2/tree/9c8410e75de218d8b76eb2433c570822309f5955). Configs and tokenizer files come from [the original checkpoint release](https://huggingface.co/meituan-longcat/LongCat-AudioDiT2-NAR-3.5B/tree/ee73b9399a2c3ee4dca55de1b3c9006a3e8ec375). Redistribute weights with the [MIT license](assets/audiodit2/LICENSE), [Apache 2.0 license](assets/umt5-base/LICENSE-APACHE-2.0) and [Google UMT5 notices](assets/umt5-base/THIRD_PARTY_NOTICES.txt).
